"""Finding and planning the relocation of sessions whose folder was moved.

OpenCode records a session's working directory as an absolute path. When that
folder is moved or renamed, the session keeps pointing at a path that no
longer exists; this module calls such a session *stranded*.

A stranded session's new location can be inferred only from a git project.
OpenCode identifies a git project by its first commit, or by an ID it cached
in the repository's ``.git/opencode`` file, so the project survives the move
while its sessions' paths do not. OpenCode updates the project's recorded
root the first time it is opened in the new location; until then, the new
location is found by looking near the old one for a repository with the same
project ID. A folder outside git has a project derived from its path, so
nothing links its old and new locations.
"""

import os
import subprocess
from collections.abc import Callable, Iterable, Sequence

from pydantic import Field

from .models import RecordModel, Repository, Session

type IsDirectory = Callable[[str], bool]
type FindFolders = Callable[[str, str], Sequence[str]]
type ProjectIds = Callable[[str], frozenset[str]]

# How far below the moved folder's parent to look for a folder of the same
# name. Three levels finds ~/src/app moved to ~/src/archive/2026/app without
# walking a whole home directory.
SEARCH_DEPTH = 3
_SKIPPED_FOLDERS = frozenset({"node_modules", "__pycache__", "target", "venv"})
_GIT_TIMEOUT_SECONDS = 10.0


class Relocation(RecordModel):
    """A session and the directory it would be moved to."""

    session_id: str = Field(serialization_alias="id")
    title: str | None
    repository: str | None
    from_directory: str
    to_directory: str


class StrandedSession(RecordModel):
    """A session whose directory no longer exists, and where it probably went."""

    session_id: str = Field(serialization_alias="id")
    title: str | None
    repository: str | None
    directory: str
    moved_folder: str | None
    to_directory: str | None


def plan_relocations(
    sessions: Iterable[Session], source: str, destination: str
) -> tuple[Relocation, ...]:
    """Map each session recorded under ``source`` to its place under ``destination``.

    ``source`` matches a session's directory only as a whole path component, so
    ``/work/app`` matches ``/work/app/sub`` but not ``/work/app-old``.
    """
    relocations: list[Relocation] = []
    for session in sessions:
        if session.directory is None:
            continue
        directory = os.path.normpath(session.directory)
        if directory == source:
            target = destination
        elif _is_inside(directory, source):
            target = os.path.join(destination, os.path.relpath(directory, source))
        else:
            continue
        relocations.append(
            Relocation(
                session_id=session.id,
                title=session.title,
                repository=session.repository,
                from_directory=session.directory,
                to_directory=target,
            )
        )
    return tuple(relocations)


def find_stranded(
    sessions: Iterable[Session],
    repositories: Sequence[Repository],
    *,
    is_directory: IsDirectory = os.path.isdir,
    find_folders: FindFolders | None = None,
    project_ids: ProjectIds | None = None,
) -> tuple[StrandedSession, ...]:
    """Return every session whose directory is missing, with a suggested new one.

    The *moved folder* of a missing directory is its highest missing ancestor:
    the folder that was moved or renamed. Every session under one moved folder
    shares that folder's destination, so a git project that reveals the
    destination also places the sessions of non-git folders moved with it.
    A destination is suggested only when the evidence for it is unanimous and
    the session's directory exists under it. A folder that was renamed as
    well as moved gets no suggestion.

    ``find_folders(parent, name)`` returns the folders called ``name`` near
    ``parent``, and ``project_ids(path)`` returns the OpenCode project IDs of
    the git repository whose root is ``path``. Both default to reading the
    file system and git.
    """
    find_folders = find_folders or _find_folders
    project_ids = project_ids or git_project_ids
    searched: dict[tuple[str, str], frozenset[str]] = {}
    roots = {
        repository.project_id: os.path.normpath(repository.path)
        for repository in repositories
    }
    missing: list[tuple[Session, str, str | None]] = []
    for session in sessions:
        if session.directory is None:
            continue
        directory = os.path.normpath(session.directory)
        if is_directory(directory):
            continue
        missing.append((session, directory, _moved_folder(directory, is_directory)))

    evidence: dict[str, set[str]] = {}
    for session, directory, moved in missing:
        project_id = session.project_id
        root = roots.get(project_id or "")
        if moved is None or project_id is None or root is None:
            continue
        if is_directory(root):
            # OpenCode was opened in the new location, so the project's root
            # shows where the moved folder went.
            destination = _destination(moved, directory, root, is_directory)
            if destination is not None:
                evidence.setdefault(moved, set()).add(destination)
        elif root == moved or _is_inside(root, moved):
            # The project's root moved with the folder and still records the
            # old path, so look for the same repository near the old location.
            key = (moved, project_id)
            if key not in searched:
                searched[key] = _search(
                    moved, root, project_id, find_folders, project_ids
                )
            evidence.setdefault(moved, set()).update(searched[key])
    destinations = {
        moved: next(iter(candidates))
        for moved, candidates in evidence.items()
        if len(candidates) == 1
    }

    stranded: list[StrandedSession] = []
    for session, directory, moved in missing:
        target = None
        if moved is not None and moved in destinations:
            candidate = _join(destinations[moved], os.path.relpath(directory, moved))
            target = candidate if is_directory(candidate) else None
        stranded.append(
            StrandedSession(
                session_id=session.id,
                title=session.title,
                repository=session.repository,
                directory=session.directory or directory,
                moved_folder=moved,
                to_directory=target,
            )
        )
    stranded.sort(key=lambda record: (record.directory, record.session_id))
    return tuple(stranded)


def _moved_folder(directory: str, is_directory: IsDirectory) -> str | None:
    """Return the highest missing ancestor of ``directory``, itself included.

    Returns ``None`` when no ancestor exists at all, which happens for a path
    recorded on another machine.
    """
    current = directory
    while True:
        parent = os.path.dirname(current)
        if parent == current:
            return None
        if is_directory(parent):
            return current
        current = parent


def _destination(
    moved: str, directory: str, root: str, is_directory: IsDirectory
) -> str | None:
    """Infer where ``moved`` went from a project ``root`` that now exists.

    The moved folder keeps its name, and the path from it down to the project
    root is unchanged by the move. So the project root must end with the moved
    folder's name followed by a leading part of the session's path below it,
    and the destination is the project root with that part removed. The
    longest such match whose session directory exists wins.

    Requiring the moved folder's name prevents a false match on a removed git
    worktree: its sessions belong to the main checkout's project, whose root
    exists, but the worktree's folder name differs from the checkout's.
    """
    below = _parts(os.path.relpath(directory, moved))
    tail = (os.path.basename(moved), *below)
    root_parts = _parts(root)
    for length in range(min(len(tail), len(root_parts)), 0, -1):
        if root_parts[-length:] != tail[:length]:
            continue
        destination = root
        for _ in range(length - 1):
            destination = os.path.dirname(destination)
        if is_directory(_join(destination, *below)):
            return destination
    return None


def _search(
    moved: str,
    root: str,
    project_id: str,
    find_folders: FindFolders,
    project_ids: ProjectIds,
) -> frozenset[str]:
    """Return the folders named like ``moved`` that hold the moved project.

    A folder directly under the file system root is not searched for, because
    walking the whole file system is too slow for a listing command.
    """
    if os.path.dirname(os.path.dirname(moved)) == os.path.dirname(moved):
        return frozenset()
    below = os.path.relpath(root, moved)
    return frozenset(
        candidate
        for candidate in find_folders(os.path.dirname(moved), os.path.basename(moved))
        if os.path.normpath(candidate) != moved
        and project_id in project_ids(_join(candidate, below))
    )


def _find_folders(parent: str, name: str) -> Sequence[str]:
    """Return folders called ``name`` up to ``SEARCH_DEPTH`` levels below ``parent``.

    Hidden folders and dependency or build folders are not entered, because
    they are large and never hold a moved project.
    """
    found: list[str] = []
    base_depth = parent.rstrip(os.sep).count(os.sep)
    for current, folders, _ in os.walk(parent):
        depth = current.rstrip(os.sep).count(os.sep) - base_depth
        if name in folders:
            found.append(os.path.join(current, name))
        if depth + 1 >= SEARCH_DEPTH:
            folders.clear()
        else:
            folders[:] = [
                folder
                for folder in folders
                if not folder.startswith(".") and folder not in _SKIPPED_FOLDERS
            ]
    return found


def git_project_ids(path: str) -> frozenset[str]:
    """Return the OpenCode project IDs of the git repository whose root is ``path``.

    These are the repository's root commits and, when present, the ID cached
    in its ``opencode`` file in the git directory. An empty set means ``path``
    is not the root of a git repository.
    """
    if not os.path.isdir(path):
        return frozenset()
    top_level = _git(path, "rev-parse", "--show-toplevel")
    if top_level is None or os.path.realpath(top_level) != os.path.realpath(path):
        return frozenset()
    ids = set((_git(path, "rev-list", "--max-parents=0", "HEAD") or "").split())
    common = _git(path, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common is not None:
        try:
            with open(os.path.join(common, "opencode"), encoding="utf-8") as file:
                cached = file.read().strip()
        except OSError:
            cached = ""
        if cached:
            ids.add(cached)
    return frozenset(ids)


def _git(path: str, *arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", path, *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _parts(path: str) -> tuple[str, ...]:
    return tuple(part for part in path.split(os.sep) if part and part != ".")


def _join(base: str, *parts: str) -> str:
    return os.path.normpath(os.path.join(base, *parts))


def _is_inside(path: str, parent: str) -> bool:
    return path.startswith(parent.rstrip(os.sep) + os.sep)
