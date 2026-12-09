"""Tests for finding stranded sessions and inferring where their folder went."""

import os
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest

from opencode_power_pack.models import Repository, Session
from opencode_power_pack.relocation import (
    StrandedSession,
    find_stranded,
    git_project_ids,
)


class _Filesystem:
    """An in-memory set of existing directories and git repositories."""

    def __init__(
        self,
        directories: Iterable[str],
        repositories: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self.directories = set(directories)
        for directory in list(self.directories):
            while directory != "/":
                directory = os.path.dirname(directory)
                self.directories.add(directory)
        self.repositories = repositories or {}
        self.searches: list[tuple[str, str]] = []

    def is_directory(self, path: str) -> bool:
        return path in self.directories

    def find_folders(self, parent: str, name: str) -> Sequence[str]:
        self.searches.append((parent, name))
        return sorted(
            directory
            for directory in self.directories
            if os.path.basename(directory) == name
            and directory.startswith(parent.rstrip("/") + "/")
        )

    def project_ids(self, path: str) -> frozenset[str]:
        return self.repositories.get(path, frozenset())


def _session(identifier: str, directory: str, project: str) -> Session:
    return Session(
        id=identifier,
        title=identifier,
        created=None,
        updated=None,
        project_id=project,
        directory=directory,
    )


def _repository(project: str, path: str) -> Repository:
    return Repository(
        display_name=os.path.basename(path), project_id=project, path=path
    )


def _find(
    sessions: Sequence[Session],
    repositories: Sequence[Repository],
    filesystem: _Filesystem,
) -> dict[str, StrandedSession]:
    return {
        record.session_id: record
        for record in find_stranded(
            sessions,
            repositories,
            is_directory=filesystem.is_directory,
            find_folders=filesystem.find_folders,
            project_ids=filesystem.project_ids,
        )
    }


def test_follows_a_reopened_git_project_to_its_new_location() -> None:
    filesystem = _Filesystem(
        {"/w/old", "/w/new/app/sub", "/w/new/app/notes", "/w/here"}
    )
    found = _find(
        [
            _session("in-root", "/w/old/app", "git"),
            _session("in-sub", "/w/old/app/sub", "git"),
            _session("plain", "/w/old/app/notes", "plain"),
            _session("present", "/w/here", "other"),
        ],
        [_repository("git", "/w/new/app"), _repository("plain", "/w/old/app/notes")],
        filesystem,
    )

    assert set(found) == {"in-root", "in-sub", "plain"}
    assert found["in-root"].to_directory == "/w/new/app"
    assert found["in-sub"].to_directory == "/w/new/app/sub"
    # The folder outside git is placed by the git project moved along with it.
    assert found["plain"].to_directory == "/w/new/app/notes"
    assert found["plain"].moved_folder == "/w/old/app"


def test_follows_a_moved_folder_that_contains_the_repository() -> None:
    filesystem = _Filesystem({"/w/archive/ws/repo/src", "/w/archive/ws/notes"})
    found = _find(
        [
            _session("repo", "/w/ws/repo/src", "git"),
            _session("notes", "/w/ws/notes", "plain"),
        ],
        [_repository("git", "/w/archive/ws/repo")],
        filesystem,
    )

    assert found["repo"].moved_folder == "/w/ws"
    assert found["repo"].to_directory == "/w/archive/ws/repo/src"
    assert found["notes"].to_directory == "/w/archive/ws/notes"


def test_does_not_send_a_removed_worktree_to_the_main_checkout() -> None:
    filesystem = _Filesystem({"/w/app/worktrees", "/w/app/src"})
    found = _find(
        [_session("worktree", "/w/app/worktrees/feature", "git")],
        [_repository("git", "/w/app")],
        filesystem,
    )

    assert found["worktree"].to_directory is None


def test_finds_a_project_that_was_not_reopened_by_its_project_id() -> None:
    filesystem = _Filesystem(
        {"/w/archive/app/sub", "/w/elsewhere/app"},
        {"/w/archive/app": frozenset({"git"}), "/w/elsewhere/app": frozenset({"x"})},
    )
    found = _find(
        [
            _session("one", "/w/app", "git"),
            _session("two", "/w/app/sub", "git"),
        ],
        [_repository("git", "/w/app")],
        filesystem,
    )

    assert found["one"].to_directory == "/w/archive/app"
    assert found["two"].to_directory == "/w/archive/app/sub"
    assert filesystem.searches == [("/w", "app")]


def test_ambiguous_copies_get_no_suggestion() -> None:
    filesystem = _Filesystem(
        {"/w/a/app", "/w/b/app"},
        {"/w/a/app": frozenset({"git"}), "/w/b/app": frozenset({"git"})},
    )
    found = _find(
        [_session("one", "/w/app", "git")],
        [_repository("git", "/w/app")],
        filesystem,
    )

    assert found["one"].to_directory is None


def test_deleted_folders_are_listed_without_a_suggestion() -> None:
    filesystem = _Filesystem({"/w"})
    found = _find(
        [_session("gone", "/w/gone/deep", "plain")],
        [_repository("plain", "/w/gone/deep")],
        filesystem,
    )

    assert found["gone"].moved_folder == "/w/gone"
    assert found["gone"].to_directory is None


def test_reads_the_root_commit_and_the_cached_project_id(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "init",
    )
    root_commit = git("rev-parse", "HEAD")
    assert git_project_ids(str(repository)) == {root_commit}

    (repository / ".git" / "opencode").write_text("cached-id\n")
    (repository / "sub").mkdir()
    assert git_project_ids(str(repository)) == {root_commit, "cached-id"}
    assert git_project_ids(str(repository / "sub")) == frozenset()
    assert git_project_ids(str(tmp_path / "missing")) == frozenset()


@pytest.mark.parametrize("depth", [1, 3])
def test_searches_a_bounded_depth(tmp_path: Path, depth: int) -> None:
    from opencode_power_pack import relocation

    nested = tmp_path.joinpath(*(["level"] * (depth - 1)), "app")
    nested.mkdir(parents=True)
    (tmp_path / "level" / "level" / "level" / "app").mkdir(parents=True)
    (tmp_path / ".hidden" / "app").mkdir(parents=True)

    found = relocation._find_folders(str(tmp_path), "app")  # pyright: ignore[reportPrivateUsage]

    assert str(nested) in found
    assert str(tmp_path / "level" / "level" / "level" / "app") not in found
    assert str(tmp_path / ".hidden" / "app") not in found
