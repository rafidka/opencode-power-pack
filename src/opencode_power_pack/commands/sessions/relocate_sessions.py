"""The ``sessions relocate`` command."""

import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Annotated, cast

import typer

from ...database import OpenCodeDatabase, resolve_database_path
from ...errors import UsageError
from ...models import OutputFormat, Session
from ...output import (
    emit_json_array,
    emit_jsonl,
    emit_table,
    emit_tsv,
    is_stdout_terminal,
)
from ...relocation import Relocation, plan_relocations
from ...server import OpencodeServer
from ...session_selectors import SessionResolver, SessionSelector
from ._mutations import MutationVerb, apply_mutation, handle_expected_errors

_NO_DIRECTORY = "-"


def register(app: typer.Typer) -> None:
    """Register the session relocation command."""
    if not any(command.name == "relocate" for command in app.registered_commands):
        app.command("relocate")(relocate_sessions)


def relocate_sessions(
    context: typer.Context,
    old: Annotated[
        Path | None,
        typer.Argument(
            metavar="[OLD]", help="The directory the sessions were recorded in."
        ),
    ] = None,
    new: Annotated[
        Path | None,
        typer.Argument(
            metavar="[NEW]", help="The existing directory OLD was moved to."
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="List the sessions that would be moved, without changing them.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Relocate without asking for confirmation."),
    ] = False,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: table, json, or jsonl."),
    ] = OutputFormat.TABLE,
) -> None:
    """Move sessions recorded under OLD to the same place under NEW.

    Use this after moving or renaming a folder, so that its sessions point at
    the folder's new location. A session recorded in OLD/sub is moved to
    NEW/sub. Archived and sub-agent sessions are included.

    Without OLD and NEW, the moves are read from standard input instead, for
    example from ``op2 sessions stranded``; sessions without a destination
    are skipped.
    """
    from ...cli import get_app_context

    def run() -> None:
        database_path = resolve_database_path(get_app_context(context).database)
        with OpenCodeDatabase(database_path) as database:
            every_session = database.all_sessions()

        if old is not None and new is not None:
            source, destination = _endpoints(old, new)
            relocations = plan_relocations(every_session, source, destination)
            if not relocations:
                typer.echo(f"No sessions are recorded under {source}.", err=True)
                return
            header = f"From {source}\n  to {destination}"
            piped = False
        elif old is not None:
            raise UsageError("provide both OLD and NEW, or neither and pipe moves in")
        else:
            if sys.stdin.isatty():
                raise UsageError(
                    "provide OLD and NEW, or pipe `sessions stranded` output into "
                    "`sessions relocate`"
                )
            relocations = relocations_from_stdin(
                sys.stdin, SessionResolver(every_session)
            )
            if not relocations:
                typer.echo("No sessions to relocate.", err=True)
                return
            header = None
            piped = True

        if dry_run:
            _emit_plan(relocations, output_format)
            return

        targets = {relocation.session_id: relocation for relocation in relocations}
        sessions = [session for session in every_session if session.id in targets]

        def apply(server: OpencodeServer, session: Session) -> None:
            server.move_session(session.id, targets[session.id].to_directory)

        if header is not None and not yes and is_stdout_terminal():
            typer.echo(header, err=True)
        apply_mutation(
            database_path,
            sessions,
            output_format=output_format,
            verb=MutationVerb.RELOCATE,
            apply=apply,
            confirm=not yes,
            piped=piped,
        )

    handle_expected_errors(run)


def relocations_from_stdin(
    stream: IO[str], resolver: SessionResolver
) -> tuple[Relocation, ...]:
    """Read session moves from the output of ``sessions stranded`` or a dry run.

    JSON and JSON Lines records contribute their ``id`` and ``toDirectory``
    fields. Other input is read as tab-separated lines of session ID, current
    directory, and destination, which is what both commands print when piped.
    A record whose destination is null or ``-`` is skipped and counted on
    stderr, because ``sessions stranded`` prints one for every session whose
    destination it could not infer.
    """
    text = stream.read()
    if not text.strip():
        return ()
    if text.lstrip().startswith(("[", "{")):
        pairs = _pairs_from_json(text)
    else:
        pairs = _pairs_from_tsv(text)

    relocations: dict[str, Relocation] = {}
    skipped = 0
    for selector, destination in pairs:
        if destination is None:
            skipped += 1
            continue
        if not os.path.isabs(destination):
            raise UsageError(
                f"{selector.describe()} has a destination that is not an absolute "
                f"path: {destination!r}"
            )
        session = resolver.resolve(selector)
        relocations.setdefault(
            session.id,
            Relocation(
                session_id=session.id,
                title=session.title,
                repository=session.repository,
                from_directory=session.directory or "",
                to_directory=os.path.normpath(destination),
            ),
        )
    if skipped:
        noun = "session" if skipped == 1 else "sessions"
        typer.echo(f"Skipped {skipped} {noun} without a destination.", err=True)
    return tuple(relocations.values())


def _pairs_from_tsv(text: str) -> list[tuple[SessionSelector, str | None]]:
    pairs: list[tuple[SessionSelector, str | None]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        origin = f"stdin line {number}"
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) != 3 or not fields[0]:
            raise UsageError(
                f"{origin} is not a tab-separated session ID, directory, and "
                "destination; pipe `sessions stranded` or `sessions relocate "
                "--dry-run` output"
            )
        destination = fields[2]
        pairs.append(
            (
                SessionSelector(text=fields[0], origin=origin),
                None if destination in {"", _NO_DIRECTORY} else destination,
            )
        )
    return pairs


def _pairs_from_json(text: str) -> list[tuple[SessionSelector, str | None]]:
    try:
        documents: list[object] = [json.loads(text)]
    except ValueError:
        documents = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except ValueError as error:
                raise UsageError(f"stdin line {number} is not valid JSON") from error

    records: list[object] = []
    for document in documents:
        if isinstance(document, list):
            records.extend(cast(list[object], document))
        else:
            records.append(document)

    pairs: list[tuple[SessionSelector, str | None]] = []
    for index, record in enumerate(records, start=1):
        origin = f"stdin json record {index}"
        if not isinstance(record, Mapping):
            raise UsageError(f"{origin} is not a session record")
        mapping = cast(Mapping[str, object], record)
        identifier = mapping.get("id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise UsageError(f"{origin} has no id field")
        if "toDirectory" not in mapping:
            raise UsageError(f"{origin} has no toDirectory field")
        destination = mapping["toDirectory"]
        if destination is not None and not isinstance(destination, str):
            raise UsageError(f"{origin} has a toDirectory that is not a string")
        pairs.append(
            (
                SessionSelector(text=identifier.strip(), origin=origin),
                destination or None,
            )
        )
    return pairs


def _endpoints(old: Path, new: Path) -> tuple[str, str]:
    # OLD usually no longer exists, so it is only made absolute. NEW must exist,
    # and resolving its symbolic links records the path OpenCode itself would
    # record for a session started there.
    source = os.path.normpath(os.path.abspath(old.expanduser()))
    if not new.expanduser().is_dir():
        raise UsageError(f"{new} is not an existing directory")
    destination = os.path.realpath(new.expanduser())
    if destination == source:
        raise UsageError("OLD and NEW are the same directory")
    if destination.startswith(source.rstrip("/") + "/"):
        # Sessions already recorded under NEW would also match OLD and be moved
        # a second level down, to NEW/<NEW relative to OLD>/...
        raise UsageError(f"NEW must not be inside OLD ({source})")
    return source, destination


def _emit_plan(relocations: Sequence[Relocation], output_format: OutputFormat) -> None:
    if output_format is OutputFormat.JSON:
        emit_json_array(relocations)
    elif output_format is OutputFormat.JSONL:
        emit_jsonl(relocations)
    elif is_stdout_terminal():
        emit_table(
            ("Session ID", "Title", "From", "To"),
            (
                (r.session_id, r.title or "-", r.from_directory, r.to_directory)
                for r in relocations
            ),
        )
    else:
        emit_tsv((r.session_id, r.from_directory, r.to_directory) for r in relocations)
    count = len(relocations)
    noun = "session" if count == 1 else "sessions"
    typer.echo(f"Would relocate {count} {noun}.", err=True)
