"""The ``sessions relocate`` command."""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from pydantic import Field

from ...database import OpenCodeDatabase, resolve_database_path
from ...errors import UsageError
from ...models import OutputFormat, RecordModel, Session
from ...output import (
    emit_json_array,
    emit_jsonl,
    emit_table,
    emit_tsv,
    is_stdout_terminal,
)
from ...server import OpencodeServer
from ._mutations import MutationVerb, apply_mutation, handle_expected_errors


class Relocation(RecordModel):
    """A session and the directory it would be moved to."""

    session_id: str = Field(serialization_alias="id")
    title: str | None
    repository: str | None
    from_directory: str
    to_directory: str


def register(app: typer.Typer) -> None:
    """Register the session relocation command."""
    if not any(command.name == "relocate" for command in app.registered_commands):
        app.command("relocate")(relocate_sessions)


def relocate_sessions(
    context: typer.Context,
    old: Annotated[
        Path,
        typer.Argument(
            metavar="OLD", help="The directory the sessions were recorded in."
        ),
    ],
    new: Annotated[
        Path,
        typer.Argument(metavar="NEW", help="The existing directory OLD was moved to."),
    ],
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
    """
    from ...cli import get_app_context

    def run() -> None:
        source, destination = _endpoints(old, new)
        database_path = resolve_database_path(get_app_context(context).database)
        with OpenCodeDatabase(database_path) as database:
            every_session = database.all_sessions()
        relocations = plan_relocations(every_session, source, destination)
        if not relocations:
            typer.echo(f"No sessions are recorded under {source}.", err=True)
            return
        if dry_run:
            _emit_plan(relocations, output_format)
            return

        targets = {relocation.session_id: relocation for relocation in relocations}
        sessions = [session for session in every_session if session.id in targets]

        def apply(server: OpencodeServer, session: Session) -> None:
            server.move_session(session.id, targets[session.id].to_directory)

        if not yes and is_stdout_terminal():
            typer.echo(f"From {source}\n  to {destination}", err=True)
        apply_mutation(
            database_path,
            sessions,
            output_format=output_format,
            verb=MutationVerb.RELOCATE,
            apply=apply,
            confirm=not yes,
        )

    handle_expected_errors(run)


def plan_relocations(
    sessions: Sequence[Session], source: str, destination: str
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
        elif directory.startswith(source.rstrip("/") + "/"):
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
