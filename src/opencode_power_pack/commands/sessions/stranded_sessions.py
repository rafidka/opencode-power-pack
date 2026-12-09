"""The ``sessions stranded`` command."""

from collections.abc import Sequence
from typing import Annotated

import typer

from ...database import OpenCodeDatabase, resolve_database_path
from ...models import OutputFormat
from ...output import (
    emit_json_array,
    emit_jsonl,
    emit_table,
    emit_tsv,
    is_stdout_terminal,
)
from ...relocation import StrandedSession, find_stranded
from ._mutations import handle_expected_errors


def register(app: typer.Typer) -> None:
    """Register the stranded session command."""
    if not any(command.name == "stranded" for command in app.registered_commands):
        app.command("stranded")(stranded_sessions)


def stranded_sessions(
    context: typer.Context,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: table, json, or jsonl."),
    ] = OutputFormat.TABLE,
) -> None:
    """List sessions whose directory no longer exists, and where it moved.

    A destination is suggested only when a git project shows where the folder
    went, which requires OpenCode to have been opened in the new location
    once. Pipe the output into ``op2 sessions relocate`` to apply the
    suggestions. Archived and sub-agent sessions are included.
    """
    from ...cli import get_app_context

    def run() -> None:
        database_path = resolve_database_path(get_app_context(context).database)
        with OpenCodeDatabase(database_path) as database:
            stranded = find_stranded(
                database.all_sessions(), database.list_repositories()
            )
        _emit(stranded, output_format)

    handle_expected_errors(run)


def _emit(stranded: Sequence[StrandedSession], output_format: OutputFormat) -> None:
    if output_format is OutputFormat.JSON:
        emit_json_array(stranded)
    elif output_format is OutputFormat.JSONL:
        emit_jsonl(stranded)
    elif is_stdout_terminal():
        if stranded:
            emit_table(
                ("Session ID", "Title", "Directory", "Suggested directory"),
                (
                    (
                        record.session_id,
                        record.title or "-",
                        record.directory,
                        record.to_directory or "-",
                    )
                    for record in stranded
                ),
            )
    else:
        emit_tsv(
            (record.session_id, record.directory, record.to_directory or "-")
            for record in stranded
        )
    if not stranded:
        typer.echo("No stranded sessions.", err=True)
        return
    suggested = sum(record.to_directory is not None for record in stranded)
    noun = "session" if len(stranded) == 1 else "sessions"
    typer.echo(
        f"{len(stranded)} stranded {noun}; {suggested} with a suggested directory.",
        err=True,
    )
