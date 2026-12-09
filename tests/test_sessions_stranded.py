"""Tests for ``sessions stranded``."""

import json
from pathlib import Path

from typer.testing import CliRunner

from opencode_power_pack.cli import app

runner = CliRunner()


def test_lists_sessions_whose_directory_is_missing(opencode_database: Path) -> None:
    # None of the fixture's /workspace or /worktrees directories exist, and
    # their moved folders sit directly under /, so no search is made.
    result = runner.invoke(
        app,
        [
            "--database",
            str(opencode_database),
            "sessions",
            "stranded",
            "--format",
            "json",
        ],
        env={"NO_COLOR": "1"},
    )

    assert result.exit_code == 0, result.output
    records = json.loads(result.stdout)
    assert [record["id"] for record in records] == [
        "session-archived",
        "session-root",
        "session-child",
        "session-other",
        "session-root-second",
    ]
    assert records[0] == {
        "id": "session-archived",
        "title": "Archived needle",
        "repository": "widget",
        "directory": "/workspace/acme/widget",
        "movedFolder": "/workspace",
        "toDirectory": None,
    }
    assert "5 stranded sessions; 0 with a suggested directory." in result.stderr


def test_piped_output_is_tab_separated(opencode_database: Path) -> None:
    result = runner.invoke(
        app,
        ["--database", str(opencode_database), "sessions", "stranded"],
        env={"NO_COLOR": "1"},
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0] == (
        "session-archived\t/workspace/acme/widget\t-"
    )
