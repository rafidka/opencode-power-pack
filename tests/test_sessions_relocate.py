"""Tests for ``sessions relocate``."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from opencode_power_pack.cli import app
from opencode_power_pack.errors import OpencodeServerError

runner = CliRunner()


class _FakeServer:
    """Records the moves a command asked OpenCode to perform."""

    def __init__(self, failing: frozenset[str] = frozenset()) -> None:
        self.moved: list[tuple[str, str]] = []
        self.failing = failing

    def move_session(self, session_id: str, directory: str) -> None:
        if session_id in self.failing:
            raise OpencodeServerError(
                f"opencode returned HTTP 400: Directory does not exist: {directory}"
            )
        self.moved.append((session_id, directory))


def _install(monkeypatch: pytest.MonkeyPatch, fake: _FakeServer) -> _FakeServer:
    from opencode_power_pack.commands.sessions import _mutations

    @contextmanager
    def factory(_: Path) -> Iterator[_FakeServer]:
        yield fake

    monkeypatch.setattr(_mutations, "opencode_server", factory)
    return fake


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _FakeServer:
    return _install(monkeypatch, _FakeServer())


@pytest.fixture
def new_root(tmp_path: Path) -> Path:
    root = tmp_path / "moved" / "widget"
    root.mkdir(parents=True)
    return root


def invoke(database: Path, *arguments: str, stdin: str | None = None) -> Result:
    return runner.invoke(
        app,
        ["--database", str(database), "sessions", "relocate", *arguments],
        input=stdin,
        env={"NO_COLOR": "1"},
    )


def test_moves_sessions_under_old_to_the_same_place_under_new(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    result = invoke(opencode_database, "/workspace/acme/widget", str(new_root), "--yes")

    assert result.exit_code == 0, result.output
    assert sorted(server.moved) == [
        ("session-archived", str(new_root)),
        ("session-child", str(new_root / "packages" / "child")),
        ("session-root", str(new_root)),
    ]
    assert "Relocated 3 sessions." in result.stderr


def test_matches_whole_path_components_only(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    result = invoke(opencode_database, "/workspace/acme/wid", str(new_root), "--yes")

    assert result.exit_code == 0, result.output
    assert server.moved == []
    assert "No sessions are recorded under /workspace/acme/wid." in result.stderr


def test_dry_run_lists_moves_without_contacting_opencode(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    result = invoke(
        opencode_database,
        "/workspace/acme/widget/packages",
        str(new_root),
        "--dry-run",
        "--format",
        "json",
    )

    assert result.exit_code == 0, result.output
    assert server.moved == []
    assert json.loads(result.stdout) == [
        {
            "id": "session-child",
            "title": "Child workspace needle",
            "repository": "widget-child",
            "fromDirectory": "/workspace/acme/widget/packages/child",
            "toDirectory": str(new_root / "child"),
        }
    ]
    assert "Would relocate 1 session." in result.stderr


def test_requires_confirmation_when_not_interactive(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    result = invoke(opencode_database, "/workspace/acme/widget", str(new_root))

    assert result.exit_code == 2
    assert "--yes" in result.stderr
    assert server.moved == []


@pytest.mark.parametrize(
    ("new", "message"),
    [
        ("missing", "is not an existing directory"),
        ("inside", "must not be inside OLD"),
        ("same", "are the same directory"),
    ],
)
def test_rejects_unusable_destinations(
    opencode_database: Path,
    server: _FakeServer,
    tmp_path: Path,
    new: str,
    message: str,
) -> None:
    old = tmp_path / "old"
    (old / "inside").mkdir(parents=True)
    destination = {
        "missing": tmp_path / "missing",
        "inside": old / "inside",
        "same": old,
    }[new]

    result = invoke(opencode_database, str(old), str(destination), "--yes")

    assert result.exit_code == 2
    assert message in result.stderr
    assert server.moved == []


def test_reports_sessions_opencode_refused(
    opencode_database: Path, monkeypatch: pytest.MonkeyPatch, new_root: Path
) -> None:
    fake = _install(monkeypatch, _FakeServer(failing=frozenset({"session-child"})))

    result = invoke(
        opencode_database,
        "/workspace/acme/widget",
        str(new_root),
        "--yes",
        "--format",
        "jsonl",
    )

    assert result.exit_code == 1
    assert {session for session, _ in fake.moved} == {
        "session-root",
        "session-archived",
    }
    outcomes = {
        record["id"]: record for record in map(json.loads, result.stdout.splitlines())
    }
    assert outcomes["session-child"]["status"] == "failed"
    assert "Directory does not exist" in outcomes["session-child"]["error"]


def test_reads_tab_separated_moves_and_skips_rows_without_a_destination(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    piped = (
        f"session-root\t/workspace/acme/widget\t{new_root}\n"
        "session-child\t/workspace/acme/widget/packages/child\t-\n"
    )

    result = invoke(opencode_database, "--yes", stdin=piped)

    assert result.exit_code == 0, result.output
    assert server.moved == [("session-root", str(new_root))]
    assert "Skipped 1 session without a destination." in result.stderr


def test_reads_json_records_such_as_stranded_output(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    records = [
        {"id": "session-other", "directory": "/x", "toDirectory": str(new_root)},
        {"id": "session-child", "directory": "/y", "toDirectory": None},
    ]

    as_array = invoke(opencode_database, "--yes", stdin=json.dumps(records))
    assert as_array.exit_code == 0, as_array.output
    as_lines = invoke(
        opencode_database,
        "--yes",
        stdin="\n".join(json.dumps(record) for record in records),
    )
    assert as_lines.exit_code == 0, as_lines.output

    assert server.moved == [("session-other", str(new_root))] * 2


def test_a_dry_run_of_piped_moves_can_be_piped_again(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    planned = invoke(
        opencode_database, "/workspace/acme/widget", str(new_root), "--dry-run"
    )
    assert planned.exit_code == 0, planned.output

    result = invoke(opencode_database, "--yes", stdin=planned.stdout)

    assert result.exit_code == 0, result.output
    assert len(server.moved) == 3


def test_piped_moves_require_yes(
    opencode_database: Path, server: _FakeServer, new_root: Path
) -> None:
    result = invoke(
        opencode_database, stdin=f"session-root\t/workspace/acme/widget\t{new_root}\n"
    )

    assert result.exit_code == 2
    assert "--yes" in result.stderr
    assert server.moved == []


@pytest.mark.parametrize(
    ("stdin", "message"),
    [
        ("session-root\t/workspace/acme/widget\n", "stdin line 1 is not"),
        ("session-root\t/a\trelative/path\n", "not an absolute path"),
        ('{"id": "session-root"}', "has no toDirectory field"),
        ("nope\t/a\t/b\n", "no session matches"),
    ],
)
def test_rejects_unusable_piped_input(
    opencode_database: Path, server: _FakeServer, stdin: str, message: str
) -> None:
    result = invoke(opencode_database, "--yes", stdin=stdin)

    assert result.exit_code == 2
    assert message in result.stderr
    assert server.moved == []


def test_requires_both_old_and_new(
    opencode_database: Path, server: _FakeServer
) -> None:
    result = invoke(opencode_database, "/workspace/acme/widget", "--yes")

    assert result.exit_code == 2
    assert "both OLD and NEW" in result.stderr
