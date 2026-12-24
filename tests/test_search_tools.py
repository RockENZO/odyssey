"""What the glob and grep tools hand back to the model."""
import asyncio
import os
import shutil

import pytest

from odyssey.core import workspace
from odyssey.tools import search_tools

needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")


@pytest.fixture
def root(tmp_path):
    workspace.set_workspace_root(tmp_path)
    yield tmp_path
    workspace.set_workspace_root(None)


def run(coro):
    return asyncio.run(coro)


def test_glob_lists_at_most_the_limit_and_counts_the_rest(root):
    for i in range(130):
        (root / f"f{i:03d}.txt").touch()
    lines = run(search_tools.glob("*.txt")).splitlines()
    assert len(lines) == 101  # used to list all 130 and still claim 30 more
    assert lines[99].endswith("f099.txt")
    assert lines[100] == "... and 30 more matches"


@needs_rg
@pytest.mark.parametrize("include, found", [
    ("ts", {"a.ts", "b.test.ts"}),
    (".ts", {"a.ts", "b.test.ts"}),
    ("*.ts", {"a.ts", "b.test.ts"}),
    (" *.test.ts ", {"b.test.ts"}),
    ("src/*.ts", {"a.ts"}),
    ("{ts,py}", {"a.ts", "b.test.ts", "c.py"}),
    ("py", {"c.py"}),
    (".py", {"c.py"}),
    ("", {"a.ts", "b.test.ts", "c.py"}),
])
def test_grep_include_takes_an_extension_or_a_glob(root, include, found):
    # "*.ts" used to become "*.*.ts", which reported that nothing matched.
    (root / "src").mkdir()
    for name in ("src/a.ts", "b.test.ts", "c.py"):
        (root / name).write_text("needle\n")
    out = run(search_tools.grep("needle", include=include))
    assert {os.path.basename(line.split(":")[0]) for line in out.splitlines()} == found


@needs_rg
def test_grep_keeps_matches_when_another_file_cannot_be_read(root, monkeypatch):
    # ripgrep exits 2 for any unreadable file. A stand-in is used because root can read everything.
    (root / "a.txt").write_text("needle\n")
    fake = root / "bin" / "rg"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\necho "a.txt:1:needle"\necho "rg: locked.txt: Permission denied" >&2\nexit 2\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    out = run(search_tools.grep("needle"))
    assert out.splitlines()[0] == "a.txt:1:needle"
    assert "search incomplete" in out and "locked.txt: Permission denied" in out


@needs_rg
def test_grep_still_reports_an_invalid_pattern(root):
    assert run(search_tools.grep("(")).startswith("Error running rg:")


@needs_rg
def test_grep_returns_matches_from_a_file_that_is_not_utf8(root):
    (root / "latin1.txt").write_bytes("needle caf\u00e9\n".encode("latin-1"))
    assert "latin1.txt:1:needle caf\ufffd" in run(search_tools.grep("needle"))


@needs_rg
def test_grep_cuts_a_very_long_line_but_keeps_other_matches(root):
    (root / "a.min.js").write_text("needle" + "x" * 200_000 + "\n")
    (root / "b.py").write_text("needle = 1\n")
    out = run(search_tools.grep("needle"))
    assert len(out) < 2_000
    assert "a.min.js:1:needle" in out and "b.py:1:needle = 1" in out
