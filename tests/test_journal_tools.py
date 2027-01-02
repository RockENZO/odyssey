import asyncio
import sqlite3
import time
from datetime import date

import pytest

from odyssey.storage.db import add_journal_entry, get_journal_entries, get_journal_entry
from odyssey.tools import journal_tools
from odyssey.tools.journal_tools import get_journal_summary_tool, parse_sentiment, save_journal_tool


@pytest.fixture(autouse=True)
def _patch_db(monkeypatch, tmp_path):
    db_path = tmp_path / "journal.db"

    def _get_db():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS journal_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                sentiment TEXT DEFAULT '',
                summary TEXT DEFAULT '',
                entry_date TEXT DEFAULT (date('now')),
                created_at TEXT DEFAULT (datetime('now'))
            );
        """)
        conn.commit()
        return conn

    monkeypatch.setattr("odyssey.storage.db._conn", None)
    monkeypatch.setattr("odyssey.storage.db.get_db", _get_db)


def _fake_llm(monkeypatch, replies):
    calls = []

    async def fake(system, prompt, temperature=0.3):
        calls.append(system)
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(journal_tools, "_llm_chat", fake)
    return calls


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("positive", "positive"),
        ("Positive.", "positive"),
        ("  NEGATIVE\n", "negative"),
        ("**neutral**", "neutral"),
        ("negative, mostly", "negative"),
        ("mixed", "neutral"),
        ("", "neutral"),
    ],
)
def test_parse_sentiment(reply, expected):
    assert parse_sentiment(reply) == expected


def test_saves_summary_and_mood(monkeypatch):
    _fake_llm(monkeypatch, [" Had a calm walk. ", "Positive."])
    out = asyncio.run(save_journal_tool("Walked by the river."))
    assert out.startswith("Journal entry saved (id=1).")
    entry = get_journal_entry(1)
    assert entry["content"] == "Walked by the river."
    assert entry["summary"] == "Had a calm walk."
    # Before the fix "Positive." did not match and was stored as neutral.
    assert entry["sentiment"] == "positive"


@pytest.mark.parametrize("failing_call", [0, 1])
def test_entry_is_kept_when_the_model_call_fails(monkeypatch, failing_call):
    replies = ["A summary.", "neutral"]
    replies[failing_call] = TimeoutError("ollama timed out")
    _fake_llm(monkeypatch, replies)
    out = asyncio.run(save_journal_tool("Long day, but I finished the report."))
    # Before the fix the entry was never written and the tool reported failure.
    assert out.startswith("Journal entry saved (id=1).")
    assert "ollama timed out" in out
    entry = get_journal_entry(1)
    assert entry["content"] == "Long day, but I finished the report."
    assert entry["summary"] == ""
    assert entry["sentiment"] == ""


def test_listing_marks_only_truncated_content(monkeypatch):
    _fake_llm(monkeypatch, [RuntimeError("down")])
    asyncio.run(save_journal_tool("short note"))
    asyncio.run(save_journal_tool("x" * 150))
    out = asyncio.run(get_journal_summary_tool(days=1))
    assert "short note\n" in out and "short note..." not in out
    assert "x" * 100 + "..." in out
    assert "📝" in out  # no mood stored when analysis failed


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs time.tzset to change the time zone")
@pytest.mark.parametrize("zone", ["Etc/GMT-14", "Etc/GMT+12"])  # one of them is always on another day than UTC
def test_entries_are_dated_and_listed_by_the_local_day(monkeypatch, zone):
    with monkeypatch.context() as patch:
        patch.setenv("TZ", zone)
        time.tzset()
        try:
            entry_id = add_journal_entry("today")
            assert get_journal_entry(entry_id)["entry_date"] == date.today().isoformat()
            assert [e["id"] for e in get_journal_entries(days=0)] == [entry_id]
        finally:
            patch.undo()
            time.tzset()
