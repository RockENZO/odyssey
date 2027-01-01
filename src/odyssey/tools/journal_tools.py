from odyssey.storage.db import add_journal_entry, get_journal_entries

_SENTIMENTS = ("positive", "negative", "neutral")
_PREVIEW_CHARS = 100


async def _llm_chat(system: str, prompt: str, temperature: float = 0.3) -> str:
    from odyssey.llm.client import chat_completion
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    resp = await chat_completion(messages, include_tools=False, temperature=temperature)
    return resp["message"]["content"]


def parse_sentiment(reply: str) -> str:
    """Map the model's one-word answer to a stored sentiment.

    Small models often reply "Positive." or "**negative**"; those used to be
    stored as neutral. Anything that is not one of the three words is neutral.
    """
    words = (reply or "").strip().lower().split()
    word = words[0].strip(" \t.,;:!\"'`*_") if words else ""
    return word if word in _SENTIMENTS else "neutral"


async def save_journal_tool(content: str) -> str:
    # The summary and mood are extras. A failed or timed-out model call must
    # not throw away what the user wrote, so the entry is saved either way.
    note = ""
    try:
        summary = (await _llm_chat(
            "You are a thoughtful journal assistant. Summarize the following journal entry in 1-2 sentences.",
            content,
            temperature=0.3,
        )).strip()
        sentiment = parse_sentiment(await _llm_chat(
            "Analyze the sentiment of this journal entry. Respond with one word only: positive, negative, or neutral.",
            content,
            temperature=0.1,
        ))
    except Exception as e:
        summary, sentiment = "", ""
        note = f"\n\nSummary and mood were not generated: {e}"
    try:
        entry_id = add_journal_entry(content, sentiment=sentiment, summary=summary)
    except Exception as e:
        return f"Failed to save journal entry: {e}"
    if note:
        return f"Journal entry saved (id={entry_id}).{note}"
    return f"Journal entry saved (id={entry_id}).\n\nSummary: {summary}\nMood: {sentiment}"


def _preview(entry: dict) -> str:
    if entry.get("summary"):
        return entry["summary"]
    content = entry["content"]
    if len(content) > _PREVIEW_CHARS:
        return content[:_PREVIEW_CHARS] + "..."
    return content


async def get_journal_summary_tool(days: int = 7) -> str:
    try:
        entries = get_journal_entries(days=days)
        if not entries:
            return "No journal entries found in that period."
        lines = [f"Journal entries from the last {days} days:\n"]
        for e in entries:
            mood_icon = {"positive": "😊", "negative": "😔", "neutral": "😐"}.get(e.get("sentiment", ""), "📝")
            lines.append(f"  [{e['id']}] {e['entry_date']} {mood_icon}")
            lines.append(f"       {_preview(e)}")
            lines.append("")
        return "\n".join(lines)
    except Exception as e:
        return f"Failed to get journal summary: {e}"
