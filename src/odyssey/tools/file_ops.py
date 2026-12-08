import os
import re
from pathlib import Path

from odyssey.core.workspace import WorkspaceError, resolve_path as _resolve_path


def _line_ending(text: str, default: str) -> str:
    """The more common line ending in ``text``, or ``default`` if it has none."""
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    if crlf == lf == 0:
        return default
    return "\r\n" if crlf > lf else "\n"


def _newline_tolerant(old: str) -> re.Pattern[str]:
    """Match ``old`` with each newline standing for either LF or CRLF.

    read_file shows every line ending as a plain newline, so this is the text the
    model saw, whatever the file's own line endings are.
    """
    lines = old.replace("\r\n", "\n").split("\n")
    return re.compile("\r?\n".join(re.escape(line) for line in lines))


async def read_file(path: str, offset: int = 0, limit: int = 2000) -> str:
    try:
        fpath = _resolve_path(path)
        if not os.path.isfile(fpath):
            return f"Error: file not found: {path}"
        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        total = len(lines)
        start = offset
        end = offset + limit if limit else total
        selected = lines[start:end]
        result = []
        for i, line in enumerate(selected, start + 1):
            result.append(f"{i}:{line}")
        output = "".join(result)
        if end < total:
            output += f"\n... ({total - end} more lines)"
        return output
    except WorkspaceError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error reading file: {e}"


async def write_file(path: str, content: str) -> str:
    try:
        fpath = _resolve_path(path)
        parent = os.path.dirname(fpath)
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        data = content.encode("utf-8")
        with open(fpath, "wb") as f:
            f.write(data)
        return f"Written {len(data)} bytes to {path}"
    except WorkspaceError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error writing file: {e}"


async def edit_file(path: str, old_string: str, new_string: str) -> str:
    try:
        fpath = _resolve_path(path)
        if not os.path.isfile(fpath):
            return f"Error: file not found: {path}"
        # The whole file is written back, so read and write bytes: a text-mode
        # round trip turned every CRLF into LF, and errors="replace" saved U+FFFD
        # over any byte that was not valid in the locale encoding.
        with open(fpath, "rb") as f:
            raw = f.read()
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            return (
                f"Error: {path} is not valid UTF-8, so edit_file will not rewrite it; "
                "use bash for binary or non-UTF-8 files"
            )
        # Count matches across both line endings, so text that read_file shows
        # twice is ambiguous even if one copy uses CRLF and the other LF.
        matches = list(_newline_tolerant(old_string).finditer(content))
        if not matches:
            return f"Error: could not find the specified text in {path}"
        if len(matches) > 1:
            return f"Error: found {len(matches)} matches. Provide more context to identify the correct match."
        match = matches[0]
        # New lines take the matched text's line ending, or the file's when the
        # match is a single line.
        eol = _line_ending(match.group(), _line_ending(content, "\n"))
        replacement = new_string.replace("\r\n", "\n").replace("\n", eol)
        content = content[: match.start()] + replacement + content[match.end():]
        with open(fpath, "wb") as f:
            f.write(content.encode("utf-8"))
        return f"Applied edit to {path} ({len(match.group())} chars → {len(replacement)} chars)"
    except WorkspaceError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error editing file: {e}"
