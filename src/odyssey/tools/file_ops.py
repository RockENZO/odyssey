import os
from pathlib import Path

from odyssey.core.workspace import WorkspaceError, resolve_path as _resolve_path


def _as_crlf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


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
        # read_file shows CRLF lines with plain newlines, so match an edit
        # written that way against the file's own CRLF line endings.
        if old_string not in content and "\r\n" in content and "\n" in old_string:
            old_string, new_string = _as_crlf(old_string), _as_crlf(new_string)
        if old_string not in content:
            return f"Error: could not find the specified text in {path}"
        count = content.count(old_string)
        if count > 1:
            return f"Error: found {count} matches. Provide more context to identify the correct match."
        content = content.replace(old_string, new_string, 1)
        with open(fpath, "wb") as f:
            f.write(content.encode("utf-8"))
        return f"Applied edit to {path} ({len(old_string)} chars → {len(new_string)} chars)"
    except WorkspaceError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error editing file: {e}"
