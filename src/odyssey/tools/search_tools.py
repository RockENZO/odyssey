import os
import re
import subprocess
from pathlib import Path

from odyssey.core.workspace import WorkspaceError, get_workspace_root, resolve_path

MAX_GLOB_RESULTS = 100
MAX_GREP_RESULTS = 50
MAX_GREP_COLUMNS = 500


def _include_args(include: str) -> list[str]:
    """ripgrep filter for ``include``: an extension ("py", ".py") or a glob ("*.py", "src/**")."""
    include = include.strip()
    if re.search(r"[*?\[/]", include):
        return ["--glob", include]
    extension = include.removeprefix(".")
    return ["--type", extension] if extension in ("py", "js") else ["--glob", f"*.{extension}"]


async def glob(pattern: str, path: str | None = None) -> str:
    try:
        import glob as glob_mod
        root = get_workspace_root()
        search_path = resolve_path(path or ".")
        # The base directory is literal text; only the user's pattern may use wildcards.
        full_pattern = os.path.join(glob_mod.escape(search_path), pattern)
        matches = glob_mod.glob(full_pattern, recursive=True)
        if not matches:
            return "No files found matching that pattern."
        if root is not None:
            matches = [m for m in matches if Path(os.path.realpath(m)) == root
                       or root in Path(os.path.realpath(m)).parents]
            if not matches:
                return "No files found matching that pattern."
        matches.sort()
        result = "\n".join(matches[:MAX_GLOB_RESULTS])
        if len(matches) > MAX_GLOB_RESULTS:
            result += f"\n... and {len(matches) - MAX_GLOB_RESULTS} more matches"
        return result
    except WorkspaceError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error in glob: {e}"


async def grep(pattern: str, path: str | None = None, include: str | None = None) -> str:
    try:
        root = get_workspace_root()
        search_path = resolve_path(path or ".")
        # --no-follow overrides a --follow inherited from RIPGREP_CONFIG_PATH, so
        # symlinks inside the workspace cannot lead the search outside it.
        cmd = ["rg", "-n", "--no-heading", "--no-follow",
               # One minified line must not crowd out every other match.
               f"--max-columns={MAX_GREP_COLUMNS}", "--max-columns-preview"]
        if include and include.strip():
            cmd.extend(_include_args(include))
        # -e and -- keep a pattern or path that starts with "-" from being read as a flag
        # (a search for "-> None" failed, and "--pre=prog" ran prog on every file).
        cmd.extend(["-e", pattern, "--", search_path])
        result = subprocess.run(
            cmd,
            capture_output=True,
            # ripgrep anchors a --glob containing "/" at its working directory.
            cwd=search_path if os.path.isdir(search_path) else None,
            encoding="utf-8",
            errors="replace",  # a matching line need not be UTF-8
            timeout=15,
        )
        # rg exits 2 if any file could not be read, even when others matched.
        if result.returncode == 0 or result.stdout.strip():
            output = result.stdout.strip()
            lines = output.split("\n")
            if len(lines) > MAX_GREP_RESULTS:
                output = "\n".join(lines[:MAX_GREP_RESULTS]) + f"\n... and {len(lines) - MAX_GREP_RESULTS} more results"
            if result.returncode != 0:
                output += f"\n[search incomplete: {result.stderr.strip()[:500]}]"
            return output or "No matches found."
        elif result.returncode == 1:
            return "No matches found."
        else:
            return f"Error running rg: {result.stderr.strip()}"
    except WorkspaceError as e:
        return f"Error: {e}"
    except FileNotFoundError:
        return "Error: ripgrep (rg) not found. Install it with 'brew install ripgrep'"
    except Exception as e:
        return f"Error in grep: {e}"
