"""edit_file and write_file must not change bytes outside the edited text."""
import asyncio

from odyssey.tools import file_ops


def run(coro):
    return asyncio.run(coro)


def test_edit_keeps_crlf_line_endings(tmp_path):
    f = tmp_path / "crlf.py"
    f.write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
    assert "Applied edit" in run(file_ops.edit_file(str(f), "b = 2", "b = 20"))
    assert f.read_bytes() == b"a = 1\r\nb = 20\r\nc = 3\r\n"


def test_multiline_edit_as_shown_by_read_file_matches_crlf_lines(tmp_path):
    f = tmp_path / "crlf.py"
    f.write_bytes(b"def f():\r\n    return 1\r\n")
    shown = run(file_ops.read_file(str(f)))
    assert "\r" not in shown  # read_file presents plain newlines
    result = run(file_ops.edit_file(str(f), "def f():\n    return 1", "def f():\n    return 2\n# done"))
    assert "Applied edit" in result
    assert f.read_bytes() == b"def f():\r\n    return 2\r\n# done\r\n"


def test_edit_keeps_lf_files_and_non_ascii_utf8(tmp_path):
    f = tmp_path / "lf.txt"
    f.write_bytes("café = 1\nx = 1\n".encode())
    assert "Applied edit" in run(file_ops.edit_file(str(f), "x = 1", "x = 2"))
    assert f.read_bytes() == "café = 1\nx = 2\n".encode()


def test_edit_keeps_a_utf8_bom(tmp_path):
    f = tmp_path / "bom.txt"
    f.write_bytes(b"\xef\xbb\xbfa\nb\n")
    assert "Applied edit" in run(file_ops.edit_file(str(f), "b", "c"))
    assert f.read_bytes() == b"\xef\xbb\xbfa\nc\n"


def test_edit_refuses_non_utf8_instead_of_replacing_bytes(tmp_path):
    f = tmp_path / "latin1.txt"
    original = b"caf\xe9 = 1\nx = 1\n"
    f.write_bytes(original)
    result = run(file_ops.edit_file(str(f), "x = 1", "x = 2"))
    assert result.startswith("Error:") and "not valid UTF-8" in result
    assert f.read_bytes() == original


def test_edit_still_rejects_missing_and_ambiguous_text(tmp_path):
    f = tmp_path / "crlf.txt"
    f.write_bytes(b"x\r\nx\r\n")
    assert "could not find" in run(file_ops.edit_file(str(f), "y\nz", "w"))
    assert "found 2 matches" in run(file_ops.edit_file(str(f), "x\n", "y\n"))
    assert f.read_bytes() == b"x\r\nx\r\n"


def test_write_file_writes_utf8_and_reports_bytes(tmp_path):
    f = tmp_path / "new.txt"
    assert run(file_ops.write_file(str(f), "café\n")) == f"Written 6 bytes to {f}"
    assert f.read_bytes() == "café\n".encode()


def test_lines_inserted_after_a_single_line_match_use_crlf(tmp_path):
    f = tmp_path / "crlf.txt"
    f.write_bytes(b"a\r\nb\r\n")
    assert "Applied edit" in run(file_ops.edit_file(str(f), "a", "a\nadded"))
    assert f.read_bytes() == b"a\r\nadded\r\nb\r\n"


def test_lines_inserted_into_an_lf_file_stay_lf(tmp_path):
    f = tmp_path / "lf.txt"
    f.write_bytes(b"a\nb\n")
    assert "Applied edit" in run(file_ops.edit_file(str(f), "a", "a\r\nadded"))
    assert f.read_bytes() == b"a\nadded\nb\n"


def test_blocks_identical_in_read_file_are_ambiguous_across_line_endings(tmp_path):
    f = tmp_path / "mixed.txt"
    original = b"x\r\ny\r\nx\ny\n"
    f.write_bytes(original)
    assert "found 2 matches" in run(file_ops.edit_file(str(f), "x\ny", "z"))
    assert f.read_bytes() == original


def test_mixed_file_edit_keeps_the_matched_block_line_ending(tmp_path):
    f = tmp_path / "mixed.txt"
    f.write_bytes(b"a\r\nb\r\nc\nd\n")
    assert "Applied edit" in run(file_ops.edit_file(str(f), "c\nd", "c\nnew\nd"))
    assert f.read_bytes() == b"a\r\nb\r\nc\nnew\nd\n"
    assert "Applied edit" in run(file_ops.edit_file(str(f), "a\nb", "a\nmid\nb"))
    assert f.read_bytes() == b"a\r\nmid\r\nb\r\nc\nnew\nd\n"


def test_regex_characters_in_the_edit_are_literal(tmp_path):
    f = tmp_path / "re.py"
    f.write_bytes(b"x = a.b(*c)\r\ny = 1\r\n")
    assert "Applied edit" in run(file_ops.edit_file(str(f), "a.b(*c)\ny", "a.b(*c)\nz"))
    assert f.read_bytes() == b"x = a.b(*c)\r\nz = 1\r\n"
    assert "could not find" in run(file_ops.edit_file(str(f), "a.b(.c)", "q"))
