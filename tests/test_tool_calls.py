"""Tool-call argument parsing: malformed and non-finite arguments become {}."""
import pytest

from odyssey.core.tool_calls import parse_tool_calls


def args_of(arguments):
    return parse_tool_calls([{"function": {"name": "read", "arguments": arguments}}])[0].arguments


def test_json_string_arguments_are_parsed():
    assert args_of('{"path": "a.txt", "limit": 2.5}') == {"path": "a.txt", "limit": 2.5}


@pytest.mark.parametrize("text", [
    '{"path": "a.txt", "limit": NaN}',
    '{"limit": Infinity}',
    '{"limit": -Infinity}',
    '{"limit": 1e999}',
    '{"nested": {"values": [1, NaN]}}',
    "not json",
    "[1, 2]",
])
def test_malformed_or_non_finite_string_arguments_become_empty(text):
    assert args_of(text) == {}


def test_non_finite_values_in_dict_arguments_become_empty():
    assert args_of({"limit": float("nan")}) == {}
    assert args_of({"nested": [{"x": float("inf")}]}) == {}
    assert args_of({"path": "a.txt", "flag": True, "n": None}) == {"path": "a.txt", "flag": True, "n": None}
