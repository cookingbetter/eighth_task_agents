import json

import pytest

from tools import calculator, read_local_file, text_search


def test_calculator_multiplies():
    result = json.loads(calculator.invoke({"expression": "17 * 24"}))

    assert result == {"expression": "17 * 24", "value": "408"}


def test_calculator_rejects_exponent_and_calls():
    with pytest.raises(ValueError, match="не поддерживается"):
        calculator.invoke({"expression": "2 ** 3"})
    with pytest.raises(ValueError, match="не поддерживается"):
        calculator.invoke({"expression": "abs(2)"})


def test_read_local_file_returns_note():
    result = json.loads(read_local_file.invoke({"path": "australia.txt"}))

    assert result["path"] == "australia.txt"
    assert "Канберра" in result["content"]


def test_read_local_file_rejects_path_escape():
    with pytest.raises(ValueError, match="examples/files"):
        read_local_file.invoke({"path": "../main.py"})


def test_text_search_finds_canberra():
    result = json.loads(text_search.invoke({"query": "Канберра"}))

    assert result["matches"]
    assert result["matches"][0]["path"] == "australia.txt"
    assert "Канберра" in result["matches"][0]["text"]
