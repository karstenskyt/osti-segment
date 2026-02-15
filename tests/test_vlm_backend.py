"""Tests for VLM backend utilities (JSON extraction)."""

from osti_segment.vlm.backend import extract_json_from_text


class TestExtractJsonFromText:
    def test_clean_json(self):
        result = extract_json_from_text('{"key": "value"}')
        assert result == {"key": "value"}

    def test_markdown_fenced(self):
        text = '```json\n{"key": "value"}\n```'
        result = extract_json_from_text(text)
        assert result == {"key": "value"}

    def test_with_think_tags(self):
        text = '<think>reasoning here</think>{"key": "value"}'
        result = extract_json_from_text(text)
        assert result == {"key": "value"}

    def test_nested_json(self):
        text = 'Some text before {"drills": [{"name": "Drill 1"}]} and after'
        result = extract_json_from_text(text)
        assert result is not None
        assert result["drills"][0]["name"] == "Drill 1"

    def test_no_json(self):
        result = extract_json_from_text("no json here at all")
        assert result is None

    def test_trailing_comma_fix(self):
        text = '{"key": "value",}'
        result = extract_json_from_text(text)
        assert result == {"key": "value"}
