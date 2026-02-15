"""Tests for text extraction utilities."""

from osti_segment.pipeline.text_extractor import filter_player_markers, merge_texts


class TestFilterPlayerMarkers:
    def test_removes_markers(self):
        text = "Setup: 4v4\nA\nGK\nPass to target"
        result = filter_player_markers(text)
        assert "A\n" not in result
        assert "GK\n" not in result
        assert "Setup: 4v4" in result
        assert "Pass to target" in result

    def test_preserves_non_markers(self):
        text = "Coaching Points:\nKeep ball moving\nPress high"
        result = filter_player_markers(text)
        assert result == text


class TestMergeTexts:
    def test_native_only(self):
        assert merge_texts("native text", "") == "native text"

    def test_diagram_only(self):
        assert merge_texts("", "diagram text") == "diagram text"

    def test_native_preferred_over_diagram(self):
        """When native text exists, merge returns native text only."""
        native = "Line one\nLine two"
        diagram = "Line one\nLine three"
        merged = merge_texts(native, diagram)
        assert merged == native

    def test_both_empty(self):
        assert merge_texts("", "") == ""
