"""Tests for response and internal models."""

from osti_segment.models.internal import BoundingBox, DrillExtraction, PositionedLine
from osti_segment.models.response import (
    DrillSegmentation,
    PageSegmentation,
    SegmentationResponse,
    TextLine,
)


class TestBoundingBox:
    def test_area(self):
        bb = BoundingBox(0, 0, 100, 200)
        assert bb.area == 20000

    def test_zero_area(self):
        bb = BoundingBox(0, 0, 0, 0)
        assert bb.area == 0

    def test_width_height(self):
        bb = BoundingBox(10, 20, 110, 220)
        assert bb.width == 100
        assert bb.height == 200

    def test_contains_point(self):
        bb = BoundingBox(0, 0, 100, 100)
        assert bb.contains_point(50, 50)
        assert not bb.contains_point(150, 50)

    def test_overlap_fraction(self):
        bb1 = BoundingBox(0, 0, 100, 100)
        bb2 = BoundingBox(50, 50, 150, 150)
        frac = bb1.overlap_fraction(bb2)
        assert 0.24 < frac < 0.26  # 50*50 / 100*100 = 0.25

    def test_no_overlap(self):
        bb1 = BoundingBox(0, 0, 100, 100)
        bb2 = BoundingBox(200, 200, 300, 300)
        assert bb1.overlap_fraction(bb2) == 0.0


class TestDrillExtraction:
    def test_defaults(self):
        ext = DrillExtraction(
            drill_index=0,
            page_num=1,
            drill_name="Test Drill",
            native_text="some text",
            diagram_text="",
            merged_text="some text",
            diagram_image=b"",
            diagram_width=0,
            diagram_height=0,
        )
        assert ext.positioned_lines == []
        assert ext.overall_bbox == []
        assert ext.text_bbox == []
        assert ext.diagram_bbox == []


class TestSegmentationResponse:
    def test_minimal_response(self):
        resp = SegmentationResponse(
            source_filename="test.pdf",
            render_dpi=300,
            pages=[
                PageSegmentation(
                    page_num=1,
                    page_size=[2480, 3508],
                    drills=[
                        DrillSegmentation(
                            drill_index=0,
                            drill_name="Warm Up",
                            overall_bbox=[0, 0, 2480, 1700],
                            text_bbox=[0, 0, 1200, 1700],
                            diagram_bbox=[1200, 0, 2480, 1700],
                            merged_text="Setup: 4v4 in 30x20 area",
                            text_lines=[
                                TextLine(text="Setup:", bbox=[10, 10, 100, 30]),
                                TextLine(text="4v4 in 30x20 area", bbox=[10, 35, 300, 55]),
                            ],
                        )
                    ],
                )
            ],
        )
        assert resp.version == "0.1.0"
        assert len(resp.pages) == 1
        assert len(resp.pages[0].drills) == 1
        assert resp.pages[0].drills[0].drill_name == "Warm Up"
        assert len(resp.pages[0].drills[0].text_lines) == 2
        assert resp.page_images is None
        assert resp.drill_crop_images is None

    def test_roundtrip_json(self):
        resp = SegmentationResponse(
            source_filename="test.pdf",
            render_dpi=300,
            pages=[
                PageSegmentation(
                    page_num=1,
                    page_size=[800, 600],
                    header_bbox=[0, 0, 800, 50],
                    header_text="Session Plan Title",
                    drills=[],
                )
            ],
        )
        json_str = resp.model_dump_json()
        restored = SegmentationResponse.model_validate_json(json_str)
        assert restored.source_filename == "test.pdf"
        assert restored.pages[0].header_bbox == [0, 0, 800, 50]
        assert restored.pages[0].drills == []
