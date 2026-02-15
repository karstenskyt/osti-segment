"""Ground truth validation against external test data fixtures.

Validates that stored expected.json files contain the correct segments,
bounding boxes, text content, diagram text, and text box detections.
Any regression in osti-segment output will cause failures here.

Requires: OSTI_TEST_DATA environment variable pointing to the
test data directory, or the directory as a sibling of this project.

Run:
    .venv\\Scripts\\python -m pytest tests/test_ground_truth.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from osti_segment.models.response import SegmentationResponse

# Maximum pixel deviation for bbox coordinate checks (at 300 DPI).
# 50px at 300 DPI ~ 0.17 inches.
BBOX_TOLERANCE = 50.0

# Snapshots are stored in <test-data>/tests/snapshots/segment/
# and resolved dynamically from the discovered test data directory.
_SNAPSHOTS_DIR: Path | None = None


# ---------------------------------------------------------------------------
# Per-session ground truth expectations
#
# bbox values are approximate — taken from accepted expected.json and
# rounded to nearest integer for readability. Tests use BBOX_TOLERANCE.
# ---------------------------------------------------------------------------

SESSIONS = {
    "nielsen": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [2480, 3509],
                "has_header": True,
                "header_bbox": [385, 81, 2371, 249],
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "Coach-Goalkeeper(s)",
                        "overall_bbox": [93, 340, 2369, 1864],
                        "text_bbox": [105, 352, 2345, 1852],
                        "diagram_bbox": [1265, 472, 2357, 1109],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 27,
                    },
                ],
            },
            2: {
                "page_size": [2480, 3509],
                "has_header": False,
                "drills": [
                    {
                        "drill_index": 1,
                        "drill_name": "Coach-Goalkeeper(s)-Field Players",
                        "overall_bbox": [93, 48, 2369, 1541],
                        "text_bbox": [105, 60, 1745, 1529],
                        "diagram_bbox": [1265, 180, 2357, 817],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 26,
                    },
                    {
                        "drill_index": 2,
                        "drill_name": "Coach-Goalkeeper(s)-Team",
                        "overall_bbox": [93, 1706, 2369, 3002],
                        "text_bbox": [105, 1718, 2022, 2990],
                        "diagram_bbox": [1265, 1839, 2357, 2475],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 22,
                    },
                ],
            },
        },
    },
    "nielsen_press": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [2480, 3509],
                "has_header": True,
                "header_bbox": [385, 81, 2371, 249],
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "Activation (15 mins)",
                        "overall_bbox": [93, 309, 2369, 1436],
                        "text_bbox": [105, 321, 1258, 1424],
                        "diagram_bbox": [1265, 442, 2357, 1079],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 19,
                    },
                    {
                        "drill_index": 1,
                        "drill_name": "Small-Sided (30 mins)",
                        "overall_bbox": [93, 1559, 2369, 2642],
                        "text_bbox": [105, 1571, 1182, 2630],
                        "diagram_bbox": [1265, 1691, 2357, 2328],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 16,
                    },
                ],
            },
            2: {
                "page_size": [2480, 3509],
                "has_header": False,
                "drills": [
                    {
                        "drill_index": 2,
                        "drill_name": "Scenarios (8v11) (30 mins)",
                        "overall_bbox": [93, 48, 2369, 1381],
                        "text_bbox": [105, 60, 1191, 1369],
                        "diagram_bbox": [1265, 180, 2357, 817],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 22,
                    },
                    {
                        "drill_index": 3,
                        "drill_name": "Game (11v11) (15 mins)",
                        "overall_bbox": [93, 1503, 2369, 2405],
                        "text_bbox": [105, 1515, 1213, 2393],
                        "diagram_bbox": [1265, 1636, 2357, 2272],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 14,
                    },
                ],
            },
        },
    },
    "roberts": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [2480, 3509],
                "has_header": True,
                "header_bbox": [72, 81, 2369, 350],
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "COACH-GK(S) 1",
                        "overall_bbox": [93, 414, 2369, 1195],
                        "text_bbox": [105, 426, 1209, 1126],
                        "diagram_bbox": [1265, 546, 2357, 1183],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 14,
                    },
                    {
                        "drill_index": 1,
                        "drill_name": "COACH-GK(S) 2",
                        "overall_bbox": [93, 1322, 2369, 2310],
                        "text_bbox": [105, 1334, 1209, 2298],
                        "diagram_bbox": [1265, 1454, 2357, 2091],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 20,
                    },
                    {
                        "drill_index": 2,
                        "drill_name": "COACH-GK-FIELD PLAYERS",
                        "overall_bbox": [93, 2445, 2369, 3344],
                        "text_bbox": [105, 2457, 1209, 3332],
                        "diagram_bbox": [1265, 2577, 2357, 3214],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 18,
                    },
                ],
            },
            2: {
                "page_size": [2480, 3509],
                "has_header": False,
                "drills": [
                    {
                        "drill_index": 3,
                        "drill_name": "COACH-GK-TEAM",
                        "overall_bbox": [93, 48, 2369, 829],
                        "text_bbox": [105, 60, 1193, 572],
                        "diagram_bbox": [1265, 180, 2357, 817],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 10,
                    },
                ],
            },
        },
    },
    "sfa": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [3300, 2550],
                "has_header": False,
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "Warm up",
                        "overall_bbox": [0, 314, 3300, 2111],
                        "text_bbox": [1111, 326, 3300, 1787],
                        "diagram_bbox": [0, 344, 3300, 2099],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 19,
                    },
                ],
            },
            2: {
                "page_size": [3300, 2550],
                "has_header": False,
                "drills": [
                    {
                        "drill_index": 1,
                        "drill_name": "Technical Practice",
                        "overall_bbox": [0, 335, 3300, 2215],
                        "text_bbox": [2481, 366, 3294, 2033],
                        "diagram_bbox": [0, 347, 3300, 2203],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 23,
                    },
                ],
            },
            3: {
                "page_size": [3300, 2550],
                "has_header": False,
                "drills": [
                    {
                        "drill_index": 2,
                        "drill_name": "Fun Game",
                        "overall_bbox": [0, 336, 3300, 2215],
                        "text_bbox": [2502, 366, 3280, 2138],
                        "diagram_bbox": [1, 348, 3300, 2203],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 25,
                    },
                ],
            },
        },
    },
    "wheddon": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [3755, 3946],
                "has_header": True,
                "header_bbox": [78, 76, 3178, 455],
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "HANDLING PROGRESSION",
                        "overall_bbox": [72, 478, 3684, 2103],
                        "text_bbox": [2913, 490, 3672, 1354],
                        "diagram_bbox": [84, 491, 2902, 2091],
                        "diagram_text_boxes_count": 1,
                        "diagram_text_boxes": [
                            [896, 1411, 2008, 1927],
                        ],
                        "text_lines_count": 14,
                    },
                    {
                        "drill_index": 1,
                        "drill_name": "IN/OUT OF POSSESSION",
                        "overall_bbox": [60, 2120, 3690, 3806],
                        "text_bbox": [72, 2132, 3678, 3794],
                        "diagram_bbox": [84, 2133, 2902, 3733],
                        "diagram_text_boxes_count": 1,
                        "diagram_text_boxes": [
                            [1100, 3261, 1836, 3653],
                        ],
                        "text_lines_count": 19,
                    },
                ],
            },
        },
    },
    "wilkinson_cutbacks": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [3755, 3946],
                "has_header": True,
                "header_bbox": [87, 58, 2916, 453],
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "Practice 1",
                        "overall_bbox": [66, 469, 3687, 2117],
                        "text_bbox": [2913, 488, 3675, 1592],
                        "diagram_bbox": [78, 481, 2914, 2105],
                        "diagram_text_boxes_count": 1,
                        "diagram_text_boxes": [
                            [386, 1625, 2410, 2085],
                        ],
                        "text_lines_count": 13,
                    },
                    {
                        "drill_index": 1,
                        "drill_name": "Practice 1 - Progressions",
                        "overall_bbox": [60, 2112, 3689, 3806],
                        "text_bbox": [72, 2131, 3677, 3794],
                        "diagram_bbox": [78, 2124, 2914, 3748],
                        "diagram_text_boxes_count": 1,
                        "diagram_text_boxes": [
                            [434, 3164, 2322, 3716],
                        ],
                        "text_lines_count": 12,
                    },
                ],
            },
            2: {
                "page_size": [3755, 3946],
                "has_header": True,
                "header_bbox": [87, 58, 2894, 387],
                "drills": [
                    {
                        "drill_index": 2,
                        "drill_name": "Conditional Game",
                        "overall_bbox": [66, 469, 3691, 2117],
                        "text_bbox": [2913, 488, 3679, 1928],
                        "diagram_bbox": [78, 481, 2914, 2105],
                        "diagram_text_boxes_count": 2,
                        "diagram_text_boxes": [
                            [118, 1321, 2198, 2057],
                            [1718, 1853, 2890, 2061],
                        ],
                        "text_lines_count": 22,
                    },
                    {
                        "drill_index": 3,
                        "drill_name": "5 Elements",
                        "overall_bbox": [60, 2112, 3689, 3806],
                        "text_bbox": [72, 2131, 3677, 3794],
                        "diagram_bbox": [78, 2124, 2914, 3748],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 19,
                    },
                ],
            },
        },
    },
    "wilkinson_backpasses": {
        "source_filename": "source.pdf",
        "render_dpi": 300,
        "pages": {
            1: {
                "page_size": [3755, 3992],
                "has_header": True,
                "header_bbox": [342, 58, 3022, 277],
                "drills": [
                    {
                        "drill_index": 0,
                        "drill_name": "Dynamic session - receiving back pass, passing, crosses and shot stopping",
                        "overall_bbox": [60, 288, 3689, 3868],
                        "text_bbox": [72, 300, 3677, 3856],
                        "diagram_bbox": [87, 559, 3668, 2559],
                        "diagram_text_boxes_count": 0,
                        "text_lines_count": 9,
                    },
                ],
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _discover_test_data() -> Path | None:
    """Find the test data directory."""
    global _SNAPSHOTS_DIR

    env_path = os.environ.get("OSTI_TEST_DATA")
    if env_path:
        p = Path(env_path)
        if p.is_dir():
            _SNAPSHOTS_DIR = p / "tests" / "snapshots" / "segment"
            return p

    project_root = Path(__file__).resolve().parent.parent
    parent = project_root.parent
    for d in sorted(parent.iterdir()):
        if not d.is_dir():
            continue
        for sub in d.iterdir():
            if sub.is_dir() and (sub / "segment" / "expected.json").exists():
                _SNAPSHOTS_DIR = d / "tests" / "snapshots" / "segment"
                return d
    return None


def _load_expected(test_data_dir: Path, session_name: str) -> dict:
    path = test_data_dir / session_name / "segment" / "expected.json"
    assert path.exists(), f"Missing fixture: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_bbox_approx(actual: list[float], expected: list[float], label: str):
    """Assert that each coordinate of a bbox is within BBOX_TOLERANCE."""
    assert len(actual) == 4 and len(expected) == 4, (
        f"{label}: bbox must have 4 coordinates"
    )
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert abs(a - e) <= BBOX_TOLERANCE, (
            f"{label}: coordinate [{i}] = {a:.1f}, expected ~{e:.1f} "
            f"(tolerance={BBOX_TOLERANCE}px)"
        )


def _load_snapshot(filename: str) -> str | None:
    if _SNAPSHOTS_DIR is None:
        return None
    path = _SNAPSHOTS_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


# ---------------------------------------------------------------------------
# Dynamic parametrization
# ---------------------------------------------------------------------------


def pytest_generate_tests(metafunc):
    """Dynamically parametrize session_data with discovered sessions."""
    if "session_data" not in metafunc.fixturenames:
        return

    test_data = _discover_test_data()
    if test_data is None:
        metafunc.parametrize("session_data", [], indirect=True)
        return

    # Only parametrize with sessions that exist in both SESSIONS dict and on disk
    available = []
    for name in SESSIONS:
        if (test_data / name / "segment" / "expected.json").exists():
            available.append(name)

    metafunc.parametrize("session_data", available, indirect=True)


@pytest.fixture
def session_data(request):
    """Load expected.json and return (name, data, expectations)."""
    name = request.param
    test_data = _discover_test_data()
    if test_data is None:
        pytest.skip("Test data directory not found")
    data = _load_expected(test_data, name)
    return name, data, SESSIONS[name]


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


class TestSchemaValidation:
    """Verify expected.json parses as a valid SegmentationResponse."""

    def test_parses_as_segmentation_response(self, session_data):
        name, data, _ = session_data
        resp = SegmentationResponse.model_validate(data)
        assert resp.version == "0.1.0", f"{name}: unexpected version"
        assert len(resp.pages) > 0, f"{name}: no pages"


# ---------------------------------------------------------------------------
# Response structure
# ---------------------------------------------------------------------------


class TestResponseStructure:
    """Verify top-level SegmentationResponse fields."""

    def test_source_filename(self, session_data):
        name, data, expect = session_data
        assert data["source_filename"] == expect["source_filename"]

    def test_render_dpi(self, session_data):
        name, data, expect = session_data
        assert data["render_dpi"] == expect["render_dpi"]

    def test_page_count(self, session_data):
        name, data, expect = session_data
        assert len(data["pages"]) == len(expect["pages"]), (
            f"{name}: expected {len(expect['pages'])} pages, got {len(data['pages'])}"
        )


# ---------------------------------------------------------------------------
# Page structure
# ---------------------------------------------------------------------------


class TestPageStructure:
    """Verify per-page layout fields."""

    def test_page_nums_match(self, session_data):
        name, data, expect = session_data
        actual_nums = {p["page_num"] for p in data["pages"]}
        expected_nums = set(expect["pages"].keys())
        assert actual_nums == expected_nums, (
            f"{name}: page numbers {actual_nums} != expected {expected_nums}"
        )

    def test_page_size(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            assert page["page_size"] == expect["pages"][pnum]["page_size"], (
                f"{name} page {pnum}: page_size mismatch"
            )

    def test_header_bbox_present_when_expected(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            should_have = expect["pages"][pnum]["has_header"]
            if should_have:
                assert page["header_bbox"] is not None, (
                    f"{name} page {pnum}: expected header_bbox but got null"
                )
                assert len(page["header_bbox"]) == 4
                x0, y0, x1, y1 = page["header_bbox"]
                assert x1 > x0 and y1 > y0, (
                    f"{name} page {pnum}: header_bbox has zero area"
                )
            else:
                assert page["header_bbox"] is None, (
                    f"{name} page {pnum}: expected no header but got "
                    f"{page['header_bbox']}"
                )

    def test_header_bbox_location(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            if not expect["pages"][pnum]["has_header"]:
                continue
            _assert_bbox_approx(
                page["header_bbox"],
                expect["pages"][pnum]["header_bbox"],
                f"{name} page {pnum} header_bbox",
            )


# ---------------------------------------------------------------------------
# Drill structure
# ---------------------------------------------------------------------------


class TestDrillStructure:
    """Verify per-drill segment fields — the critical regression checks."""

    def test_drill_count_per_page(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            expected_drills = expect["pages"][pnum]["drills"]
            assert len(page["drills"]) == len(expected_drills), (
                f"{name} page {pnum}: expected {len(expected_drills)} drills, "
                f"got {len(page['drills'])}"
            )

    def test_drill_names(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                assert drill["drill_name"] == exp["drill_name"], (
                    f"{name} page {pnum}: drill name "
                    f"'{drill['drill_name']}' != '{exp['drill_name']}'"
                )

    def test_drill_indices(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                assert drill["drill_index"] == exp["drill_index"], (
                    f"{name} page {pnum}: drill_index "
                    f"{drill['drill_index']} != {exp['drill_index']}"
                )

    def test_drill_indices_globally_sequential(self, session_data):
        name, data, _ = session_data
        all_indices = []
        for page in data["pages"]:
            for drill in page["drills"]:
                all_indices.append(drill["drill_index"])
        expected = list(range(len(all_indices)))
        assert all_indices == expected, (
            f"{name}: drill indices {all_indices} != expected {expected}"
        )


# ---------------------------------------------------------------------------
# Bounding box presence
# ---------------------------------------------------------------------------


class TestBboxPresence:
    """Every drill must have all three bbox types with nonzero area."""

    def test_overall_bbox_present(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                bb = drill["overall_bbox"]
                assert bb and len(bb) == 4, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"overall_bbox missing or wrong length"
                )
                x0, y0, x1, y1 = bb
                assert x1 > x0 and y1 > y0, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"overall_bbox has zero area: {bb}"
                )

    def test_text_bbox_present(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                bb = drill["text_bbox"]
                assert bb and len(bb) == 4, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"text_bbox missing or wrong length"
                )
                x0, y0, x1, y1 = bb
                assert x1 > x0 and y1 > y0, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"text_bbox has zero area: {bb}"
                )

    def test_diagram_bbox_present(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                bb = drill["diagram_bbox"]
                assert bb and len(bb) == 4, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"diagram_bbox missing or wrong length"
                )
                x0, y0, x1, y1 = bb
                assert x1 > x0 and y1 > y0, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"diagram_bbox has zero area: {bb}"
                )


# ---------------------------------------------------------------------------
# Bounding box locations
# ---------------------------------------------------------------------------


class TestBboxLocations:
    """Verify bbox coordinates are approximately where expected."""

    def test_overall_bbox_location(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                _assert_bbox_approx(
                    drill["overall_bbox"],
                    exp["overall_bbox"],
                    f"{name} drill '{drill['drill_name']}' overall_bbox",
                )

    def test_text_bbox_location(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                _assert_bbox_approx(
                    drill["text_bbox"],
                    exp["text_bbox"],
                    f"{name} drill '{drill['drill_name']}' text_bbox",
                )

    def test_diagram_bbox_location(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                _assert_bbox_approx(
                    drill["diagram_bbox"],
                    exp["diagram_bbox"],
                    f"{name} drill '{drill['drill_name']}' diagram_bbox",
                )


# ---------------------------------------------------------------------------
# Bounding box containment
# ---------------------------------------------------------------------------


class TestBboxContainment:
    """Verify spatial relationships between bbox regions."""

    _EPS = 1.0

    def test_text_bbox_inside_overall(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                o = drill["overall_bbox"]
                t = drill["text_bbox"]
                assert t[0] >= o[0] - self._EPS and t[1] >= o[1] - self._EPS, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"text_bbox top-left outside overall_bbox"
                )
                assert t[2] <= o[2] + self._EPS and t[3] <= o[3] + self._EPS, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"text_bbox bottom-right outside overall_bbox"
                )

    def test_diagram_bbox_inside_overall(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                o = drill["overall_bbox"]
                d = drill["diagram_bbox"]
                assert d[0] >= o[0] - self._EPS and d[1] >= o[1] - self._EPS, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"diagram_bbox top-left outside overall_bbox"
                )
                assert d[2] <= o[2] + self._EPS and d[3] <= o[3] + self._EPS, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"diagram_bbox bottom-right outside overall_bbox"
                )

    def test_text_lines_inside_text_bbox(self, session_data):
        """Every text_line bbox must be within the drill's text_bbox."""
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                t = drill["text_bbox"]
                for i, line in enumerate(drill["text_lines"]):
                    lb = line["bbox"]
                    assert lb[0] >= t[0] - self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"text_line[{i}] x0={lb[0]:.1f} outside "
                        f"text_bbox x0={t[0]:.1f}"
                    )
                    assert lb[1] >= t[1] - self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"text_line[{i}] y0={lb[1]:.1f} outside "
                        f"text_bbox y0={t[1]:.1f}"
                    )
                    assert lb[2] <= t[2] + self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"text_line[{i}] x1={lb[2]:.1f} outside "
                        f"text_bbox x1={t[2]:.1f}"
                    )
                    assert lb[3] <= t[3] + self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"text_line[{i}] y1={lb[3]:.1f} outside "
                        f"text_bbox y1={t[3]:.1f}"
                    )

    def test_diagram_text_boxes_inside_diagram_bbox(self, session_data):
        """Every diagram_text_box must be within the drill's diagram_bbox."""
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                boxes = drill.get("diagram_text_boxes") or []
                if not boxes:
                    continue
                d = drill["diagram_bbox"]
                for i, box in enumerate(boxes):
                    assert box[0] >= d[0] - self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"diagram_text_box[{i}] x0={box[0]:.1f} outside "
                        f"diagram_bbox x0={d[0]:.1f}"
                    )
                    assert box[1] >= d[1] - self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"diagram_text_box[{i}] y0={box[1]:.1f} outside "
                        f"diagram_bbox y0={d[1]:.1f}"
                    )
                    assert box[2] <= d[2] + self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"diagram_text_box[{i}] x1={box[2]:.1f} outside "
                        f"diagram_bbox x1={d[2]:.1f}"
                    )
                    assert box[3] <= d[3] + self._EPS, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"diagram_text_box[{i}] y1={box[3]:.1f} outside "
                        f"diagram_bbox y1={d[3]:.1f}"
                    )


# ---------------------------------------------------------------------------
# Diagram text boxes
# ---------------------------------------------------------------------------


class TestDiagramTextBoxes:
    """Verify diagram text box detection results."""

    def test_diagram_text_boxes_count(self, session_data):
        """Number of detected text boxes must match expectations."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                expected_count = exp["diagram_text_boxes_count"]
                actual_boxes = drill.get("diagram_text_boxes") or []
                assert len(actual_boxes) == expected_count, (
                    f"{name} drill '{drill['drill_name']}': "
                    f"expected {expected_count} diagram_text_boxes, "
                    f"got {len(actual_boxes)}"
                )

    def test_diagram_text_boxes_location(self, session_data):
        """Text box coordinates must be approximately correct."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                expected_boxes = exp.get("diagram_text_boxes", [])
                actual_boxes = drill.get("diagram_text_boxes") or []
                for i, (actual, expected) in enumerate(
                    zip(actual_boxes, expected_boxes)
                ):
                    _assert_bbox_approx(
                        actual,
                        expected,
                        f"{name} drill '{drill['drill_name']}' "
                        f"diagram_text_box[{i}]",
                    )

    def test_diagram_text_present_when_boxes_detected(self, session_data):
        """Drills with text boxes must have non-empty diagram_text."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                if exp["diagram_text_boxes_count"] > 0:
                    dt = drill.get("diagram_text")
                    assert dt and dt.strip(), (
                        f"{name} drill '{drill['drill_name']}': "
                        f"has {exp['diagram_text_boxes_count']} text boxes "
                        f"but diagram_text is empty"
                    )

    def test_diagram_text_absent_when_no_boxes(self, session_data):
        """Drills without text boxes must have null/empty diagram_text."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                if exp["diagram_text_boxes_count"] == 0:
                    dt = drill.get("diagram_text")
                    assert not dt or not dt.strip(), (
                        f"{name} drill '{drill['drill_name']}': "
                        f"no text boxes expected but diagram_text is present: "
                        f"'{dt[:80]}...'"
                    )


# ---------------------------------------------------------------------------
# Text content
# ---------------------------------------------------------------------------


class TestTextContent:
    """Verify text extraction completeness."""

    def test_merged_text_not_empty(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                assert drill["merged_text"] and drill["merged_text"].strip(), (
                    f"{name} drill '{drill['drill_name']}': merged_text is empty"
                )

    def test_merged_text_contains_drill_name(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                assert drill["drill_name"] in drill["merged_text"], (
                    f"{name} drill '{drill['drill_name']}': "
                    f"drill name not found in merged_text"
                )

    def test_text_lines_not_empty(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                assert len(drill["text_lines"]) > 0, (
                    f"{name} drill '{drill['drill_name']}': text_lines is empty"
                )

    def test_text_lines_count(self, session_data):
        """Number of text_lines must match expectations."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                assert len(drill["text_lines"]) == exp["text_lines_count"], (
                    f"{name} drill '{drill['drill_name']}': "
                    f"expected {exp['text_lines_count']} text_lines, "
                    f"got {len(drill['text_lines'])}"
                )

    def test_text_line_structure(self, session_data):
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                for i, line in enumerate(drill["text_lines"]):
                    assert "text" in line and line["text"].strip(), (
                        f"{name} drill '{drill['drill_name']}' "
                        f"text_line[{i}]: empty text"
                    )
                    assert "bbox" in line and len(line["bbox"]) == 4, (
                        f"{name} drill '{drill['drill_name']}' "
                        f"text_line[{i}]: bbox missing or wrong length"
                    )


# ---------------------------------------------------------------------------
# Header text
# ---------------------------------------------------------------------------


class TestHeaderText:
    """Verify header_text field is present and correct."""

    def test_header_text_present_when_expected(self, session_data):
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            if expect["pages"][pnum]["has_header"]:
                assert page.get("header_text") and page["header_text"].strip(), (
                    f"{name} page {pnum}: has_header=True but header_text is empty"
                )
            else:
                header = page.get("header_text")
                assert not header or not header.strip(), (
                    f"{name} page {pnum}: has_header=False but header_text present"
                )


# ---------------------------------------------------------------------------
# Text snapshot tests — detect any change in extracted text content
# ---------------------------------------------------------------------------


class TestTextSnapshots:
    """Exact text snapshot comparison — detects any drift in text content."""

    def test_merged_text_matches_snapshot(self, session_data):
        """Each drill's merged_text must match its snapshot file exactly."""
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                idx = drill["drill_index"]
                filename = f"{name}_drill{idx:02d}_merged.txt"
                snapshot = _load_snapshot(filename)
                if snapshot is None:
                    pytest.fail(f"Missing snapshot: {filename}")
                assert drill["merged_text"] == snapshot, (
                    f"{name} drill {idx} '{drill['drill_name']}': "
                    f"merged_text differs from snapshot {filename}"
                )

    def test_header_text_matches_snapshot(self, session_data):
        """Each page's header_text must match its snapshot file exactly."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            if not expect["pages"][pnum]["has_header"]:
                continue
            filename = f"{name}_page{pnum}_header.txt"
            snapshot = _load_snapshot(filename)
            actual = page.get("header_text")
            if snapshot is None:
                pytest.fail(f"Missing snapshot: {filename}")
            assert actual == snapshot, (
                f"{name} page {pnum}: header_text differs from snapshot {filename}"
            )

    def test_diagram_text_matches_snapshot(self, session_data):
        """Each drill's diagram_text must match its snapshot file exactly."""
        name, data, expect = session_data
        for page in data["pages"]:
            pnum = page["page_num"]
            for drill, exp in zip(page["drills"], expect["pages"][pnum]["drills"]):
                if exp["diagram_text_boxes_count"] == 0:
                    continue
                idx = drill["drill_index"]
                filename = f"{name}_drill{idx:02d}_diagram_text.txt"
                snapshot = _load_snapshot(filename)
                actual = drill.get("diagram_text")
                if snapshot is None:
                    pytest.fail(f"Missing snapshot: {filename}")
                assert actual == snapshot, (
                    f"{name} drill {idx} '{drill['drill_name']}': "
                    f"diagram_text differs from snapshot {filename}"
                )

    def test_text_lines_match_snapshot(self, session_data):
        """Each drill's text_lines must match snapshot (per-line text + bbox)."""
        name, data, _ = session_data
        for page in data["pages"]:
            for drill in page["drills"]:
                idx = drill["drill_index"]
                filename = f"{name}_drill{idx:02d}_text_lines.json"
                snapshot = _load_snapshot(filename)
                if snapshot is None:
                    pytest.fail(f"Missing snapshot: {filename}")
                expected_lines = json.loads(snapshot)
                actual_lines = drill["text_lines"]
                assert len(actual_lines) == len(expected_lines), (
                    f"{name} drill {idx} '{drill['drill_name']}': "
                    f"text_lines count {len(actual_lines)} != "
                    f"snapshot {len(expected_lines)}"
                )
                for i, (actual, expected) in enumerate(
                    zip(actual_lines, expected_lines)
                ):
                    assert actual["text"] == expected["text"], (
                        f"{name} drill {idx} line[{i}]: "
                        f"text '{actual['text']}' != '{expected['text']}'"
                    )
                    _assert_bbox_approx(
                        actual["bbox"],
                        expected["bbox"],
                        f"{name} drill {idx} line[{i}] bbox",
                    )
