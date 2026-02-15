"""VLM prompt templates for page segmentation and diagram text extraction."""

# ---------------------------------------------------------------------------
# Page Segmentation Prompts
# ---------------------------------------------------------------------------

SEGMENTATION_SYSTEM_PROMPT = (
    "You are a soccer coaching PDF page analyzer. You MUST respond with a "
    "single valid JSON object and nothing else. No markdown, no explanation, "
    "no text before or after the JSON. Do NOT use <think> tags."
)

SEGMENTATION_PROMPT_TEMPLATE = """Analyze this soccer coaching PDF page image ({width}x{height} pixels).

Identify each distinct drill/exercise section on this page. Each drill typically has:
1. A title/header
2. Text content (setup, sequence, coaching points, etc.)
3. A tactical diagram (pitch with player markers, arrows, etc.)

For each drill found, provide bounding boxes in PIXEL coordinates:
- overall_bbox: the entire drill region (text + diagram combined)
- text_bbox: just the text portion
- diagram_bbox: just the diagram/image portion

If there is a title/metadata section at the top of the page (session title, author, category)
that is NOT a drill, include it with drill_name "METADATA".

Return JSON:
{{
  "drills": [
    {{
      "drill_name": "Name of the drill",
      "overall_bbox": {{"x0": 0, "y0": 0, "x1": 800, "y1": 600}},
      "text_bbox": {{"x0": 0, "y0": 0, "x1": 400, "y1": 600}},
      "diagram_bbox": {{"x0": 400, "y0": 0, "x1": 800, "y1": 600}}
    }}
  ]
}}

Rules:
- Coordinates are pixels from top-left (0,0)
- x increases left to right, y increases top to bottom
- Page dimensions: {width} x {height} pixels
- If a drill has no diagram, set diagram_bbox same as text_bbox
- If only one drill covers the full page, still return it
- Return empty drills array only if the page has no drill content at all"""


# ---------------------------------------------------------------------------
# Text Box OCR Prompts (for pre-cropped text box images)
# ---------------------------------------------------------------------------

TEXTBOX_OCR_SYSTEM_PROMPT = (
    "You are a text extraction specialist. "
    "You MUST respond with a single valid JSON object and nothing else. "
    "No markdown, no explanation. Do NOT use <think> tags."
)

TEXTBOX_OCR_PROMPT = """Extract ALL text visible in this image.

Return JSON:
{
  "extracted_text": "All text content, lines separated by newlines"
}

If no text is found, return:
{"extracted_text": ""}"""
