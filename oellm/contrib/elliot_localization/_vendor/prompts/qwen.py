"""Qwen (Qwen3.5-VL): integer coordinates 0-1000, its trained JSON grounding format."""
import json

from ..task_types import TaskType

NAME = "qwen"
COORD = {"style": "int_0_1000", "scale": 1000.0, "range_text": "integers from 0 to 1000"}
FORMAT_NEUTRAL = False

# validated referring recipe: grounding-comparison "short" (100% parse; used in full runs)
_REFER = 'Locate "{expression}". Return only [x1, y1, x2, y2] with coordinates in {range_text}.'

TEMPLATES = {
    # Qwen's TRAINED grounding format. Measured on 25 COCO samples (2026-07-31): 164/165
    # boxes carry a label vs 0/160 with the line format, same box count and same
    # localization quality (mean best-IoU 0.632 vs 0.644); coords stay 0-1000
    # (IoU 0.63 vs 0.03 for resized-pixel).
    TaskType.DETECTION: ('Locate every instance of the following categories: {categories}. Output the '
                         'coordinates in JSON format, with "bbox_2d" and "label" for each instance.'),
    TaskType.REFERRING: _REFER,
    # HumanRef: the wording of the completed baseline evaluations
    TaskType.REFERRING_PEOPLE: ('Locate all people matching "{expression}". Return a JSON list '
                             'with bbox_2d and label for every matching person. Use coordinates '
                             'from 0 to 1000 and the description as label.'),
    TaskType.POINTING: ("Point to each {categories}. Output one [x, y] point per instance, "
                        "with coordinates as {range_text}."),
    TaskType.VISUAL_PROMPTING: (
        "Reference boxes {visual_prompt} mark example objects. Find all similar objects, "
        "one [x1, y1, x2, y2] box per instance, coordinates as {range_text}."),
    TaskType.KEYPOINT: (
        "Detect each {categories} with a [x0, y0, x1, y1] box and the coordinates of its "
        "{keypoints} as [x0, y0], all as {range_text}. Output JSON."),
    TaskType.OCR_BOX: (
        "Detect all {categories}. Output one line per instance as text: [x1, y1, x2, y2], "
        "text = transcription, coordinates as {range_text}."),
    TaskType.OCR_POLYGON: (
        "Detect all {categories} in polygon format [x0, y0, x1, y1, x2, y2, ...] and "
        "recognize them. Coordinates as {range_text}."),
    TaskType.GUI_DETECTION: _REFER,   # a box is legal for the sspro metric (center-in-GT-box)
    TaskType.GUI_POINTING: ('Point to the element described by: "{expression}". '
                            'Output one [x, y] point as {range_text}.'),
}
EVAL_TEMPLATES = {}


def ocr_items(texts):
    items = json.dumps(texts, ensure_ascii=False)
    return (f"Locate every instance of these text items: {items}. "
            'Return a JSON list with bbox_2d and label for each box. '
            'Use coordinates from 0 to 1000 and the exact text as label.')


def refspatial(question):
    return (question + '\nOutput the point coordinates in JSON format, with '
            '"point_2d" and "label". Use integers from 0 to 1000.')


# Answers are parsed by the kind of question (kinds/).
parse_answer = None
