"""Elliot models, asked like a general VLM: decimal coordinates 0-1.

Elliot was never fine-tuned on a grounding format, so its wording states the
format explicitly. See elliot_loc.py for the wording of the localization-trained
Elliot checkpoints."""
from ..task_types import TaskType

from ._shared import plain_ocr_items

NAME = "elliot"
COORD = {"style": "decimal_0_1", "scale": 1.0, "range_text": "decimal values from 0 to 1"}
FORMAT_NEUTRAL = False

_REFER = 'Locate "{expression}". Return only [x1, y1, x2, y2] with coordinates in {range_text}.'

TEMPLATES = {
    TaskType.DETECTION: ("Detect every instance of the following categories: {categories}. Output one line "
                         "per instance in the format label: [x1, y1, x2, y2], with coordinates as {range_text}."),
    TaskType.REFERRING: _REFER,
    TaskType.REFERRING_PEOPLE: _REFER,   # the wording its completed evaluations used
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

ocr_items = plain_ocr_items


def refspatial(question):
    return question


# Answers are parsed by the kind of question (kinds/).
parse_answer = None
