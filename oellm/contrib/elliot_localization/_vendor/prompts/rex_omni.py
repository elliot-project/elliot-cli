# The Rex-Omni prompt templates in this file come from
# https://github.com/IDEA-Research/Rex-Omni.
# Rex-Omni is licensed under the IDEA License 1.0, Copyright (c) IDEA. All Rights Reserved.
# Non-commercial research use only; see LICENSE-Rex-Omni in the _vendor directory.

"""Rex-Omni (IDEA Research). Templates are verbatim from Rex-Omni's tasks.py,
typos included; coordinates are its 0-999 special tokens."""
import json

from ..task_types import TaskType

NAME = "rex-omni"
COORD = {"style": "special_tokens_0_999", "scale": None, "range_text": None}
FORMAT_NEUTRAL = False

TEMPLATES = {
    TaskType.DETECTION: "Detect {categories}. Output the bounding box coordinates in [x0, y0, x1, y1] format.",
    # Rex referring = its detection template with the expression as category
    TaskType.REFERRING: "Detect {expression}. Output the bounding box coordinates in [x0, y0, x1, y1] format.",
    # HumanRef: the wording of the completed baseline evaluations
    TaskType.REFERRING_PEOPLE: ('Detect all people matching "{expression}". Output a separate '
                             'bounding box in [x0, y0, x1, y1] format for each person.'),
    TaskType.POINTING: "Point to {categories}.",
    TaskType.VISUAL_PROMPTING: (
        "Given reference boxes {visual_prompt} indicating one or more objects, "
        "find all similar objects in the image and output their bounding boxes."),
    TaskType.KEYPOINT: (
        "Can you detect each {categories} in the image using a [x0, y0, x1, y1] box format, "
        "and then provide the coordinates of its {keypoints} as [x0, y0]? "
        "Output the answer in JSON format."),
    TaskType.OCR_BOX: "Detect all {categories} and recognize them.",
    TaskType.OCR_POLYGON: (
        "Can you detect all {categories} in this image in polygon format like "
        "[x0, y0, x1, y1, x2, y2 ...] and then recognize them?"),
    TaskType.GUI_DETECTION: 'Detect element "{expression}"" in the image.',   # doubled quote = THEIR typo
    TaskType.GUI_POINTING: 'Point to element "{expression}".',   # published sspro anchor: Avg 36.8
}

# Rex's tasks.py differs from its eval script; the eval wording made the published numbers.
EVAL_TEMPLATES = {
    TaskType.OCR_BOX: ("Can you detect all the {categories} in this image in box format "
                       "like [x0, y0, x1, y1] and then recognize them?"),
}


def ocr_items(texts):
    items = json.dumps(texts, ensure_ascii=False)
    return (f"Detect these text items: {items}. "
            "Output the bounding box coordinates in [x0, y0, x1, y1] format.")


def refspatial(question):
    return question


# Answers are parsed by the kind of question (kinds/).
parse_answer = None
