"""The task types a localization question can have.

Every prompt family (prompts/) words each task type its own way, each kind of
question (kinds/) covers one or more task types, and every benchmark
(benchmarks/) says which task type its questions are.
"""
from enum import Enum


class TaskType(Enum):
    DETECTION = "detection"
    REFERRING = "referring"
    REFERRING_PEOPLE = "referring_people"   # every matching person (HumanRef)
    POINTING = "pointing"
    VISUAL_PROMPTING = "visual_prompting"
    KEYPOINT = "keypoint"
    OCR_BOX = "ocr_box"
    OCR_POLYGON = "ocr_polygon"
    GUI_DETECTION = "gui_grounding"
    GUI_POINTING = "gui_pointing"

