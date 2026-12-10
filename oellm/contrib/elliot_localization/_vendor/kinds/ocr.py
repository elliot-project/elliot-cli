"""OCR: boxes for text (TotalText, SROIE, IC15, HierText).

Asked:   the suite's OCR benchmarks supply the transcriptions, at most ten per
         question, and ask where each is (text_items_question, in the family's
         ocr_items wording). Rows without supplied text use the family's OCR
         spotting wording.
Answer:  every box the model lists, labelled by its text.
Scored:  Rex-Omni F1 over IoU 0.50:0.95, matching boxes by their text
         (evaluator/score.py).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.OCR_BOX, TaskType.OCR_POLYGON)


def text_items_question(family, texts):
    return prompts.FAMILIES[family].ocr_items(texts)


def question(entry, family, categories, task):
    return prompts.fill(task, family, categories=categories, eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_boxes(raw, label, scale, w, h)
