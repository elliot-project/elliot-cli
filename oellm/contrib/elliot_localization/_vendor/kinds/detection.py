"""Detection: find every instance of the listed categories.

Asked:   the family's detection wording, with the row's categories.
Answer:  every box the model lists, with its label; a box without a label takes
         the row's first category.
Scored:  Rex-Omni F1 over IoU 0.50:0.95 (evaluator/score.py). COCO and LVIS
         boxes use the official AP instead (benchmarks/coco.py, lvis.py).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.DETECTION,)


def question(entry, family, categories, task):
    return prompts.fill(task, family, categories=categories, eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_boxes(raw, label, scale, w, h)
