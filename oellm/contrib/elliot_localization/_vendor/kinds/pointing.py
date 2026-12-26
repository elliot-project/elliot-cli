"""Pointing: one point per instance of a category (Rex-Omni point_eval).

Asked:   the family's pointing wording, one category per question; a row with
         several mask categories becomes one question per category.
Answer:  every [x, y] point in the answer, all under the question's category.
Scored:  Rex-Omni pointing F1: each instance mask is matched by at most one
         point that lands inside it (evaluator/score.py).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.POINTING,)


def question(entry, family, categories, task):
    return prompts.fill(task, family, categories=categories, eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_points(raw, label, scale, w, h)
