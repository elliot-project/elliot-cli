"""Referring to people: find every person a description matches; there can be
several (HumanRef).

Asked:   the family's referring-people wording, with the row's expression.
Answer:  every box the model lists.
Scored:  Rex-Omni F1 over IoU 0.50:0.95 (scorers.rex_f1).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.REFERRING_PEOPLE,)


def question(entry, family, categories, task):
    return prompts.fill(TaskType.REFERRING_PEOPLE, family, expression=categories[0],
                        eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_boxes(raw, label, scale, w, h)
