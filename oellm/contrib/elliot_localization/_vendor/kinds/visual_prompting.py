"""Visual prompting: find objects like the given reference boxes (FSCD). Not in
the fixed suite.

Asked:   the family's visual-prompting wording, with the reference boxes.
Answer:  every box the model lists, with its label.
Scored:  Rex-Omni F1 (evaluator/score.py).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.VISUAL_PROMPTING,)


def question(entry, family, categories, task):
    return prompts.fill(task, family, categories=categories,
                        visual_prompt=entry.get("visual_prompt"), eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_boxes(raw, label, scale, w, h)
