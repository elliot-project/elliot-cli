"""Keypoints: a box per instance plus named keypoints (AP-10K). Not in the fixed suite.

Asked:   the family's keypoint wording, with the categories and keypoint names.
Answer:  every box the model lists, with its label.
Scored:  Rex-Omni keypoint metrics (evaluator/score.py).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.KEYPOINT,)


def question(entry, family, categories, task):
    return prompts.fill(task, family, categories=categories,
                        keypoints=entry.get("keypoint_names"), eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.labeled_boxes(raw, label, scale, w, h)
