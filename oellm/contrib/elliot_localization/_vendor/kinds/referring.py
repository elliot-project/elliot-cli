"""Referring: find the region a description refers to (RefCOCO, RefCOCOg, HumanRef).

Asked:   the family's referring wording, with the row's expression.
Answer:  the first box only, since one region is asked for. Descriptions that
         can match several people are their own kind (kinds/referring_people.py).
Scored:  Rex-Omni F1 over IoU 0.50:0.95 (evaluator/score.py); benchmarks with
         one target per question also report accuracy() below (Acc@IoU0.5).
"""
from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.REFERRING,)


def question(entry, family, categories, task):
    return prompts.fill(task, family, expression=categories[0], eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    return P.first_box(raw, label, scale, w, h)


def accuracy(rows):
    """First predicted box accuracy at IoU >= 0.5 for single-target referring."""
    correct = 0
    for row in rows:
        targets = [box for boxes in row['gt'].values() for box in boxes]
        if len(targets) != 1:
            raise ValueError('Referring accuracy requires exactly one ground-truth box')
        predictions = [box for boxes in row['predictions'].values() for box in boxes]
        if not predictions or row['status'] == 'error':
            continue
        a, b = predictions[0], targets[0]
        # A point is not a box: keep this query in the denominator as a miss.
        # Do not skip to a later prediction, since this metric uses the first.
        if len(a) != 4:
            continue
        intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
        union = max(0, a[2]-a[0])*max(0, a[3]-a[1]) + max(0, b[2]-b[0])*max(0, b[3]-b[1]) - intersection
        correct += union > 0 and intersection / union >= 0.5
    return correct / len(rows)
