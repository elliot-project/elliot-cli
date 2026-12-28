"""GUI grounding: click the described screen element (ScreenSpot-v2, ScreenSpot-Pro).

Asked:   Rex-Omni was trained to point at GUI elements and is asked for a point
         (gui_pointing); the other families are asked for the element's box
         (gui_grounding), whose centre is the click.
Answer:  points, or the first box.
Scored:  accuracy() below: a hit when a click lands inside the element's box.
"""
from collections import defaultdict

from .. import localization_parsing as P
from .. import prompts
from ..task_types import TaskType

TASKS = (TaskType.GUI_POINTING, TaskType.GUI_DETECTION)


def question(entry, family, categories, task):
    return prompts.fill(task, family, expression=categories[0], eval_protocol=True)


def parse(raw, entry, task, label, scale, w, h):
    if task is TaskType.GUI_POINTING:
        return P.labeled_points(raw, label, scale, w, h)
    return P.first_box(raw, label, scale, w, h)


def click(target):
    """Convert a predicted point or box to one click point."""
    if len(target) == 2:
        return target
    if len(target) == 4:
        return [(target[0] + target[2]) / 2, (target[1] + target[3]) / 2]
    raise ValueError(f"Unsupported GUI target with {len(target)} coordinates")


def accuracy(rows):
    """Measure whether any predicted center falls inside the target UI box."""
    correct = 0
    by_type = defaultdict(lambda: [0, 0])
    by_source = defaultdict(lambda: [0, 0])
    for row in rows:
        gt_box = next(iter(row["gt"].values()))[0]
        x1, y1, x2, y2 = gt_box
        targets = [target for values in row["predictions"].values() for target in values]
        hit = any(x1 <= click(target)[0] <= x2 and y1 <= click(target)[1] <= y2
                  for target in targets)
        correct += hit
        data_type = row.get("data_type", "unknown") or "unknown"
        data_source = row.get("data_source", "unknown") or "unknown"
        by_type[data_type][0] += hit
        by_type[data_type][1] += 1
        by_source[data_source][0] += hit
        by_source[data_source][1] += 1
    return {
        "accuracy": correct / len(rows),
        "n": len(rows),
        "by_type": {key: value[0] / value[1] for key, value in sorted(by_type.items())},
        "by_source": {key: value[0] / value[1] for key, value in sorted(by_source.items())},
    }
