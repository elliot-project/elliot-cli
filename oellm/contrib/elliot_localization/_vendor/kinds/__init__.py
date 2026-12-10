"""Kinds of question, one file each: how a question of that kind is asked, how its
answer is read, and how it is scored.

Each file gives:

    TASKS       the task types (task_types.py) it covers
    question()  the prompt for one row, in the family's wording (prompts/)
    parse()     the model's answer as {label: [box or point, ...]} in pixels

and, where the kind has a scorer of its own, that scorer (referring.accuracy,
gui.accuracy). Box and point answers are otherwise scored by the vendored
Rex-Omni scorer (evaluator/score.py).

A new kind of question is a new file here, listed below.
"""
from . import (detection, gui, keypoint, ocr, pointing, referring, referring_people,
               visual_prompting)

KINDS = {task: kind
         for kind in (detection, referring, referring_people, pointing, ocr, gui, keypoint,
                      visual_prompting)
         for task in kind.TASKS}


def kind_for(task):
    """The kind of question a task type belongs to."""
    return KINDS[task]
