"""How each model is asked, and how it answers: one file per prompt family.

A prompt family is a way of asking, not a model: every Qwen size uses `qwen`,
and Elliot checkpoints can be asked as `elliot` or `elliot-loc`. Configs name it
`prompt_family`. Each file gives:

    NAME            the family's name, as configs and recipes give it
    COORD           its coordinate convention (style, scale, wording of the range)
    TEMPLATES       its wording for each task type it supports (task_types.py);
                    {categories}, {expression}, {range_text}, {keypoints} and
                    {visual_prompt} are filled in from the question
    EVAL_TEMPLATES  wording that replaces TEMPLATES where the family's own
                    published evaluation used different text
    ocr_items()     wording for "locate these supplied text items" (OCR benchmarks)
    refspatial()    the RefSpatial benchmark question, with any answer instruction
    FORMAT_NEUTRAL  True when the wording says nothing about the answer's format,
                    so an output format (output_formats.py) can be appended
    parse_answer    None when answers are parsed by the kind of question
                    (kinds/); a function when the family answers in its own
                    notation whatever the question

Benchmarks do not carry wording; one that needs its own says so in its file
(benchmarks/humanref.py). A new model needs one new file here, listed below.
"""
from . import elliot, elliot_loc, qwen, rex_omni

FAMILIES = {family.NAME: family for family in (rex_omni, qwen, elliot, elliot_loc)}


def fill(task, model, categories=None, expression=None, keypoints=None,
         visual_prompt=None, eval_protocol=False):
    """A family's wording for one task type, filled in."""
    family = FAMILIES[model]
    if task not in family.TEMPLATES:
        raise KeyError(model)
    template = family.TEMPLATES[task]
    if eval_protocol:
        template = family.EVAL_TEMPLATES.get(task, template)
    cats = ", ".join(categories) if isinstance(categories, (list, tuple)) else categories
    values = {
        "categories": cats,
        "expression": expression if expression is not None else cats,
        "range_text": family.COORD["range_text"],
        "keypoints": ", ".join(keypoints) if keypoints else None,
        "visual_prompt": visual_prompt,
    }
    needed = {k: v for k, v in values.items() if "{" + k + "}" in template}
    missing = [k for k, v in needed.items() if v is None]
    if missing:
        raise ValueError(f"{task.value}/{model}: missing template values {missing}")
    return template.format(**needed)
