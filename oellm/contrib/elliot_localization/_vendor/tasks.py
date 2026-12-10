"""Builds the prompt for one question.

Three things decide it, each in its own place:

    kinds/          how each kind of question (detection, referring, pointing,
                    OCR, GUI, ...) is asked, parsed and scored: one file each
    prompts/        how each model is asked: one file per prompt family, with its
                    wording for every task type and its coordinate convention
    benchmarks/     what each benchmark is: one file each, with its task type,
                    scoring, and anything it does differently

This module only puts them together and appends the output format.
"""
from . import benchmarks
from . import kinds
from . import output_formats
from . import prompts
from .prompts import FAMILIES
from .prompts.elliot_loc import MIXED_SPECIAL_XYXY_GROUPED, NATIVE_XYXY_GROUPED
from .task_types import TaskType

COORD = {name: family.COORD for name, family in FAMILIES.items()}
MODEL_FAMILIES = tuple(FAMILIES)
# Families whose wording says nothing about the answer's format, so a spec
# output format (output_formats.py) can be appended without contradicting it.
FORMAT_NEUTRAL_FAMILIES = tuple(name for name, family in FAMILIES.items()
                                if family.FORMAT_NEUTRAL)
LOCALIZATION_PROTOCOL_ID = "localization-v5-cardinality-neutral-trained-contract"


def _dataset_task(dataset):
    """The task type a benchmark gives rows that do not say theirs (benchmarks/);
    unknown names raise, no silent detection fallback."""
    benchmark = benchmarks.BENCHMARKS.get(dataset)
    if benchmark is None or benchmark.task is None:
        raise KeyError(dataset)
    return benchmark.task


def task_for_entry(entry):
    if entry.get('task_name') == 'referring':
        return TaskType.REFERRING
    if entry.get('task_name') == 'detection':
        return TaskType.DETECTION
    # point/keypoint/visual-prompt jsonls reuse the same dataset names -> sniff the entry
    if entry.get("task_name") in ("pointing", "pointing_referring"):
        return TaskType.POINTING
    if "keypoint_names" in entry:
        return TaskType.KEYPOINT
    if "visual_prompt" in entry:
        return TaskType.VISUAL_PROMPTING
    return _dataset_task(entry["dataset_name"])


def task_for_model_entry(entry, model):
    """Resolve task semantics for one model without consulting annotations."""
    protocol = entry.get("benchmark_protocol")
    task = (TaskType.POINTING if protocol == "point" else
            TaskType.GUI_POINTING if protocol == "gui" else task_for_entry(entry))
    # Rex was trained to point at GUI elements. The other reference families use
    # a box, whose centre is legal under the GUI scorer.
    if task is TaskType.GUI_POINTING and model != "rex-omni":
        task = TaskType.GUI_DETECTION
    return task


def build_prompt(task, model, categories=None, expression=None, keypoints=None,
                 visual_prompt=None, eval_protocol=False):
    """A family's wording for one task type, filled in (prompts.fill)."""
    return prompts.fill(task, model, categories=categories, expression=expression,
                        keypoints=keypoints, visual_prompt=visual_prompt,
                        eval_protocol=eval_protocol)


def kind_of(entry, task):
    """The row's kind of question: the one its benchmark names for the row's
    protocol, else the one its task type belongs to (kinds/)."""
    benchmark = benchmarks.benchmark_for(entry.get("dataset_name"))
    declared = benchmark.protocol(entry.get("benchmark_protocol"))
    return declared.kind if declared else kinds.kind_for(task)


def _standard_question(entry, model, categories):
    """The question in the family's wording, built by the row's kind of question."""
    # Supplied-transcription OCR rows are asked as text items (kinds/ocr.py).
    if entry.get("benchmark_family") == "ocr_localization":
        return kinds.ocr.text_items_question(model, categories)
    task = task_for_model_entry(entry, model)
    return kind_of(entry, task).question(entry, model, categories, task)


def _base_prompt_for_entry(entry, model):
    """Build task/model wording from prompt-safe record fields only."""
    spec = entry.get("evaluation") or {}
    categories = entry["categories"]
    categories = [categories] if isinstance(categories, str) else list(categories)

    # RefSpatial supplies the benchmark question itself; the family adds its
    # answer instruction.
    if spec.get("metric") == "refspatial_accuracy":
        return FAMILIES[model].refspatial(spec["question"].strip())

    benchmark = benchmarks.benchmark_for(entry.get("dataset_name"))
    return benchmark.prompt(entry, model, lambda: _standard_question(entry, model, categories))


def build_prompt_for_entry(entry, model, output_format=None):
    """Compile one complete prompt; annotations are intentionally unnecessary."""
    if model not in MODEL_FAMILIES:
        raise ValueError(f"Unknown prompt model family: {model}")
    prompt = _base_prompt_for_entry(entry, model)
    if output_format in (None, "ref_box"):
        return prompt
    if output_format in (MIXED_SPECIAL_XYXY_GROUPED, NATIVE_XYXY_GROUPED):
        if model != "elliot-loc":
            raise ValueError(f"{output_format} is only defined for elliot-loc")
        return FAMILIES[model].with_output_format(entry, prompt, output_format)
    if output_formats.is_spec(output_format):
        if model not in FORMAT_NEUTRAL_FAMILIES:
            raise ValueError(
                f"Spec output formats need a format-neutral prompt family "
                f"{FORMAT_NEUTRAL_FAMILIES}; {model!r} already fixes its answer format")
        fmt = output_formats.parse_format(output_format)
        point = entry.get("benchmark_protocol") == "point"
        return prompt + "\n" + output_formats.instructions(fmt, point)
    raise ValueError(f"Unknown output format: {output_format}")
