"""TerraScope-Bench answer-accuracy metrics.

The per-question verdict is TerraScope's own scorer: ``norm_ans`` and
``maybe_parse_from_response`` below are copied from
``TerraScope/projects/terrascope/evaluation/eval_terrascope_bench.py`` of
https://github.com/shuyansy/Earth-Observation-VLMs (file last changed in
commit 693d5b0) with their logic unchanged — only the docstrings differ, and
ruff wraps one long line — and :func:`is_correct` is the comparison in that
script's ``main()``. Platform scores therefore equal the script's numbers.

Input format (BaseMetric API v2)
--------------------------------
One record per question, as written by ``infer_terrascope_bench.py``::

    {
      "image": "3733_3753_patch10.png",
      "question": "...",
      "predicted_answer": "C",       # extract_answer(response); may be None
      "gt_answer": "C",
      "response": "<think>...</think><answer>C</answer>",
      "task_type": "absolute_area",
    }

Invalid outputs score as wrong: an empty or unparsable response, a record
without a ground truth, and an entry that is not a dict (``None``) all count
in the denominator as an incorrect answer, exactly as the original script
counts every record it is given.

Metrics
-------
- **avg_accuracy** (primary): mean of the per-task accuracies — the paper's
  "Avg." column (macro average over task types; appendix F.2).
- **accuracy**: correct / all questions — the script's ``OVERALL`` line.
- **acc_<TASK>**: accuracy on one task type, named with the paper's
  abbreviations (CA, AQ, CR, BRD, DM).

All values are fractions in [0, 1]; the paper and the script print percent.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from elliot_eval.core.base_metric import BaseMetric

# task_type value in the released data -> column name in the paper's Table 1.
# Building Change Estimation (BCE) is not part of the released data.
TASK_ABBREVIATIONS: dict[str, str] = {
    "coverage_percentage": "CA",  # Coverage Percentage Analysis
    "absolute_area": "AQ",  # Absolute Area Quantification
    "comparative_ranking": "CR",  # Comparative Area Ranking
    "boundary_detection": "BRD",  # Boundary Relationship Detection
    "distance_measurement": "DM",  # Distance Measurement
}

# Task type of a record without one, as in the original script.
UNKNOWN_TASK = "UNKNOWN"


# ---------------------------------------------------------------------------
# From eval_terrascope_bench.py: logic unchanged, do not edit (scores would move)
# ---------------------------------------------------------------------------


def norm_ans(x):
    """Normalise an answer to an option letter A-D, or to upper-cased text."""
    if isinstance(x, dict):
        if (
            "option_id" in x
            and isinstance(x["option_id"], str)
            and x["option_id"].strip()
        ):
            return x["option_id"].strip().upper()
        if "text" in x and isinstance(x["text"], str):
            m = re.match(r"\s*([A-D])\b", x["text"].strip(), flags=re.IGNORECASE)
            return m.group(1).upper() if m else x["text"].strip()
        return ""
    if isinstance(x, str):
        s = x.strip()
        m = re.match(r"\s*([A-D])\b", s, flags=re.IGNORECASE)
        return m.group(1).upper() if m else s.upper()
    return str(x).strip().upper()


def maybe_parse_from_response(sample):
    """Option letter inside ``<answer>...</answer>`` of the raw response, or None."""
    resp = sample.get("response", "")
    if not isinstance(resp, str):
        return None
    m = re.search(r"<answer>(.*?)</answer>", resp, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    inner = m.group(1)
    m2 = re.search(r"\b([A-D])\b", inner, flags=re.IGNORECASE)
    return m2.group(1).upper() if m2 else None


# ---------------------------------------------------------------------------


def is_correct(sample: Any) -> bool:
    """Verdict of ``eval_terrascope_bench.py`` for one record; non-dicts are wrong."""
    if not isinstance(sample, dict):
        return False
    gt = norm_ans(sample.get("gt_answer", ""))
    pred = sample.get("predicted_answer", None)
    if pred is None:
        parsed = maybe_parse_from_response(sample)
        pred = parsed if parsed is not None else ""
    pred = norm_ans(pred)
    return (pred == gt) and (gt != "")


def task_type_of(sample: Any) -> str:
    """Task type of a record (``UNKNOWN`` when missing, as in the original script)."""
    if not isinstance(sample, dict):
        return UNKNOWN_TASK
    return str(sample.get("task_type", UNKNOWN_TASK))


def task_label(task_type: str) -> str:
    """Paper abbreviation of *task_type*; other task types keep their own name."""
    return TASK_ABBREVIATIONS.get(task_type, task_type)


def _group_by_task(samples: Sequence[Any]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for s in samples:
        groups[task_type_of(s)].append(s)
    return dict(groups)


def _ordered_task_types(task_types) -> list[str]:
    """Paper column order first (CA, AQ, CR, BRD, DM), then any others sorted."""
    known = [t for t in TASK_ABBREVIATIONS if t in task_types]
    return known + sorted(t for t in task_types if t not in TASK_ABBREVIATIONS)


class Accuracy(BaseMetric):
    """Share of questions answered correctly (the script's ``OVERALL``).

    Formula: ``sum(is_correct(s)) / len(samples)``; invalid records count as
    wrong answers.
    """

    @property
    def name(self) -> str:
        return "accuracy"

    def compute(self, samples: Sequence[Any]) -> float:
        if not samples:
            return 0.0
        return sum(is_correct(s) for s in samples) / len(samples)


class TaskAccuracy(BaseMetric):
    """Accuracy over the records of one task type (one column of Table 1).

    Records of other task types are ignored; an empty selection scores 0.
    """

    def __init__(self, task_type: str) -> None:
        self._task_type = task_type

    @property
    def name(self) -> str:
        return f"acc_{task_label(self._task_type)}"

    def compute(self, samples: Sequence[Any]) -> float:
        selected = [s for s in samples if task_type_of(s) == self._task_type]
        return Accuracy().compute(selected)


class AvgAccuracy(BaseMetric):
    """Macro average: the mean of the per-task accuracies (the paper's "Avg.").

    Averages over the task types present in *samples*, so a ``--limit`` run
    that reaches only some task types averages over those only.
    """

    @property
    def name(self) -> str:
        return "avg_accuracy"

    def compute(self, samples: Sequence[Any]) -> float:
        groups = _group_by_task(samples)
        if not groups:
            return 0.0
        accuracy = Accuracy()
        return sum(accuracy.compute(g) for g in groups.values()) / len(groups)


def is_empty_response(sample: Any) -> bool:
    """The model returned nothing (the original script stores "" on an exception)."""
    if not isinstance(sample, dict):
        return True
    response = sample.get("response")
    return not (isinstance(response, str) and response.strip())


def aggregate(samples: Sequence[Any]) -> dict[str, float | int]:
    """All reported metrics for one run, primary metric first."""
    groups = _group_by_task(samples)
    task_types = _ordered_task_types(groups)

    metrics: dict[str, float | int] = {
        AvgAccuracy().name: AvgAccuracy().compute(samples),
        Accuracy().name: Accuracy().compute(samples),
    }
    for task_type in task_types:
        metric = TaskAccuracy(task_type)
        metrics[metric.name] = metric.compute(groups[task_type])
    metrics["n_samples"] = len(samples)
    metrics["n_correct"] = sum(is_correct(s) for s in samples)
    metrics["n_task_types"] = len(groups)
    metrics["n_empty_response"] = sum(is_empty_response(s) for s in samples)
    for task_type in task_types:
        metrics[f"n_samples_{task_label(task_type)}"] = len(groups[task_type])
    return metrics
