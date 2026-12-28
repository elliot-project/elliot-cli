"""elliot-cli tasks and task groups, generated from the benchmark table."""

from __future__ import annotations

from oellm.contrib.elliot_localization.benchmarks import BENCHMARKS, Benchmark
from oellm.core.base_task import BaseTask

SUITE_NAME = "elliot_localization"


class LocalizationTask(BaseTask):
    """One benchmark from ``BENCHMARKS``."""

    def __init__(self, benchmark: Benchmark) -> None:
        self._b = benchmark

    @property
    def name(self) -> str:
        return self._b.task

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def primary_metric(self) -> str:
        return self._b.metric

    @property
    def description(self) -> str:
        return self._b.description

    @property
    def hf_dataset_files(self) -> list[dict]:
        files = [
            {
                "repo_id": self._b.repo,
                "patterns": list(self._b.files),
                "revision": self._b.revision,
            }
        ]
        if self._b.image_source:
            repo, revision, archive = self._b.image_source
            files.append({"repo_id": repo, "patterns": [archive], "revision": revision})
        return files

    def task_entry(self) -> dict:
        return {"task": self.engine_task_name, "hf_dataset_files": self.hf_dataset_files}


TASKS = [LocalizationTask(b) for b in BENCHMARKS.values()]

_group = {"suite": SUITE_NAME, "n_shots": [0]}


def _group_for(tasks: list[LocalizationTask], description: str) -> dict:
    return {
        **_group,
        "description": description,
        "tasks": [t.task_entry() for t in tasks],
    }


TASK_GROUPS: dict = {
    "task_metrics": {t.engine_task_name: t.primary_metric for t in TASKS},
    "task_groups": {
        # One group per benchmark, named after the task (loc-box-refcocog-val).
        **{t.task_group_name: _group_for([t], t.description) for t in TASKS},
        "localization-refcocog": _group_for(
            [t for t in TASKS if t.name.startswith("loc_box_refcocog_")],
            "RefCOCOg val + test, box referring (Rex-Omni protocol, Acc@IoU0.5).",
        ),
        "localization-coco-lvis": _group_for(
            [t for t in TASKS if t.name in ("loc_box_coco", "loc_box_lvis")],
            "COCO + LVIS box detection (Rex-Omni protocol, official AP by FastEvaluate).",
        ),
        "localization-refcoco": _group_for(
            [
                t
                for t in TASKS
                if t.name.startswith(("loc_box_refcoco_", "loc_box_refcocoplus_"))
            ],
            "RefCOCO + RefCOCO+ val/testA/testB, referring expression -> one box "
            "(Acc@IoU0.5).",
        ),
        "localization-odinw13": _group_for(
            [t for t in TASKS if t.name.startswith("loc_box_odinw13_")],
            "ODinW13, the 13 detection datasets (COCO box AP, confidence 1).",
        ),
        "localization-refspatial": _group_for(
            [t for t in TASKS if t.name.startswith("loc_point_refspatial_")],
            "RefSpatialBench Location, Placement and Unseen (point accuracy in the mask).",
        ),
        "localization-ocr": _group_for(
            [t for t in TASKS if t.name.startswith("loc_ocr_")],
            "TotalText, SROIE, IC15 and HierText: a box for each supplied "
            "transcription (Rex-Omni protocol, F1@mean).",
        ),
        "localization-point": _group_for(
            [
                t
                for t in TASKS
                if t.name.startswith("loc_point_")
                and not t.name.startswith("loc_point_refspatial_")
            ],
            "Pointing on COCO, LVIS, Dense200, VisDrone, HumanRef and RefCOCOg "
            "(Rex-Omni protocol, F1@0.5).",
        ),
        "localization-gui": _group_for(
            [t for t in TASKS if t.name.startswith("loc_gui_")],
            "ScreenSpot-v2 + ScreenSpot-Pro GUI grounding (click accuracy).",
        ),
        "localization": _group_for(
            TASKS, "Every Elliot localization benchmark (Rex-Omni protocol)."
        ),
    },
}
