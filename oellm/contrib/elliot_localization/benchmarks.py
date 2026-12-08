"""The benchmarks this suite runs: one table entry per elliot-cli task.

Adding a benchmark that uses an existing protocol is one more entry here. The
prompt is chosen by the vendored ``tasks.py`` from ``dataset`` and the model's
prompt family, and the scorer by ``protocol`` in ``metrics.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

# All annotations and images come from the Rex-Omni evaluation data, pinned to
# one revision so every cluster scores the same samples.
EVALDATA_REPO = "Mountchicken/Rex-Omni-EvalData"
EVALDATA_REVISION = "daff862ba483f56ccaba9af5a12e118a9372ede8"


@dataclass(frozen=True)
class Benchmark:
    task: str  # elliot-cli task name
    dataset: str  # dataset_name inside the annotation file
    annotations: str  # annotation JSONL, path inside EVALDATA_REPO
    images: str  # image tarball, path inside EVALDATA_REPO
    protocol: str  # benchmark_protocol: selects the scorer
    family: str  # benchmark_family, as recorded in the original manifests
    metric: str  # headline metric reported to elliot-cli
    description: str


def _box(task, dataset, images, family, metric, description) -> Benchmark:
    """A box-protocol benchmark whose queries are the rows of its annotation file."""
    return Benchmark(
        task=task,
        dataset=dataset,
        annotations=f"_annotations/box_eval/{dataset}.jsonl",
        images=images,
        protocol="box",
        family=family,
        metric=metric,
        description=description,
    )


_F1 = "F1@mean"  # mean F1 over IoU 0.5:0.95, Rex-Omni's box metric

BENCHMARKS: dict[str, Benchmark] = {
    b.task: b
    for b in (
        _box(
            "loc_box_refcocog_val",
            "RefCOCOg_val",
            "coco.tar.gz",
            "referring",
            "Acc@IoU0.5",
            "RefCOCOg val, referring expression -> one box "
            "(Rex-Omni protocol, Acc@IoU0.5 on the first predicted box).",
        ),
        _box(
            "loc_box_refcocog_test",
            "RefCOCOg_test",
            "coco.tar.gz",
            "referring",
            "Acc@IoU0.5",
            "RefCOCOg test, referring expression -> one box "
            "(Rex-Omni protocol, Acc@IoU0.5 on the first predicted box).",
        ),
        _box(
            "loc_box_humanref",
            "HumanRef",
            "humanref.tar.gz",
            "referring",
            _F1,
            "HumanRef, referring expression -> every matching person "
            "(Rex-Omni protocol, F1@mean).",
        ),
        _box(
            "loc_box_visdrone",
            "VisDrone",
            "visdrone.tar.gz",
            "dense_detection",
            _F1,
            "VisDrone, dense small-object detection in drone images "
            "(Rex-Omni protocol, F1@mean).",
        ),
        _box(
            "loc_box_dense200",
            "Dense200",
            "dense200.tar.gz",
            "dense_detection",
            _F1,
            "Dense200, detection in densely packed scenes (Rex-Omni protocol, F1@mean).",
        ),
        _box(
            "loc_box_doclaynet",
            "DocLayNet",
            "doclaynet.tar.gz",
            "document_layout",
            _F1,
            "DocLayNet, document layout element detection (Rex-Omni protocol, F1@mean).",
        ),
        _box(
            "loc_box_m6doc",
            "M6Doc",
            "m6doc.tar.gz",
            "document_layout",
            _F1,
            "M6Doc, document layout element detection (Rex-Omni protocol, F1@mean).",
        ),
    )
}


def get_benchmark(task: str) -> Benchmark:
    if task not in BENCHMARKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of: {sorted(BENCHMARKS)}")
    return BENCHMARKS[task]
