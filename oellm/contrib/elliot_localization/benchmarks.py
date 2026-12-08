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


BENCHMARKS: dict[str, Benchmark] = {
    b.task: b
    for b in (
        Benchmark(
            task="loc_box_refcocog_val",
            dataset="RefCOCOg_val",
            annotations="_annotations/box_eval/RefCOCOg_val.jsonl",
            images="coco.tar.gz",
            protocol="box",
            family="referring",
            metric="Acc@IoU0.5",
            description=(
                "RefCOCOg val, referring expression -> one box "
                "(Rex-Omni protocol, Acc@IoU0.5 on the first predicted box)."
            ),
        ),
        Benchmark(
            task="loc_box_refcocog_test",
            dataset="RefCOCOg_test",
            annotations="_annotations/box_eval/RefCOCOg_test.jsonl",
            images="coco.tar.gz",
            protocol="box",
            family="referring",
            metric="Acc@IoU0.5",
            description=(
                "RefCOCOg test, referring expression -> one box "
                "(Rex-Omni protocol, Acc@IoU0.5 on the first predicted box)."
            ),
        ),
    )
}


def get_benchmark(task: str) -> Benchmark:
    if task not in BENCHMARKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of: {sorted(BENCHMARKS)}")
    return BENCHMARKS[task]
