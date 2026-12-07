"""CLIP_benchmark image task registry.

Covers the 41 public Hugging Face WebDataset image benchmarks shipped with
LAION-AI/CLIP_benchmark (``clip-benchmark/wds_*``): zero-shot classification,
multi-label classification, and image-text retrieval.

Every canonical task name is prefixed ``clip_benchmark_image_`` so results
never collide with built-in lmms-eval or other contrib suites.
"""

from __future__ import annotations

from dataclasses import dataclass

from oellm.core.base_task import BaseTask

SUITE_NAME = "clip_benchmark_image"
TASK_NAME_PREFIX = "clip_benchmark_image_"

_WDS_TEST_PATTERNS: tuple[str, ...] = (
    "test/*",
    "classnames.txt",
    "zeroshot_classification_templates.txt",
    "dataset_type.txt",
)

# Matches clip_benchmark/datasets/webdatasets.txt.
_RETRIEVAL_DATASETS: tuple[str, ...] = (
    "mscoco_captions",
    "flickr8k",
    "flickr30k",
)

_IMAGENET_DATASETS: tuple[str, ...] = (
    "imagenet1k",
    "imagenetv2",
    "imagenet_sketch",
    "imagenet-a",
    "imagenet-r",
    "imagenet-o",
    "objectnet",
)

_GENERAL_CLASSIFICATION_DATASETS: tuple[str, ...] = (
    "fer2013",
    "voc2007",
    "voc2007_multilabel",
    "sun397",
    "cars",
    "fgvc_aircraft",
    "mnist",
    "stl10",
    "gtsrb",
    "country211",
    "renderedsst2",
)

_VTAB_DATASETS: tuple[str, ...] = (
    "vtab/caltech101",
    "vtab/cifar10",
    "vtab/cifar100",
    "vtab/clevr_count_all",
    "vtab/clevr_closest_object_distance",
    "vtab/diabetic_retinopathy",
    "vtab/dmlab",
    "vtab/dsprites_label_orientation",
    "vtab/dsprites_label_x_position",
    "vtab/dsprites_label_y_position",
    "vtab/dtd",
    "vtab/eurosat",
    "vtab/kitti_closest_vehicle_distance",
    "vtab/flowers",
    "vtab/pets",
    "vtab/pcam",
    "vtab/resisc45",
    "vtab/smallnorb_label_azimuth",
    "vtab/smallnorb_label_elevation",
    "vtab/svhn",
)

_CORE_DATASETS: tuple[str, ...] = (
    "vtab/cifar10",
    "vtab/cifar100",
    "vtab/pets",
    "vtab/flowers",
    "vtab/dtd",
    "flickr8k",
    "imagenetv2",
)


@dataclass(frozen=True)
class ClipBenchmarkImageTaskSpec:
    """Metadata for one CLIP_benchmark image WebDataset task."""

    name: str
    dataset: str  # e.g. "vtab/cifar10" or "flickr8k"
    hf_repo: str  # e.g. "clip-benchmark/wds_vtab-cifar10"
    eval_task: str  # "zeroshot_classification" or "zeroshot_retrieval"
    primary_metric: str
    family: str  # "retrieval" | "imagenet" | "vtab" | "classification"

    @property
    def wds_name(self) -> str:
        return f"wds/{self.dataset}"

    @property
    def hf_dataset_files(self) -> list[dict]:
        return [{"repo_id": self.hf_repo, "patterns": list(_WDS_TEST_PATTERNS)}]


def _canonical_name(dataset: str) -> str:
    slug = dataset.replace("/", "_").replace("-", "_")
    return f"{TASK_NAME_PREFIX}{slug}"


def _hf_repo(dataset: str) -> str:
    return f"clip-benchmark/wds_{dataset.replace('/', '-')}"


def _make_spec(dataset: str, family: str) -> ClipBenchmarkImageTaskSpec:
    if dataset in _RETRIEVAL_DATASETS:
        eval_task = "zeroshot_retrieval"
        metric = "image_retrieval_recall@5"
    elif dataset == "voc2007_multilabel":
        eval_task = "zeroshot_classification"
        metric = "mean_average_precision"
    else:
        eval_task = "zeroshot_classification"
        metric = "acc1"
    return ClipBenchmarkImageTaskSpec(
        name=_canonical_name(dataset),
        dataset=dataset,
        hf_repo=_hf_repo(dataset),
        eval_task=eval_task,
        primary_metric=metric,
        family=family,
    )


CLIP_BENCHMARK_IMAGE_TASKS: tuple[ClipBenchmarkImageTaskSpec, ...] = (
    tuple(_make_spec(d, "retrieval") for d in _RETRIEVAL_DATASETS)
    + tuple(_make_spec(d, "imagenet") for d in _IMAGENET_DATASETS)
    + tuple(_make_spec(d, "classification") for d in _GENERAL_CLASSIFICATION_DATASETS)
    + tuple(_make_spec(d, "vtab") for d in _VTAB_DATASETS)
)

_BY_NAME: dict[str, ClipBenchmarkImageTaskSpec] = {
    t.name: t for t in CLIP_BENCHMARK_IMAGE_TASKS
}

CORE_TASK_NAMES: tuple[str, ...] = tuple(_canonical_name(d) for d in _CORE_DATASETS)


def get_task_spec(task_name: str) -> ClipBenchmarkImageTaskSpec:
    """Return the :class:`ClipBenchmarkImageTaskSpec` for *task_name*."""
    try:
        return _BY_NAME[task_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown clip_benchmark_image task {task_name!r}. "
            f"Expected one of {len(_BY_NAME)} registered tasks "
            f"(e.g. 'clip_benchmark_image_vtab_cifar10', 'clip_benchmark_image_flickr8k')."
        ) from exc


class ClipBenchmarkImageTask(BaseTask):
    """BaseTask wrapper around a :class:`ClipBenchmarkImageTaskSpec`."""

    def __init__(self, spec: ClipBenchmarkImageTaskSpec) -> None:
        self._spec = spec

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def primary_metric(self) -> str:
        return self._spec.primary_metric

    @property
    def description(self) -> str:
        return (
            f"CLIP_benchmark image {self._spec.eval_task} on {self._spec.wds_name} "
            f"({self._spec.hf_repo})."
        )

    @property
    def hf_dataset_files(self) -> list[dict]:
        return self._spec.hf_dataset_files
