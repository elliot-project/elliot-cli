"""CLIP_benchmark image task registry (41 ``clip-benchmark/wds_*`` HF repos)."""

from __future__ import annotations

from dataclasses import dataclass

SUITE_NAME = "clip_benchmark_image"
TASK_NAME_PREFIX = "clip_benchmark_image_"

_WDS_TEST_PATTERNS = (
    "test/*",
    "classnames.txt",
    "zeroshot_classification_templates.txt",
    "dataset_type.txt",
)

# Matches clip_benchmark/datasets/webdatasets.txt.
_GROUPS: dict[str, tuple[str, ...]] = {
    "retrieval": ("mscoco_captions", "flickr8k", "flickr30k"),
    "imagenet": (
        "imagenet1k",
        "imagenetv2",
        "imagenet_sketch",
        "imagenet-a",
        "imagenet-r",
        "imagenet-o",
        "objectnet",
    ),
    "classification": (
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
    ),
    "vtab": (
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
    ),
}

_CORE_DATASETS = (
    "vtab/cifar10",
    "vtab/cifar100",
    "vtab/pets",
    "vtab/flowers",
    "vtab/dtd",
    "flickr8k",
    "imagenetv2",
)


@dataclass(frozen=True)
class ImageTaskSpec:
    name: str
    dataset: str
    hf_repo: str
    eval_task: str
    primary_metric: str
    family: str

    @property
    def wds_name(self) -> str:
        return f"wds/{self.dataset}"

    @property
    def hf_dataset_files(self) -> list[dict]:
        return [{"repo_id": self.hf_repo, "patterns": list(_WDS_TEST_PATTERNS)}]


def _canonical(dataset: str) -> str:
    return TASK_NAME_PREFIX + dataset.replace("/", "_").replace("-", "_")


def _spec(dataset: str, family: str) -> ImageTaskSpec:
    if family == "retrieval":
        eval_task, metric = "zeroshot_retrieval", "image_retrieval_recall@5"
    elif dataset == "voc2007_multilabel":
        eval_task, metric = "zeroshot_classification", "mean_average_precision"
    else:
        eval_task, metric = "zeroshot_classification", "acc1"
    return ImageTaskSpec(
        name=_canonical(dataset),
        dataset=dataset,
        hf_repo=f"clip-benchmark/wds_{dataset.replace('/', '-')}",
        eval_task=eval_task,
        primary_metric=metric,
        family=family,
    )


CLIP_BENCHMARK_IMAGE_TASKS: tuple[ImageTaskSpec, ...] = tuple(
    _spec(d, fam) for fam, dsets in _GROUPS.items() for d in dsets
)
_BY_NAME = {t.name: t for t in CLIP_BENCHMARK_IMAGE_TASKS}
CORE_TASK_NAMES: tuple[str, ...] = tuple(_canonical(d) for d in _CORE_DATASETS)


def get_task_spec(task_name: str) -> ImageTaskSpec:
    assert task_name in _BY_NAME, f"Unknown clip_benchmark_image task: {task_name!r}"
    return _BY_NAME[task_name]
