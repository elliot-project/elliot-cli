"""The benchmarks this suite runs: one table entry per elliot-cli task.

Each benchmark names a pinned Hugging Face dataset (``repo`` at
``revision``), the files to download from it, the archive holding its images
(if any) and the ``builder`` in ``data.py`` that turns its annotations into
the evaluator's records. How the questions are asked, read and scored is
the vendored evaluator's (``_vendor/benchmarks/``, ``_vendor/kinds/``,
``_vendor/prompts/``), chosen from ``dataset``, ``protocol`` and the model's
prompt family.

Adding a benchmark with an existing source layout and protocol is one more
entry here.
"""

from __future__ import annotations

from dataclasses import dataclass

# Rex-Omni's evaluation data: annotations and image tarballs for the box sets.
EVALDATA_REPO = "Mountchicken/Rex-Omni-EvalData"
EVALDATA_REVISION = "daff862ba483f56ccaba9af5a12e118a9372ede8"

SCREENSPOT_V2_REPO = "OS-Copilot/ScreenSpot-v2"
SCREENSPOT_V2_REVISION = "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"

SCREENSPOT_PRO_REPO = "likaixin/ScreenSpot-Pro"
SCREENSPOT_PRO_REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"

# REFER annotations (raw COCO boxes, original split labels) as parquet. Their
# images are COCO train2014; lmms-lab's RefCOCO/RefCOCO+ parquets carry every
# image of the val/testA/testB splits as the original COCO JPEG bytes.
REFCOCO_REPO = "jxu124/refcoco"
REFCOCO_REVISION = "9fba8200c5326e996f789191f095bd464ef1d09e"
REFCOCOPLUS_REPO = "jxu124/refcocoplus"
REFCOCOPLUS_REVISION = "12e20b0b6039fbf656e89e2f26597e84c1037847"
REFER_FILES = ("data/validation-*.parquet", "data/test-*.parquet", "data/testB-*.parquet")
REFCOCO_IMAGES = ("lmms-lab/RefCOCO", "a5dff0b3194715fda69b2d6a0d2aaafb41eaa407")
REFCOCOPLUS_IMAGES = ("lmms-lab/RefCOCOplus", "a283082593c437efc2bb9876d43bc3075cd914fe")

ODINW_REPO = "kcz358/ODinW-13"
ODINW_REVISION = "0a74ce5b8e35c7dfa790d948f5d403f13aa600ee"
ODINW_PARQUET = "data/test-00000-of-00001.parquet"
ODINW_DATASETS = (
    "AerialMaritimeDrone",
    "Aquarium",
    "CottontailRabbits",
    "EgoHands",
    "NorthAmericaMushrooms",
    "Packages",
    "PascalVOC",
    "Raccoon",
    "ShellfishOpenImages",
    "VehiclesOpenImages",
    "pistols",
    "pothole",
    "thermalDogsAndPeople",
)

REFSPATIAL_REPO = "BAAI/RefSpatial-Bench"
REFSPATIAL_REVISION = "5cb4c34a36c09962442fc5b76e2e462b75008329"


_F1 = "F1@mean"  # mean F1 over IoU 0.5:0.95, Rex-Omni's box metric


@dataclass(frozen=True)
class Benchmark:
    task: str  # elliot-cli task name
    dataset: str  # dataset_name of its records
    repo: str  # Hugging Face dataset holding annotations and images
    revision: str  # pinned commit of that dataset
    files: tuple[str, ...]  # download patterns inside the repo
    images: str | None  # archive (.tar.gz or .zip) extracted once; None: images in repo
    builder: str  # how data.py builds records from the annotations
    protocol: str  # benchmark_protocol: selects the scorer
    family: str  # benchmark_family, as recorded in the original manifests
    metric: str  # headline metric reported to elliot-cli
    description: str
    # dataset_name its annotation rows carry, where it differs from ``dataset``
    # (LVIS rows say LVIS_fullval; the evaluator names them after the file)
    row_dataset: str | None = None
    # (repo, revision, files) of the images when they come from another
    # dataset than the annotations: an archive, or parquet files holding the
    # images (RefCOCO: COCO train2014 images from lmms-lab's parquets)
    image_source: tuple[str, str, str] | None = None

    @property
    def annotations(self) -> str:
        """The annotation file of a Rex-Omni box or point benchmark."""
        return f"_annotations/{self.protocol}_eval/{self.dataset}.jsonl"


def _box(
    task, dataset, images, family, metric, description, extra_files=(), row_dataset=None
) -> Benchmark:
    """A Rex-Omni box benchmark: one query per row of its annotation file."""
    return Benchmark(
        task=task,
        dataset=dataset,
        row_dataset=row_dataset,
        repo=EVALDATA_REPO,
        revision=EVALDATA_REVISION,
        files=(f"_annotations/box_eval/{dataset}.jsonl", images, *extra_files),
        images=images,
        builder="rex_box_jsonl",
        protocol="box",
        family=family,
        metric=metric,
        description=description,
    )


def _ocr(task, dataset, images, description) -> Benchmark:
    """A Rex-Omni OCR benchmark: boxes for supplied transcriptions, ten per query."""
    return Benchmark(
        task=task,
        dataset=dataset,
        repo=EVALDATA_REPO,
        revision=EVALDATA_REVISION,
        files=(f"_annotations/box_eval/{dataset}.jsonl", images),
        images=images,
        builder="rex_ocr_jsonl",
        protocol="box",
        family="ocr_localization",
        metric=_F1,
        description=description,
    )


def _refer(task, dataset, repo, revision, images, description) -> Benchmark:
    """RefCOCO/RefCOCO+ (REFER): one query per referring sentence of a split."""
    split = dataset.rsplit("_", 1)[1]
    return Benchmark(
        task=task,
        dataset=dataset,
        repo=repo,
        revision=revision,
        files=REFER_FILES,
        images=None,
        image_source=(*images, f"data/{split}-*.parquet"),
        builder="refer_parquet",
        protocol="box",
        family="referring",
        metric="Acc@IoU0.5",
        description=description,
    )


def _odinw(name) -> Benchmark:
    """One ODinW13 dataset: one query per image, asking for every category."""
    return Benchmark(
        task=f"loc_box_odinw13_{name.lower()}",
        dataset=f"ODinW13_{name}",
        repo=ODINW_REPO,
        revision=ODINW_REVISION,
        files=(ODINW_PARQUET,),
        images=ODINW_PARQUET,
        builder="odinw13_parquet",
        protocol="box",
        family="odinw13",
        metric="mAP",
        description=f"ODinW13 {name}, detection of every dataset category "
        "(COCO box AP with confidence 1, as in Qwen3-VL's evaluation).",
    )


def _refspatial(split) -> Benchmark:
    """One RefSpatialBench split: point to the region a spatial question names."""
    return Benchmark(
        task=f"loc_point_refspatial_{split.lower()}",
        dataset=f"RefSpatialBench_{split}",
        repo=REFSPATIAL_REPO,
        revision=REFSPATIAL_REVISION,
        files=(f"{split}/*",),
        images=None,
        builder="refspatial",
        protocol="point",
        family="spatial_pointing",
        metric="accuracy",
        description=f"RefSpatialBench {split}, point to the region a spatial question "
        "names (share of predicted points inside its mask).",
    )


def _point(task, dataset, images, description) -> Benchmark:
    """A Rex-Omni point benchmark: one query per mask category of each row."""
    return Benchmark(
        task=task,
        dataset=dataset,
        repo=EVALDATA_REPO,
        revision=EVALDATA_REVISION,
        files=(f"_annotations/point_eval/{dataset}.jsonl", images),
        images=images,
        builder="rex_point_jsonl",
        protocol="point",
        family="pointing",
        metric="F1@0.5",
        description=description,
    )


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
        _box(
            "loc_box_coco",
            "COCO",
            "coco.tar.gz",
            "common_detection",
            _F1,
            "COCO val2017, detection of the categories present in each image "
            "(Rex-Omni protocol, F1 from the official COCO evaluation by FastEvaluate).",
        ),
        _box(
            "loc_box_lvis",
            "LVIS",
            "coco.tar.gz",
            "common_detection",
            _F1,
            "LVIS v1 val, detection of the categories present in each image "
            "(Rex-Omni protocol, F1 from the official LVIS evaluation by FastEvaluate).",
            extra_files=("missing_annotaitons/lvis_v1_val_with_filename2.json",),
            row_dataset="LVIS_fullval",
        ),
        _ocr(
            "loc_ocr_totaltext",
            "TotalText",
            "totaltext.tar.gz",
            "TotalText, a box for each supplied word (Rex-Omni protocol, F1@mean).",
        ),
        _ocr(
            "loc_ocr_sroie",
            "SROIE",
            "sroie.tar.gz",
            "SROIE receipts, a box for each supplied text line "
            "(Rex-Omni protocol, F1@mean).",
        ),
        _ocr(
            "loc_ocr_ic15",
            "IC15",
            "ic15.tar.gz",
            "ICDAR 2015, a box for each supplied word (Rex-Omni protocol, F1@mean).",
        ),
        _ocr(
            "loc_ocr_hiertext",
            "HierText",
            "hiertext.tar.gz",
            "HierText, a box for each supplied text line (Rex-Omni protocol, F1@mean).",
        ),
        _point(
            "loc_point_coco",
            "COCO",
            "coco.tar.gz",
            "COCO, point at every instance of a category "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        _point(
            "loc_point_lvis",
            "LVIS",
            "coco.tar.gz",
            "LVIS, point at every instance of a category "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        _point(
            "loc_point_dense200",
            "Dense200",
            "dense200.tar.gz",
            "Dense200, point at every instance in densely packed scenes "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        _point(
            "loc_point_visdrone",
            "VisDrone",
            "visdrone.tar.gz",
            "VisDrone, point at every instance of a category in drone images "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        _point(
            "loc_point_humanref",
            "HumanRef",
            "humanref.tar.gz",
            "HumanRef, point at every person matching a referring expression "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        _point(
            "loc_point_refcocog_val",
            "RefCOCOg_val",
            "coco.tar.gz",
            "RefCOCOg val, point at the object a referring expression describes "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        _point(
            "loc_point_refcocog_test",
            "RefCOCOg_test",
            "coco.tar.gz",
            "RefCOCOg test, point at the object a referring expression describes "
            "(Rex-Omni protocol, F1@0.5: a point is correct inside the object mask).",
        ),
        Benchmark(
            task="loc_gui_screenspot_v2",
            dataset="screenspot_v2",
            repo=SCREENSPOT_V2_REPO,
            revision=SCREENSPOT_V2_REVISION,
            files=(
                "screenspot_desktop_v2.json",
                "screenspot_mobile_v2.json",
                "screenspot_web_v2.json",
                "screenspotv2_image.zip",
            ),
            images="screenspotv2_image.zip",
            builder="screenspot_v2",
            protocol="gui",
            family="gui_grounding",
            metric="accuracy",
            description=(
                "ScreenSpot-v2, GUI grounding on desktop, mobile and web screenshots "
                "(click accuracy: predicted point or box centre inside the element)."
            ),
        ),
        Benchmark(
            task="loc_gui_screenspot_pro",
            dataset="sspro",
            repo=SCREENSPOT_PRO_REPO,
            revision=SCREENSPOT_PRO_REVISION,
            files=("annotations/*.json", "images/**"),
            images=None,
            builder="screenspot_pro",
            protocol="gui",
            family="gui_grounding",
            metric="accuracy",
            description=(
                "ScreenSpot-Pro, GUI grounding on high-resolution professional "
                "software (click accuracy: predicted point or box centre inside the element)."
            ),
        ),
    )
}

BENCHMARKS.update(
    {
        b.task: b
        for b in (
            *(
                _refer(
                    f"loc_box_{key}_{split.lower()}",
                    f"{name}_{split}",
                    repo,
                    revision,
                    images,
                    f"{name} {split} (unc), referring expression -> one box "
                    "(Acc@IoU0.5 on the first predicted box).",
                )
                for key, name, repo, revision, images in (
                    (
                        "refcoco",
                        "RefCOCO",
                        REFCOCO_REPO,
                        REFCOCO_REVISION,
                        REFCOCO_IMAGES,
                    ),
                    (
                        "refcocoplus",
                        "RefCOCO+",
                        REFCOCOPLUS_REPO,
                        REFCOCOPLUS_REVISION,
                        REFCOCOPLUS_IMAGES,
                    ),
                )
                for split in ("val", "testA", "testB")
            ),
            *(_odinw(name) for name in ODINW_DATASETS),
            *(_refspatial(split) for split in ("Location", "Placement", "Unseen")),
        )
    }
)


def get_benchmark(task: str) -> Benchmark:
    if task not in BENCHMARKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of: {sorted(BENCHMARKS)}")
    return BENCHMARKS[task]
