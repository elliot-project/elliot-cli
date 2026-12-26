"""Locate the evaluation data and turn annotations into evaluator records.

elliot-cli downloads each benchmark's files on the login node
(``hf_dataset_files`` in ``task.py``). On the compute node this module
resolves them from the HF cache, extracts the image archive once into
``$HF_HOME/elliot_localization/<revision>/`` and builds one record per query.

The records are those of the manifests the evaluator was run with: for every
benchmark here, the rows of the original manifests are rebuilt field for
field (``scripts/elliot_localization_parity.py``).

``ELLIOT_LOC_EVALDATA_DIR`` may instead point at an existing, already
extracted Rex-Omni EvalData directory (the layout ``download_evaldata.sh``
creates); it applies to the Rex-Omni box benchmarks only.
"""

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path

from oellm.contrib.elliot_localization.benchmarks import EVALDATA_REPO, Benchmark

logger = logging.getLogger(__name__)


def _hub_cache(env: dict[str, str]) -> Path | None:
    return Path(env["HF_HOME"]) / "hub" if env.get("HF_HOME") else None


def resolve_evaldata(benchmark: Benchmark, env: dict[str, str]) -> tuple[Path, Path]:
    """Return ``(source_dir, image_root)``: the repo snapshot and the image root."""
    local = env.get("ELLIOT_LOC_EVALDATA_DIR", "").strip()
    if local and benchmark.repo == EVALDATA_REPO:
        root = Path(local)
        if not (root / benchmark.annotations).is_file():
            raise FileNotFoundError(
                f"ELLIOT_LOC_EVALDATA_DIR={local!r} has no {benchmark.annotations}"
            )
        return root, root

    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=benchmark.repo,
            repo_type="dataset",
            revision=benchmark.revision,
            allow_patterns=list(benchmark.files),
            cache_dir=_hub_cache(env),
        )
    )
    for pattern in benchmark.files:
        if not glob.glob(str(snapshot / pattern), recursive=True):
            raise FileNotFoundError(
                f"{pattern} is missing from the HF cache of {benchmark.repo}. Schedule "
                "through `oellm-eval schedule` so the login node downloads it first."
            )
    if benchmark.image_source:
        return snapshot, _image_source_root(benchmark.image_source, env)
    if benchmark.images is None:
        return snapshot, snapshot
    if not env.get("HF_HOME"):
        raise RuntimeError("HF_HOME must be set to extract the evaluation images")
    image_root = Path(env["HF_HOME"]) / "elliot_localization" / benchmark.revision[:12]
    if benchmark.images.endswith(".parquet"):
        materialize_odinw_once(snapshot / benchmark.images, image_root)
    else:
        extract_once(snapshot / benchmark.images, image_root)
    return snapshot, image_root


def _image_source_root(image_source: tuple[str, str, str], env: dict[str, str]) -> Path:
    """Image root of a benchmark whose images are another dataset's archive."""
    repo, revision, archive = image_source
    local = env.get("ELLIOT_LOC_EVALDATA_DIR", "").strip()
    if local and repo == EVALDATA_REPO:
        return Path(local)
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[archive],
            cache_dir=_hub_cache(env),
        )
    )
    if not env.get("HF_HOME"):
        raise RuntimeError("HF_HOME must be set to extract the evaluation images")
    image_root = Path(env["HF_HOME"]) / "elliot_localization" / revision[:12]
    if archive.endswith(".parquet"):
        for parquet in sorted(snapshot.glob(archive)):
            materialize_coco_images_once(parquet, image_root)
    else:
        extract_once(snapshot / archive, image_root)
    return image_root


def materialize_coco_images_once(parquet: Path, dest: Path) -> None:
    """Write the COCO train2014 images a parquet carries (``file_name`` and
    ``image`` bytes, as in lmms-lab's RefCOCO sets) as
    ``coco/train2014/COCO_train2014_<image id>.jpg``, unchanged, once. Their
    ``file_name`` adds the annotation id (``..._<image id>_<ann id>.jpg``)."""
    import fcntl
    import re

    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / f".materialized_{parquet.name}"
    if stamp.exists():
        return
    with open(dest / ".extract.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stamp.exists():
            return
        import pyarrow.parquet as pq

        logger.info("Writing the images of %s into %s", parquet.name, dest)
        images_dir = dest / "coco" / "train2014"
        images_dir.mkdir(parents=True, exist_ok=True)
        for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=64, columns=["file_name", "image"]
        ):
            for row in batch.to_pylist():
                name = re.sub(r"_\d+\.jpg$", ".jpg", row["file_name"])
                path = images_dir / name
                if not path.exists():
                    path.write_bytes(row["image"]["bytes"])
        stamp.touch()


def extract_once(archive: Path, dest: Path) -> None:
    """Extract *archive* (.tar.gz or .zip) into *dest* unless already done.

    Several jobs can reach this at the same time, so extraction holds an
    exclusive lock and the stamp file is written only after it succeeded.
    """
    import fcntl

    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / f".extracted_{archive.name}"
    if stamp.exists():
        return
    with open(dest / ".extract.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stamp.exists():
            return
        logger.info("Extracting %s into %s (first use only)", archive.name, dest)
        if archive.name.endswith(".zip"):
            import zipfile

            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.namelist():
                    if member.startswith("/") or ".." in Path(member).parts:
                        raise ValueError(f"Unsafe path in {archive.name}: {member}")
                zipped.extractall(dest)
        else:
            import tarfile

            with tarfile.open(archive) as tarred:
                tarred.extractall(dest, filter="data")
        stamp.touch()


def materialize_odinw_once(parquet: Path, dest: Path) -> None:
    """Write the ODinW13 images and per-dataset COCO ground truth, once.

    As the evaluator's extra-benchmark builder (``odinw`` in
    ``build_extra_manifest.py``) writes them: image *k* of dataset *name*
    (in parquet order, from 1) becomes ``odinw13/<name>_<k>.image``; each
    dataset gets ``odinw13/<name>.coco.json`` with its categories numbered
    from 1 in their listed order, the images, and one annotation per box
    (XYWH, ``iscrowd=0``). Same locking as ``extract_once``.
    """
    import fcntl
    import io
    from collections import defaultdict

    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / f".materialized_{parquet.name}"
    if stamp.exists():
        return
    with open(dest / ".extract.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stamp.exists():
            return
        import pyarrow.parquet as pq
        from PIL import Image

        logger.info("Writing %s into %s", parquet.name, dest)
        images_dir = dest / "odinw13"
        images_dir.mkdir(parents=True, exist_ok=True)
        grouped = defaultdict(list)
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=32):
            for source in batch.to_pylist():
                name = source["dataset_name"]
                if Path(name).name != name:
                    raise ValueError("Invalid dataset name")
                image_id = len(grouped[name]) + 1
                media = source["image"]
                payload = media.get("bytes")
                if payload is None:
                    payload = (parquet.parent / media["path"]).read_bytes()
                with Image.open(io.BytesIO(payload)) as im:
                    width, height = im.size
                    im.verify()
                image = images_dir / f"{name}_{image_id}.image"
                image.write_bytes(payload)
                grouped[name].append((source, image_id, image, width, height))
        if len(grouped) != 13:
            raise ValueError(f"Expected 13 ODinW datasets, found {sorted(grouped)}")
        for name, items in sorted(grouped.items()):
            categories = items[0][0]["categories"]
            cat_ids = {c: i + 1 for i, c in enumerate(categories)}
            coco = {
                "info": {},
                "images": [],
                "annotations": [],
                "categories": [{"id": i, "name": c} for c, i in cat_ids.items()],
            }
            for source, image_id, image, width, height in items:
                coco["images"].append(
                    {
                        "id": image_id,
                        "file_name": str(image),
                        "width": width,
                        "height": height,
                    }
                )
                for box, label in zip(source["bboxes"], source["labels"], strict=True):
                    x1, y1, x2, y2 = box
                    coco["annotations"].append(
                        {
                            "id": len(coco["annotations"]) + 1,
                            "image_id": image_id,
                            "category_id": cat_ids[label],
                            "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "area": (x2 - x1) * (y2 - y1),
                            "iscrowd": 0,
                        }
                    )
            (images_dir / (name + ".coco.json")).write_text(json.dumps(coco) + "\n")
        stamp.touch()


# ---------------------------------------------------------------- row builders
# Each returns the annotation rows in source order; build_records adds the
# fields every record carries.


def _rex_box_jsonl(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """Rex-Omni ``_annotations/box_eval/<dataset>.jsonl``: one row per query.

    Rows that carry ``row_dataset`` (LVIS rows say ``LVIS_fullval``) are named
    after the file, as the evaluator's ``normalize_record`` names them."""
    with (source_dir / benchmark.annotations).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if benchmark.row_dataset:
        for row in rows:
            if row.get("dataset_name") == benchmark.row_dataset:
                row["dataset_name"] = benchmark.dataset
    return rows


def _rex_point_jsonl(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """Rex-Omni ``_annotations/point_eval/<dataset>.jsonl``: one query per mask category.

    As the evaluator's full-suite manifest builder (``expand`` in
    ``build_full_localization.py``) builds point queries: rows without masks
    are skipped, each mask category of a row becomes one query whose ``gt``
    and ``gt_mask`` hold only that category's masks, and a query without
    masks is skipped. ``dataset_name`` is the file's name, as the builder's
    ``normalize_record`` sets it (LVIS rows say ``LVIS_fullval``).
    """
    rows = []
    with (source_dir / benchmark.annotations).open(encoding="utf-8") as handle:
        for source_row, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            row.pop("predict", None)
            masks = row.get("gt_mask")
            if not isinstance(masks, dict) or not masks:
                continue
            for query, label in enumerate(masks):
                if not masks[label]:
                    continue
                selected = {label: masks[label]}
                rows.append(
                    dict(
                        row,
                        categories=[label],
                        gt=selected,
                        gt_mask=selected,
                        dataset_name=benchmark.dataset,
                        source_row=source_row,
                        query=query,
                    )
                )
    return rows


def _rex_ocr_jsonl(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """Rex-Omni ``_annotations/box_eval/<dataset>.jsonl`` for OCR: the row's
    transcriptions, at most ten per query.

    As the evaluator's full-suite manifest builder (``expand`` in
    ``build_full_localization.py``) builds OCR queries: each row's
    transcriptions (the keys of ``gt``), in order, are split into chunks of
    ten; each chunk is one query whose ``categories`` and ``gt`` hold only
    those transcriptions, and a query without boxes is skipped.
    """
    rows = []
    with (source_dir / benchmark.annotations).open(encoding="utf-8") as handle:
        for source_row, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            row.pop("predict", None)
            labels = list(row["gt"])
            for offset in range(0, len(labels), 10):
                chunk = labels[offset : offset + 10]
                gt = {label: row["gt"][label] for label in chunk}
                if not any(gt.values()):
                    continue
                rows.append(
                    dict(
                        row,
                        categories=chunk,
                        gt=gt,
                        source_row=source_row,
                        query=offset // 10,
                    )
                )
    return rows


def _screenspot_v2(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """Desktop, mobile, then web; boxes are ``[x, y, w, h]`` in the source."""
    rows = []
    for part in ("desktop", "mobile", "web"):
        with (source_dir / f"screenspot_{part}_v2.json").open(encoding="utf-8") as handle:
            for r in json.load(handle):
                x, y, w, h = map(float, r["bbox"])
                rows.append(
                    {
                        "image_path": f"screenspotv2_image/{r['img_filename']}",
                        "categories": [r["instruction"]],
                        "gt": {r["instruction"]: [[x, y, x + w, y + h]]},
                        "task_name": "gui_pointing",
                        "data_source": r["data_source"],
                        "data_type": r["data_type"],
                        "dataset_name": benchmark.dataset,
                    }
                )
    return rows


def _screenspot_pro(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """``annotations/*.json`` in file-name order, as the evaluator's
    ``make_sspro_converted_box.py`` reads them; boxes are already ``[x1, y1, x2, y2]``."""
    rows = []
    for path in sorted((source_dir / "annotations").glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            for r in json.load(handle):
                x1, y1, x2, y2 = map(float, r["bbox"])
                rows.append(
                    {
                        "image_path": f"images/{r['img_filename']}",
                        "categories": [r["instruction"]],
                        "gt": {r["instruction"]: [[x1, y1, x2, y2]]},
                        "task_name": "gui_pointing",
                        "data_source": r.get("group", ""),
                        "data_type": r.get("ui_type", ""),
                        "dataset_name": benchmark.dataset,
                    }
                )
    return rows


def _refer_parquet(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """RefCOCO/RefCOCO+ (REFER parquet): one query per sentence of the split.

    As the evaluator's extra-benchmark builder (``referring`` in
    ``build_extra_manifest.py``): the row's own split label is used (the
    parquet file called ``test`` holds testA), the box is the raw COCO
    annotation (XYWH -> XYXY), and every sentence is one query whose sample
    id is its sentence id.
    """
    import pyarrow.parquet as pq

    split = benchmark.dataset.rsplit("_", 1)[1]
    rows = []
    for path in sorted((source_dir / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for ref in batch.to_pylist():
                if ref["split"] != split:
                    continue
                ann = json.loads(ref["raw_anns"])
                info = json.loads(ref["raw_image_info"])
                if ann["id"] != ref["ann_id"] or info["id"] != ref["image_id"]:
                    raise ValueError("REFER annotation/image identity mismatch")
                x, y, w, h = ann["bbox"]
                for sent in ref["sentences"]:
                    text = sent["sent"]
                    rows.append(
                        {
                            "sample_id": f"box:{benchmark.dataset}:{sent['sent_id']}",
                            "dataset_name": benchmark.dataset,
                            "task_name": "referring",
                            "image_path": f"coco/train2014/{info['file_name']}",
                            "categories": [text],
                            "gt": {text: [[x, y, x + w, y + h]]},
                            "evaluation": {"metric": "referring_accuracy"},
                        }
                    )
    return rows


def _odinw13_parquet(
    benchmark: Benchmark, source_dir: Path, image_root: Path
) -> list[dict]:
    """One ODinW13 dataset (``materialize_odinw_once`` wrote its images and
    ground truth): one query per image asking for every dataset category,
    absent ones included, scored with COCO AP against that ground truth."""
    import pyarrow.parquet as pq

    name = benchmark.dataset.removeprefix("ODinW13_")
    columns = ["dataset_name", "categories", "bboxes", "labels"]
    rows = []
    categories = None
    for batch in pq.ParquetFile(source_dir / benchmark.files[0]).iter_batches(
        batch_size=256, columns=columns
    ):
        for source in batch.to_pylist():
            if source["dataset_name"] != name:
                continue
            image_id = len(rows) + 1
            if categories is None:
                categories = source["categories"]
                if len(set(categories)) != len(categories):
                    raise ValueError("Duplicate categories")
            if source["categories"] != categories:
                raise ValueError("Category order differs within dataset")
            if len(source["bboxes"]) != len(source["labels"]):
                raise ValueError("Box/label count mismatch")
            targets: dict[str, list] = {}
            for box, label in zip(source["bboxes"], source["labels"], strict=True):
                x1, y1, x2, y2 = box
                if label not in categories or x2 < x1 or y2 < y1:
                    raise ValueError("Invalid ODinW annotation")
                targets.setdefault(label, []).append(box)
            rows.append(
                {
                    "sample_id": f"box:{benchmark.dataset}:{image_id}",
                    "dataset_name": benchmark.dataset,
                    "task_name": "detection",
                    "image_path": f"odinw13/{name}_{image_id}.image",
                    "categories": categories,
                    "gt": targets,
                    "evaluation": {
                        "metric": "coco_ap",
                        "image_id": image_id,
                        "coco_gt": str(image_root / "odinw13" / f"{name}.coco.json"),
                    },
                }
            )
    return rows


def _refspatial(benchmark: Benchmark, source_dir: Path, image_root: Path) -> list[dict]:
    """One RefSpatialBench split: its question, and the valid region's mask as RLE.

    As the evaluator's extra-benchmark builder (``refspatial`` in
    ``build_extra_manifest.py``): the released question is kept for the
    prompt, and image and mask must have the same size.
    """
    import numpy as np
    from PIL import Image
    from pycocotools import mask as mask_utils

    split = benchmark.dataset.removeprefix("RefSpatialBench_")
    root = source_dir / split
    rows = []
    for item in json.loads((root / "question.json").read_text()):
        with Image.open(root / item["mask_path"]) as im:
            mask = np.asarray(im)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask = np.asfortranarray(mask > 0, dtype=np.uint8)
        if not mask.any():
            raise ValueError(f"Empty RefSpatial mask: {split}/{item['id']}")
        with Image.open(root / item["rgb_path"]) as im:
            if im.size != (mask.shape[1], mask.shape[0]):
                raise ValueError("Image/mask dimensions differ")
        rle = mask_utils.encode(mask)
        rle["counts"] = rle["counts"].decode("ascii")
        rows.append(
            {
                "sample_id": f"point:{benchmark.dataset}:{item['id']}",
                "dataset_name": benchmark.dataset,
                "task_name": "pointing_referring",
                "image_path": f"{split}/{item['rgb_path']}",
                "categories": [item["object"]],
                "gt": {item["object"]: [rle]},
                "evaluation": {
                    "metric": "refspatial_accuracy",
                    "question": item["prompt"],
                    "reasoning_step": item["step"],
                },
            }
        )
    return rows


BUILDERS = {
    "rex_box_jsonl": _rex_box_jsonl,
    "rex_point_jsonl": _rex_point_jsonl,
    "rex_ocr_jsonl": _rex_ocr_jsonl,
    "screenspot_v2": _screenspot_v2,
    "screenspot_pro": _screenspot_pro,
    "refer_parquet": _refer_parquet,
    "odinw13_parquet": _odinw13_parquet,
    "refspatial": _refspatial,
}


def build_records(benchmark: Benchmark, source_dir: Path, image_root: Path) -> list[dict]:
    """One evaluator record per query, in source order.

    The fields are those of the manifests the evaluator was run with: the
    annotation row, plus its position, protocol and identity.
    ``selection_stratum`` only exists in the 850-query subset and is not
    needed for the full benchmark.
    """
    rows = BUILDERS[benchmark.builder](benchmark, source_dir, image_root)
    records = []
    for index, row in enumerate(rows):
        if row.get("dataset_name") != benchmark.dataset:
            raise ValueError(
                f"{benchmark.task} row {index} is {row.get('dataset_name')!r}, "
                f"expected {benchmark.dataset!r}"
            )
        record = dict(row)
        # Point and OCR queries carry their annotation row and query number;
        # other builders return exactly one query per annotation row.
        source_row = record.setdefault("source_row", index)
        query = record.pop("query", None)
        # Builders of sources without row numbers (REFER sentences, ODinW
        # images, RefSpatial questions) give the evaluator's sample id.
        sample_id = record.pop(
            "sample_id", f"{benchmark.protocol}:{benchmark.dataset}:{source_row:06d}"
        )
        if query is not None:
            sample_id += f":q{query:04d}"
        record.update(
            benchmark_dataset=benchmark.dataset,
            benchmark_family=benchmark.family,
            benchmark_protocol=benchmark.protocol,
            sample_id=sample_id,
            target_count=sum(len(boxes) for boxes in row["gt"].values()),
            image_file=str(image_root / row["image_path"]),
        )
        records.append(record)
    return records
