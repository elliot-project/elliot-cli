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
    if benchmark.images is None:
        return snapshot, snapshot
    if not env.get("HF_HOME"):
        raise RuntimeError("HF_HOME must be set to extract the evaluation images")
    image_root = Path(env["HF_HOME"]) / "elliot_localization" / benchmark.revision[:12]
    extract_once(snapshot / benchmark.images, image_root)
    return snapshot, image_root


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


# ---------------------------------------------------------------- row builders
# Each returns the annotation rows in source order; build_records adds the
# fields every record carries.


def _rex_box_jsonl(benchmark: Benchmark, source_dir: Path) -> list[dict]:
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


def _rex_point_jsonl(benchmark: Benchmark, source_dir: Path) -> list[dict]:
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


def _rex_ocr_jsonl(benchmark: Benchmark, source_dir: Path) -> list[dict]:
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


def _screenspot_v2(benchmark: Benchmark, source_dir: Path) -> list[dict]:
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


def _screenspot_pro(benchmark: Benchmark, source_dir: Path) -> list[dict]:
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


BUILDERS = {
    "rex_box_jsonl": _rex_box_jsonl,
    "rex_point_jsonl": _rex_point_jsonl,
    "rex_ocr_jsonl": _rex_ocr_jsonl,
    "screenspot_v2": _screenspot_v2,
    "screenspot_pro": _screenspot_pro,
}


def build_records(benchmark: Benchmark, source_dir: Path, image_root: Path) -> list[dict]:
    """One evaluator record per query, in source order.

    The fields are those of the manifests the evaluator was run with: the
    annotation row, plus its position, protocol and identity.
    ``selection_stratum`` only exists in the 850-query subset and is not
    needed for the full benchmark.
    """
    rows = BUILDERS[benchmark.builder](benchmark, source_dir)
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
        sample_id = f"{benchmark.protocol}:{benchmark.dataset}:{source_row:06d}"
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
