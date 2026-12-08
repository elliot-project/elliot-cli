"""Locate the evaluation data and turn annotations into evaluator records.

elliot-cli downloads the annotation file and the image tarball on the login
node (``hf_dataset_files`` in ``task.py``). On the compute node this module
resolves them from the HF cache, extracts the tarball once into
``$HF_HOME/elliot_localization/<revision>/`` and builds one record per query.

``ELLIOT_LOC_EVALDATA_DIR`` may instead point at an existing, already
extracted EvalData directory (the layout ``download_evaldata.sh`` creates);
nothing is then downloaded or extracted.
"""

from __future__ import annotations

import json
import logging
import tarfile
from pathlib import Path

from oellm.contrib.elliot_localization.benchmarks import (
    EVALDATA_REPO,
    EVALDATA_REVISION,
    Benchmark,
)

logger = logging.getLogger(__name__)


def _hub_cache(env: dict[str, str]) -> Path | None:
    return Path(env["HF_HOME"]) / "hub" if env.get("HF_HOME") else None


def resolve_evaldata(benchmark: Benchmark, env: dict[str, str]) -> tuple[Path, Path]:
    """Return ``(annotations_file, image_root)`` for *benchmark*."""
    local = env.get("ELLIOT_LOC_EVALDATA_DIR", "").strip()
    if local:
        root = Path(local)
        annotations = root / benchmark.annotations
        if not annotations.is_file():
            raise FileNotFoundError(
                f"ELLIOT_LOC_EVALDATA_DIR={local!r} has no {benchmark.annotations}"
            )
        return annotations, root

    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=EVALDATA_REPO,
            repo_type="dataset",
            revision=EVALDATA_REVISION,
            allow_patterns=[benchmark.annotations, benchmark.images],
            cache_dir=_hub_cache(env),
        )
    )
    annotations = snapshot / benchmark.annotations
    tarball = snapshot / benchmark.images
    for path in (annotations, tarball):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing from the HF cache. Schedule through "
                "`oellm-eval schedule` so the login node downloads it first."
            )
    if not env.get("HF_HOME"):
        raise RuntimeError("HF_HOME must be set to extract the evaluation images")
    image_root = Path(env["HF_HOME"]) / "elliot_localization" / EVALDATA_REVISION[:12]
    extract_once(tarball, image_root)
    return annotations, image_root


def extract_once(tarball: Path, dest: Path) -> None:
    """Extract *tarball* into *dest* unless an earlier job already did.

    Several array tasks can reach this at the same time, so extraction holds an
    exclusive lock and the stamp file is written only after it succeeded.
    """
    import fcntl

    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / f".extracted_{tarball.name}"
    if stamp.exists():
        return
    with open(dest / ".extract.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stamp.exists():
            return
        logger.info("Extracting %s into %s (first use only)", tarball.name, dest)
        with tarfile.open(tarball) as archive:
            archive.extractall(dest, filter="data")
        stamp.touch()


def build_records(
    benchmark: Benchmark, annotations: Path, image_root: Path
) -> list[dict]:
    """One evaluator record per annotation row, in file order.

    The fields are those of the manifests the evaluator was run with
    (``manifests/benchmark_850_v4.jsonl``): the annotation row unchanged, plus
    its position, protocol and identity. ``selection_stratum`` only exists in
    the 850-query subset and is not needed for the full benchmark.
    """
    records = []
    with annotations.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for index, row in enumerate(rows):
        if row.get("dataset_name") != benchmark.dataset:
            raise ValueError(
                f"{annotations.name} row {index} is {row.get('dataset_name')!r}, "
                f"expected {benchmark.dataset!r}"
            )
        record = dict(row)
        record.update(
            source_row=index,
            benchmark_dataset=benchmark.dataset,
            benchmark_family=benchmark.family,
            benchmark_protocol=benchmark.protocol,
            sample_id=f"{benchmark.protocol}:{benchmark.dataset}:{index:06d}",
            target_count=sum(len(boxes) for boxes in row["gt"].values()),
            image_file=str(image_root / row["image_path"]),
        )
        records.append(record)
    return records
