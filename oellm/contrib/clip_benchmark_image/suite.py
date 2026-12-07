"""CLIP_benchmark image contrib suite — plugin protocol implementation.

Evaluates OpenCLIP-family image-text dual encoders on the 41 public Hugging Face
WebDataset benchmarks of LAION-AI/CLIP_benchmark (zero-shot classification,
multi-label classification, and image-text retrieval).

Every dataset lives under ``clip-benchmark/wds_*`` on the Hugging Face Hub and
is pre-staged on the login node via ``hf_dataset_files`` so compute nodes run
fully offline with ``HF_HUB_OFFLINE=1``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from oellm.contrib.clip_benchmark_image.task import (
    CLIP_BENCHMARK_IMAGE_TASKS,
    CORE_TASK_NAMES,
    SUITE_NAME,
    TASK_NAME_PREFIX,
    ClipBenchmarkImageTaskSpec,
    get_task_spec,
)

logger = logging.getLogger(__name__)

CLUSTER_ENV_VARS: list[str] = []


def _task_entry(spec: ClipBenchmarkImageTaskSpec) -> dict:
    return {
        "task": spec.name,
        "hf_dataset_files": spec.hf_dataset_files,
    }


def _build_task_groups() -> dict:
    task_metrics = {t.name: t.primary_metric for t in CLIP_BENCHMARK_IMAGE_TASKS}
    by_name = {t.name: t for t in CLIP_BENCHMARK_IMAGE_TASKS}

    retrieval = [t for t in CLIP_BENCHMARK_IMAGE_TASKS if t.family == "retrieval"]
    imagenet = [t for t in CLIP_BENCHMARK_IMAGE_TASKS if t.family == "imagenet"]
    vtab = [t for t in CLIP_BENCHMARK_IMAGE_TASKS if t.family == "vtab"]
    core = [by_name[name] for name in CORE_TASK_NAMES]

    group_kwargs = {"suite": SUITE_NAME, "n_shots": [0]}

    return {
        "task_metrics": task_metrics,
        "task_groups": {
            "clip-benchmark-image": {
                **group_kwargs,
                "description": (
                    "All 41 CLIP_benchmark image WebDataset tasks (zero-shot "
                    "classification, ImageNet robustness, VTAB, and retrieval)."
                ),
                "tasks": [_task_entry(t) for t in CLIP_BENCHMARK_IMAGE_TASKS],
            },
            "clip-benchmark-image-core": {
                **group_kwargs,
                "description": (
                    "Compact 7-task CLIP_benchmark image suite (CIFAR-10/100, "
                    "Pets, Flowers, DTD, Flickr8k, ImageNetV2)."
                ),
                "tasks": [_task_entry(t) for t in core],
            },
            "clip-benchmark-image-retrieval": {
                **group_kwargs,
                "description": (
                    "CLIP_benchmark zero-shot image-text retrieval "
                    "(MSCOCO Captions, Flickr8k, Flickr30k)."
                ),
                "tasks": [_task_entry(t) for t in retrieval],
            },
            "clip-benchmark-image-imagenet": {
                **group_kwargs,
                "description": (
                    "CLIP_benchmark ImageNet and distribution-shift robustness "
                    "(ImageNet-1k, V2, Sketch, A, R, O, ObjectNet)."
                ),
                "tasks": [_task_entry(t) for t in imagenet],
            },
            "clip-benchmark-image-vtab": {
                **group_kwargs,
                "description": (
                    "CLIP_benchmark 20 VTAB zero-shot image classification tasks."
                ),
                "tasks": [_task_entry(t) for t in vtab],
            },
        },
    }


TASK_GROUPS: dict = _build_task_groups()


def detect_model_flags(model_path: str) -> str | None:
    from oellm.contrib.clip_benchmark_image.adapter import ClipBenchmarkImageAdapter

    return ClipBenchmarkImageAdapter(model_path).to_contrib_flags()


class _LimitedDataLoader:
    """Wrap a DataLoader to yield at most *limit* samples while exposing ``.dataset``."""

    def __init__(self, dataloader, limit: int) -> None:
        self._dataloader = dataloader
        self._limit = limit
        self.dataset = dataloader.dataset

    def __iter__(self):
        seen = 0
        for batch in self._dataloader:
            if seen >= self._limit:
                break
            images, targets = batch
            batch_len = len(images)
            remaining = self._limit - seen
            if batch_len > remaining:
                images = images[:remaining]
                targets = targets[:remaining]
                seen += remaining
                yield images, targets
                break
            seen += batch_len
            yield images, targets


def _sanitize_metrics(raw: dict) -> dict[str, float]:
    """Keep finite numeric metrics as plain Python floats."""
    cleaned: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, int | float):
            continue
        fv = float(v)
        if math.isfinite(fv):
            cleaned[k] = fv
    return cleaned


def _resolve_wds_dir(spec: ClipBenchmarkImageTaskSpec, env: dict[str, str]) -> str:
    from huggingface_hub import snapshot_download

    cache_dir = Path(env["HF_HOME"]) / "hub" if env.get("HF_HOME") else None
    return snapshot_download(
        repo_id=spec.hf_repo,
        repo_type="dataset",
        allow_patterns=spec.hf_dataset_files[0]["patterns"],
        cache_dir=cache_dir,
    )


def _read_limit(env: dict[str, str]) -> int | None:
    raw = env.get("LIMIT", "").strip()
    return int(raw) if raw else None


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate one CLIP_benchmark image task and write lmms-eval-compatible JSON."""
    import torch
    from clip_benchmark.datasets.builder import build_dataset
    from clip_benchmark.metrics import zeroshot_classification, zeroshot_retrieval
    from clip_benchmark.models import load_clip

    from oellm.contrib.clip_benchmark_image.adapter import ClipBenchmarkImageAdapter

    spec = get_task_spec(task)
    limit = _read_limit(env)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = int(env.get("CLIP_BENCHMARK_BATCH_SIZE", "64"))
    num_workers = int(env.get("CLIP_BENCHMARK_NUM_WORKERS", "4"))
    model_type = model_flags or env.get("CLIP_BENCHMARK_MODEL_TYPE", "open_clip")
    amp = env.get("CLIP_BENCHMARK_NO_AMP", "").strip().lower() not in ("1", "true", "yes")

    model_name, pretrained = ClipBenchmarkImageAdapter(
        model_path
    ).to_model_and_pretrained()
    logger.info(
        "Loading %s model=%r pretrained=%r on %s",
        model_type,
        model_name,
        pretrained,
        device,
    )
    model, transform, tokenizer = load_clip(
        model_type=model_type,
        model_name=model_name,
        pretrained=pretrained,
        cache_dir=env.get("CLIP_BENCHMARK_MODEL_CACHE_DIR") or None,
        device=device,
    )
    model.eval()

    data_dir = _resolve_wds_dir(spec, env)
    dataset = build_dataset(
        dataset_name=spec.wds_name,
        root=data_dir,
        transform=transform,
        split="test",
        download=False,
        language="en",
        task=spec.eval_task,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset.batched(batch_size),
        batch_size=None,
        shuffle=False,
        num_workers=num_workers,
    )
    if limit is not None:
        logger.warning(
            "%s running with LIMIT=%d — truncated scores are not comparable "
            "with full benchmark runs.",
            task,
            limit,
        )
        dataloader = _LimitedDataLoader(dataloader, limit)

    if spec.eval_task == "zeroshot_classification":
        raw_metrics = zeroshot_classification.evaluate(
            model,
            dataloader,
            tokenizer,
            dataset.classes,
            dataset.templates,
            device=device,
            amp=amp,
            verbose=False,
        )
    elif spec.eval_task == "zeroshot_retrieval":
        raw_metrics = zeroshot_retrieval.evaluate(
            model,
            dataloader,
            tokenizer,
            recall_k_list=[5],
            device=device,
            amp=amp,
        )
    else:
        raise ValueError(
            f"Unsupported CLIP_benchmark image eval_task: {spec.eval_task!r}"
        )

    metrics = _sanitize_metrics(raw_metrics)
    if spec.primary_metric not in metrics:
        raise RuntimeError(
            f"Expected primary metric {spec.primary_metric!r} missing from "
            f"CLIP_benchmark output for {task!r}: got {sorted(metrics)}"
        )

    payload = {
        "model_name_or_path": model_path,
        "results": {task: metrics},
        "configs": {task: {"num_fewshot": n_shot}},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Results written to %s", output_path)


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it was produced by this suite, otherwise return ``None``."""
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if not isinstance(task_name, str) or not task_name.startswith(TASK_NAME_PREFIX):
            continue
        if not isinstance(task_results, dict):
            continue
        model_id = data.get("model_name_or_path") or data.get("model_name") or "unknown"
        n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
        return model_id, task_name, int(n_shot), _sanitize_metrics(task_results)
    return None


__all__ = [
    "CLUSTER_ENV_VARS",
    "SUITE_NAME",
    "TASK_GROUPS",
    "detect_model_flags",
    "parse_results",
    "run",
]
