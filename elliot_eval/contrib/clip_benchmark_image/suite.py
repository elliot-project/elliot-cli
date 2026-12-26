"""CLIP_benchmark image contrib suite (41 HF WebDataset benchmarks)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from elliot_eval.contrib.clip_benchmark_image.adapter import ClipBenchmarkImageAdapter
from elliot_eval.contrib.clip_benchmark_image.task import (
    CLIP_BENCHMARK_IMAGE_TASKS,
    CORE_TASK_NAMES,
    SUITE_NAME,
    TASK_NAME_PREFIX,
    ImageTaskSpec,
    get_task_spec,
)

logger = logging.getLogger(__name__)
CLUSTER_ENV_VARS: list[str] = []


def finite_metrics(raw: dict) -> dict[str, float]:
    return {
        k: float(v)
        for k, v in raw.items()
        if not isinstance(v, bool)
        and isinstance(v, int | float)
        and math.isfinite(float(v))
    }


def write_result_json(
    output_path: Path,
    model_path: str,
    task: str,
    n_shot: int,
    metrics: dict[str, float],
    *,
    limit: int | None = None,
) -> None:
    payload: dict = {
        "model_name_or_path": model_path,
        "results": {task: metrics},
        "configs": {task: {"num_fewshot": n_shot}},
    }
    if limit is not None:
        payload["config"] = {"limit": limit}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))


def parse_prefixed_results(
    data: dict, prefix: str
) -> tuple[str, str, int, dict[str, float]] | None:
    results = data.get("results")
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if (
            isinstance(task_name, str)
            and task_name.startswith(prefix)
            and isinstance(task_results, dict)
        ):
            assert "model_name_or_path" in data, f"Missing model_name_or_path in {data!r}"
            n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
            return (
                data["model_name_or_path"],
                task_name,
                int(n_shot),
                finite_metrics(task_results),
            )
    return None


def _entry(spec: ImageTaskSpec) -> dict:
    return {"task": spec.name, "hf_dataset_files": spec.hf_dataset_files}


def _build_task_groups() -> dict:
    by_name = {t.name: t for t in CLIP_BENCHMARK_IMAGE_TASKS}
    g = {"suite": SUITE_NAME, "n_shots": [0]}
    return {
        "task_metrics": {t.name: t.primary_metric for t in CLIP_BENCHMARK_IMAGE_TASKS},
        "task_groups": {
            "image-clip-benchmark": {
                **g,
                "description": "All 41 CLIP_benchmark image WebDataset tasks.",
                "tasks": [_entry(t) for t in CLIP_BENCHMARK_IMAGE_TASKS],
            },
            "image-clip-benchmark-core": {
                **g,
                "description": "7 fast CLIP_benchmark image tasks (CIFAR-10/100, Pets, Flowers, DTD, Flickr8k, ImageNetV2).",
                "tasks": [_entry(by_name[n]) for n in CORE_TASK_NAMES],
            },
            "image-clip-benchmark-retrieval": {
                **g,
                "description": "CLIP_benchmark image-text retrieval (MSCOCO, Flickr8k, Flickr30k).",
                "tasks": [
                    _entry(t)
                    for t in CLIP_BENCHMARK_IMAGE_TASKS
                    if t.family == "retrieval"
                ],
            },
            "image-clip-benchmark-imagenet": {
                **g,
                "description": "CLIP_benchmark ImageNet + robustness (1k, V2, Sketch, A, R, O, ObjectNet).",
                "tasks": [
                    _entry(t)
                    for t in CLIP_BENCHMARK_IMAGE_TASKS
                    if t.family == "imagenet"
                ],
            },
            "image-clip-benchmark-vtab": {
                **g,
                "description": "CLIP_benchmark 20 VTAB classification tasks.",
                "tasks": [
                    _entry(t) for t in CLIP_BENCHMARK_IMAGE_TASKS if t.family == "vtab"
                ],
            },
        },
    }


TASK_GROUPS: dict = _build_task_groups()


def detect_model_flags(model_path: str) -> str | None:
    return ClipBenchmarkImageAdapter(model_path).to_contrib_flags()


class _LimitedDataLoader:
    """Truncates a batched DataLoader to *limit* samples while preserving ``.dataset``."""

    def __init__(self, dataloader, limit: int) -> None:
        assert limit > 0, f"limit must be positive, got {limit}"
        self._dataloader = dataloader
        self._limit = limit
        self.dataset = dataloader.dataset

    def __iter__(self):
        seen = 0
        for images, targets in self._dataloader:
            if seen >= self._limit:
                break
            rem = self._limit - seen
            if len(images) > rem:
                yield images[:rem], targets[:rem]
                break
            seen += len(images)
            yield images, targets


def _resolve_wds_dir(spec: ImageTaskSpec, env: dict[str, str]) -> str:
    from huggingface_hub import snapshot_download

    cache_dir = Path(env["HF_HOME"]) / "hub" if env.get("HF_HOME") else None
    return snapshot_download(
        repo_id=spec.hf_repo,
        repo_type="dataset",
        allow_patterns=spec.hf_dataset_files[0]["patterns"],
        cache_dir=cache_dir,
    )


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    import torch
    from clip_benchmark.datasets.builder import build_dataset
    from clip_benchmark.metrics import zeroshot_classification, zeroshot_retrieval
    from clip_benchmark.models import load_clip

    spec = get_task_spec(task)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name, pretrained = ClipBenchmarkImageAdapter(
        model_path
    ).to_model_and_pretrained()

    model, transform, tokenizer = load_clip(
        model_type=model_flags or "open_clip",
        model_name=model_name,
        pretrained=pretrained,
        cache_dir=None,
        device=device,
    )
    model.eval()

    dataset = build_dataset(
        dataset_name=spec.wds_name,
        root=_resolve_wds_dir(spec, env),
        transform=transform,
        split="test",
        download=False,
        language="en",
        task=spec.eval_task,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset.batched(int(env.get("CLIP_BENCHMARK_BATCH_SIZE", "64"))),
        batch_size=None,
        shuffle=False,
        num_workers=int(env.get("CLIP_BENCHMARK_NUM_WORKERS", "4")),
    )
    limit: int | None = None
    if raw_limit := env.get("LIMIT", "").strip():
        limit = int(raw_limit)
        logger.warning(
            "%s running with LIMIT=%d (not comparable with full runs).", task, limit
        )
        dataloader = _LimitedDataLoader(dataloader, limit)

    assert spec.eval_task in ("zeroshot_classification", "zeroshot_retrieval")
    if spec.eval_task == "zeroshot_classification":
        raw_metrics = zeroshot_classification.evaluate(
            model,
            dataloader,
            tokenizer,
            dataset.classes,
            dataset.templates,
            device=device,
            amp=True,
            verbose=False,
        )
    else:
        raw_metrics = zeroshot_retrieval.evaluate(
            model,
            dataloader,
            tokenizer,
            recall_k_list=[5],
            device=device,
            amp=True,
        )

    metrics = finite_metrics(raw_metrics)
    assert spec.primary_metric in metrics, (
        f"Primary metric {spec.primary_metric!r} missing for {task!r}: {sorted(metrics)}"
    )
    write_result_json(output_path, model_path, task, n_shot, metrics, limit=limit)


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    return parse_prefixed_results(data, TASK_NAME_PREFIX)


__all__ = [
    "CLUSTER_ENV_VARS",
    "SUITE_NAME",
    "TASK_GROUPS",
    "detect_model_flags",
    "finite_metrics",
    "parse_prefixed_results",
    "parse_results",
    "run",
    "write_result_json",
]
