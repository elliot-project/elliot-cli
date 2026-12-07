"""CLIP_benchmark audio contrib suite — plugin protocol implementation.

Evaluates CLAP / CLAP2 audio-text dual encoders on MAEB (30 tasks), MSEB
(57 tasks), and HEAR (17 tasks) using LAION-AI/CLIP_benchmark and its single
public Hugging Face dataset ``laion/clap-benchmark``.

Every task pre-stages only its own ``<subset>/<split>/*.tar`` files into
``$HF_HOME/hub`` on the login node, so compute nodes run fully offline with
``HF_HUB_OFFLINE=1``.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from oellm.contrib.clip_benchmark_audio.task import (
    CLIP_BENCHMARK_AUDIO_TASKS,
    SMOKE_TASK_NAMES,
    SUITE_NAME,
    TASK_NAME_PREFIX,
    ClipBenchmarkAudioTaskSpec,
    get_task_spec,
)

logger = logging.getLogger(__name__)

CLUSTER_ENV_VARS: list[str] = []

# Non-score resource counters emitted by MSEB alongside actual metrics.
_MSEB_RESOURCE_KEYS = frozenset({"mean_encoding_size_bytes", "flops"})


def _task_entry(spec: ClipBenchmarkAudioTaskSpec) -> dict:
    return {
        "task": spec.name,
        "hf_dataset_files": spec.hf_dataset_files,
    }


def _build_task_groups() -> dict:
    task_metrics = {t.name: t.primary_metric for t in CLIP_BENCHMARK_AUDIO_TASKS}
    by_name = {t.name: t for t in CLIP_BENCHMARK_AUDIO_TASKS}

    maeb = [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "maeb"]
    mseb = [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "mseb"]
    hear = [t for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "hear"]
    smoke = [by_name[name] for name in SMOKE_TASK_NAMES]

    group_kwargs = {"suite": SUITE_NAME, "n_shots": [0]}

    return {
        "task_metrics": task_metrics,
        "task_groups": {
            "clip-benchmark-audio": {
                **group_kwargs,
                "description": (
                    "All 104 CLIP_benchmark audio embedding tasks "
                    "(MAEB + MSEB + HEAR) for CLAP / CLAP2 encoders."
                ),
                "tasks": [_task_entry(t) for t in CLIP_BENCHMARK_AUDIO_TASKS],
            },
            "clip-benchmark-maeb": {
                **group_kwargs,
                "description": "MAEB: 30 Massive Audio Embedding Benchmark tasks via MTEB.",
                "tasks": [_task_entry(t) for t in maeb],
            },
            "clip-benchmark-mseb": {
                **group_kwargs,
                "description": "MSEB: 57 English Massive Sound Embedding Benchmark tasks.",
                "tasks": [_task_entry(t) for t in mseb],
            },
            "clip-benchmark-hear": {
                **group_kwargs,
                "description": (
                    "HEAR: 17 Holistic Evaluation of Audio Representations tasks "
                    "via heareval."
                ),
                "tasks": [_task_entry(t) for t in hear],
            },
            "clip-benchmark-audio-smoke": {
                **group_kwargs,
                "description": (
                    "Fast 3-task audio smoke suite (1 MAEB, 1 MSEB, 1 HEAR task)."
                ),
                "tasks": [_task_entry(t) for t in smoke],
            },
        },
    }


TASK_GROUPS: dict = _build_task_groups()


def detect_model_flags(model_path: str) -> str | None:
    from oellm.contrib.clip_benchmark_audio.adapter import ClipBenchmarkAudioAdapter

    return ClipBenchmarkAudioAdapter(model_path).to_contrib_flags()


def _finite_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _sanitize_metrics(raw: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in raw.items():
        fv = _finite_float(v)
        if fv is not None:
            out[k] = fv
    return out


def extract_maeb_metrics(task_dir: Path, upstream_name: str) -> dict[str, float]:
    """Read MTEB's output JSON under *task_dir* and return flat numeric metrics."""
    matches = sorted(task_dir.glob(f"native_mteb_*/results/*/*/{upstream_name}.json"))
    if not matches:
        raise RuntimeError(
            f"MAEB result file for {upstream_name!r} not found under {task_dir}"
        )
    data = json.loads(matches[-1].read_text())
    scores = data.get("scores", {})
    entries = [entry for split_entries in scores.values() for entry in split_entries]
    if not entries:
        raise RuntimeError(f"MAEB result file {matches[-1]} contains no split scores")

    buckets: dict[str, list[float]] = {}
    for entry in entries:
        for k, v in entry.items():
            fv = _finite_float(v)
            if fv is not None:
                buckets.setdefault(k, []).append(fv)

    metrics = {k: sum(vals) / len(vals) for k, vals in buckets.items()}
    if "main_score" not in metrics:
        raise RuntimeError(
            f"MAEB result file {matches[-1]} is missing 'main_score': {sorted(metrics)}"
        )
    return metrics


def extract_mseb_metrics(task_dir: Path, upstream_name: str) -> dict[str, float]:
    """Read MSEB's ``<upstream_name>.jsonl`` under *task_dir* into flat metrics.

    The overall record (``sub_task_name`` without a ``:`` noise qualifier) supplies
    the canonical metric keys (e.g. ``mAP``, ``VMeasure``, ``MRR``, ``MAP``,
    ``GmeanF1``, ``Accuracy``, ``Corpus_Mean_CED``). Per-condition sub-tasks
    (e.g. ``:clean``, ``:traffic_noise``) record their headline score under
    ``<main_score>__<condition>``.
    """
    jsonl_path = task_dir / f"{upstream_name}.jsonl"
    if not jsonl_path.exists():
        raise RuntimeError(f"MSEB result file not found at {jsonl_path}")
    records = [
        json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()
    ]
    if not records:
        raise RuntimeError(f"MSEB result file {jsonl_path} is empty")

    overall = next(
        (r for r in records if ":" not in str(r.get("sub_task_name", ""))),
        records[0],
    )
    main_key = overall.get("task_metadata", {}).get("main_score")

    metrics: dict[str, float] = {}
    for score in overall.get("scores", []):
        mname = score.get("metric")
        if not mname or mname in _MSEB_RESOURCE_KEYS:
            continue
        fv = _finite_float(score.get("value"))
        if fv is not None:
            metrics[str(mname)] = fv

    for rec in records:
        sub = str(rec.get("sub_task_name", ""))
        if ":" not in sub or not main_key:
            continue
        cond = sub.split(":", 1)[1]
        for score in rec.get("scores", []):
            if score.get("metric") == main_key:
                fv = _finite_float(score.get("value"))
                if fv is not None:
                    metrics[f"{main_key}__{cond}"] = fv
                break

    if not metrics:
        raise RuntimeError(f"MSEB result file {jsonl_path} yielded no finite metrics")
    return metrics


def extract_hear_metrics(task_dir: Path) -> dict[str, float]:
    """Read heareval's ``test.predicted-scores.json`` under *task_dir*."""
    score_path = task_dir / "test.predicted-scores.json"
    if not score_path.exists():
        raise RuntimeError(f"HEAR score file not found at {score_path}")
    data = json.loads(score_path.read_text())

    fold_dicts = [
        v for k, v in sorted(data.items()) if k.startswith("fold") and isinstance(v, dict)
    ]
    if fold_dicts:
        buckets: dict[str, list[float]] = {}
        for fold in fold_dicts:
            for k, v in fold.items():
                if k in ("epoch", "time_in_min"):
                    continue
                fv = _finite_float(v)
                if fv is not None:
                    buckets.setdefault(k, []).append(fv)
        metrics = {k: sum(vals) / len(vals) for k, vals in buckets.items()}
    else:
        test_dict = data.get("test")
        if not isinstance(test_dict, dict):
            raise RuntimeError(
                f"HEAR score file {score_path} has neither fold* nor 'test' scores"
            )
        metrics = {
            k: fv
            for k, v in test_dict.items()
            if k not in ("epoch", "time_in_min") and (fv := _finite_float(v)) is not None
        }

    if "test_score" not in metrics:
        raise RuntimeError(
            f"HEAR score file {score_path} is missing 'test_score': {sorted(metrics)}"
        )
    return metrics


def _resolve_cache_root(env: dict[str, str]) -> Path:
    if env.get("CLIP_BENCHMARK_CACHE_DIR"):
        return Path(env["CLIP_BENCHMARK_CACHE_DIR"])
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]) / "clip_benchmark_audio"
    return Path(tempfile.gettempdir()) / "clip_benchmark_audio"


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate one CLIP_benchmark audio task and write lmms-eval-compatible JSON."""
    import torch
    from clip_benchmark import cli as cb_cli
    from clip_benchmark.models import load_clip

    from oellm.contrib.clip_benchmark_audio.adapter import ClipBenchmarkAudioAdapter

    spec = get_task_spec(task)
    limit = env.get("LIMIT", "").strip()
    if limit:
        logger.warning(
            "%s does not support per-sample LIMIT=%s (MAEB/MSEB/HEAR run inside "
            "external probe/retrieval evaluators) — running the full task.",
            task,
            limit,
        )

    adapter = ClipBenchmarkAudioAdapter(model_path)
    model_type = (
        model_flags
        or env.get("CLIP_BENCHMARK_AUDIO_MODEL_TYPE")
        or adapter.to_contrib_flags()
    )
    model_name, pretrained = adapter.to_model_and_pretrained()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = int(env.get("CLIP_BENCHMARK_AUDIO_BATCH_SIZE", "8"))
    num_workers = int(env.get("CLIP_BENCHMARK_AUDIO_NUM_WORKERS", "4"))
    seed = int(env.get("CLIP_BENCHMARK_AUDIO_SEED", "0"))

    torch.manual_seed(seed)
    logger.info(
        "Loading %s model=%r pretrained=%r on %s for %s",
        model_type,
        model_name,
        pretrained,
        device,
        spec.upstream_dataset,
    )
    model, transform, tokenizer = load_clip(
        model_type=model_type,
        model_name=model_name,
        pretrained=pretrained,
        cache_dir=env.get("CLIP_BENCHMARK_MODEL_CACHE_DIR") or None,
        device=device,
    )
    model.eval()

    module = import_module(f"clip_benchmark.datasets.{spec.subset}")
    split_name = (
        module.split(spec.upstream_name) if hasattr(module, "split") else spec.split
    )
    cache_root = _resolve_cache_root(env)
    dataset_root = (
        cb_cli.download_audio_split(spec.subset, split_name, cache_root)
        if hasattr(cb_cli, "download_audio_split")
        else cache_root
    )

    work_dir_override = env.get("CLIP_BENCHMARK_AUDIO_WORK_DIR", "").strip()
    if work_dir_override:
        task_dir = Path(work_dir_override) / f"{spec.subset}_{spec.upstream_name}"
        task_dir.mkdir(parents=True, exist_ok=True)
        metrics = _run_and_extract(
            module=module,
            spec=spec,
            model=model,
            transform=transform,
            tokenizer=tokenizer,
            model_name=model_name,
            pretrained=pretrained,
            model_type=model_type,
            dataset_root=dataset_root,
            task_dir=task_dir,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
        )
    else:
        with tempfile.TemporaryDirectory(prefix=f"clip_bench_{spec.subset}_") as tmp:
            task_dir = Path(tmp) / f"{spec.subset}_{spec.upstream_name}"
            task_dir.mkdir(parents=True, exist_ok=True)
            metrics = _run_and_extract(
                module=module,
                spec=spec,
                model=model,
                transform=transform,
                tokenizer=tokenizer,
                model_name=model_name,
                pretrained=pretrained,
                model_type=model_type,
                dataset_root=dataset_root,
                task_dir=task_dir,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                seed=seed,
            )

    if spec.primary_metric not in metrics:
        raise RuntimeError(
            f"Expected primary metric {spec.primary_metric!r} missing for {task!r}: "
            f"got {sorted(metrics)}"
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


def _run_and_extract(
    *,
    module,
    spec: ClipBenchmarkAudioTaskSpec,
    model,
    transform,
    tokenizer,
    model_name: str,
    pretrained: str,
    model_type: str,
    dataset_root: Path,
    task_dir: Path,
    device: str,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> dict[str, float]:
    args = SimpleNamespace(
        dataset=spec.upstream_dataset,
        dataset_root=str(dataset_root),
        output=str(task_dir),
        model=model_name,
        pretrained=pretrained,
        model_type=model_type,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        skip_existing=False,
        verbose=True,
    )
    module.run(args, model, transform, tokenizer)

    if spec.subset == "maeb":
        return extract_maeb_metrics(task_dir, spec.upstream_name)
    if spec.subset == "mseb":
        return extract_mseb_metrics(task_dir, spec.upstream_name)
    if spec.subset == "hear":
        return extract_hear_metrics(task_dir)
    raise ValueError(f"Unsupported audio subset: {spec.subset!r}")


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
    "extract_hear_metrics",
    "extract_maeb_metrics",
    "extract_mseb_metrics",
    "parse_results",
    "run",
]
