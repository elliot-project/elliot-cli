"""CLIP_benchmark audio contrib suite (MAEB, MSEB, HEAR via clip_benchmark CLI)."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from elliot_eval.contrib.clip_benchmark_audio.adapter import ClipBenchmarkAudioAdapter
from elliot_eval.contrib.clip_benchmark_audio.task import (
    AUX_HF_MODELS,
    CLIP_BENCHMARK_AUDIO_TASKS,
    SMOKE_TASK_NAMES,
    SUITE_NAME,
    TASK_NAME_PREFIX,
    AudioTaskSpec,
    get_task_spec,
)
from elliot_eval.contrib.clip_benchmark_image.suite import (
    finite_metrics,
    parse_prefixed_results,
    write_result_json,
)

logger = logging.getLogger(__name__)
CLUSTER_ENV_VARS: list[str] = []
_MSEB_RESOURCE_KEYS = frozenset({"mean_encoding_size_bytes", "flops"})
_HEAR_SKIP_KEYS = frozenset({"epoch", "time_in_min"})


def _entry(spec: AudioTaskSpec) -> dict:
    return {
        "task": spec.name,
        "hf_dataset_files": spec.hf_dataset_files,
        "hf_models": list(AUX_HF_MODELS),
    }


def _build_task_groups() -> dict:
    by_name = {t.name: t for t in CLIP_BENCHMARK_AUDIO_TASKS}
    g = {"suite": SUITE_NAME, "n_shots": [0]}
    return {
        "task_metrics": {t.name: t.primary_metric for t in CLIP_BENCHMARK_AUDIO_TASKS},
        "task_groups": {
            "audio-clip-benchmark": {
                **g,
                "description": "All 104 CLIP_benchmark audio tasks (MAEB + MSEB + HEAR).",
                "tasks": [_entry(t) for t in CLIP_BENCHMARK_AUDIO_TASKS],
            },
            "audio-clip-benchmark-maeb": {
                **g,
                "description": "MAEB: 30 audio embedding tasks via MTEB.",
                "tasks": [
                    _entry(t) for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "maeb"
                ],
            },
            "audio-clip-benchmark-mseb": {
                **g,
                "description": "MSEB: 57 English sound embedding tasks.",
                "tasks": [
                    _entry(t) for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "mseb"
                ],
            },
            "audio-clip-benchmark-hear": {
                **g,
                "description": "HEAR: 17 audio representation tasks via heareval.",
                "tasks": [
                    _entry(t) for t in CLIP_BENCHMARK_AUDIO_TASKS if t.subset == "hear"
                ],
            },
            "audio-clip-benchmark-smoke": {
                **g,
                "description": "Fast 3-task audio smoke suite (1 MAEB, 1 MSEB, 1 HEAR).",
                "tasks": [_entry(by_name[n]) for n in SMOKE_TASK_NAMES],
            },
        },
    }


TASK_GROUPS: dict = _build_task_groups()


def detect_model_flags(model_path: str) -> str | None:
    return ClipBenchmarkAudioAdapter(model_path).to_contrib_flags()


def _mean_dicts(
    dicts: list[dict], skip: frozenset[str] = frozenset()
) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for d in dicts:
        for k, v in finite_metrics(d).items():
            if k not in skip:
                buckets.setdefault(k, []).append(v)
    return {k: sum(vs) / len(vs) for k, vs in buckets.items()}


def extract_maeb_metrics(task_dir: Path, upstream_name: str) -> dict[str, float]:
    matches = sorted(task_dir.glob(f"native_mteb_*/results/*/*/{upstream_name}.json"))
    assert matches, f"MAEB result for {upstream_name!r} not found under {task_dir}"
    scores = json.loads(matches[-1].read_text())["scores"]
    entries = [e for split in scores.values() for e in split]
    assert entries, f"Empty MAEB scores in {matches[-1]}"
    metrics = _mean_dicts(entries)
    assert "main_score" in metrics, f"Missing 'main_score' in {matches[-1]}"
    return metrics


def extract_mseb_metrics(task_dir: Path, upstream_name: str) -> dict[str, float]:
    jsonl_path = task_dir / f"{upstream_name}.jsonl"
    assert jsonl_path.is_file(), f"MSEB result not found: {jsonl_path}"
    records = [
        json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()
    ]
    assert records, f"Empty MSEB result: {jsonl_path}"

    overall_list = [r for r in records if ":" not in str(r["sub_task_name"])]
    assert len(overall_list) == 1, f"Expected 1 overall MSEB record in {jsonl_path}"
    overall = overall_list[0]
    main_key = overall["task_metadata"]["main_score"]

    metrics = finite_metrics(
        {
            s["metric"]: s["value"]
            for s in overall["scores"]
            if s["metric"] not in _MSEB_RESOURCE_KEYS
        }
    )
    for rec in records:
        sub = str(rec["sub_task_name"])
        if ":" in sub:
            cond = sub.split(":", 1)[1]
            for s in rec["scores"]:
                if s["metric"] == main_key:
                    metrics.update(finite_metrics({f"{main_key}__{cond}": s["value"]}))
                    break
    assert main_key in metrics, f"Missing {main_key!r} in {jsonl_path}"
    return metrics


def extract_hear_metrics(task_dir: Path) -> dict[str, float]:
    score_path = task_dir / "test.predicted-scores.json"
    assert score_path.is_file(), f"HEAR score file not found: {score_path}"
    data = json.loads(score_path.read_text())
    folds = [
        v for k, v in sorted(data.items()) if k.startswith("fold") and isinstance(v, dict)
    ]
    splits = folds if folds else [data["test"]]
    metrics = _mean_dicts(splits, skip=_HEAR_SKIP_KEYS)
    assert "test_score" in metrics, f"Missing 'test_score' in {score_path}"
    return metrics


def _resolve_clip_benchmark_bin(env: dict[str, str]) -> str:
    if explicit := env.get("CLIP_BENCHMARK_BIN", "").strip():
        assert Path(explicit).is_file(), f"CLIP_BENCHMARK_BIN not found: {explicit!r}"
        return explicit
    sibling = Path(sys.executable).with_name("clip_benchmark")
    found = (
        str(sibling)
        if sibling.is_file()
        else shutil.which("clip_benchmark", path=env.get("PATH"))
    )
    assert found, (
        "clip_benchmark not found: install via uv tool or set CLIP_BENCHMARK_BIN"
    )
    return found


def _build_eval_cmd(
    *,
    cli_bin: str,
    spec: AudioTaskSpec,
    model_type: str,
    model_name: str,
    pretrained: str,
    cache_root: Path,
    task_dir: Path,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 0,
) -> list[str]:
    cmd = [
        cli_bin,
        "eval",
        "--model_type",
        model_type,
        "--model",
        model_name,
        "--dataset",
        spec.upstream_dataset,
        "--dataset_root",
        str(cache_root),
        "--batch_size",
        str(batch_size),
        "--num_workers",
        str(num_workers),
        "--seed",
        str(seed),
        "--output",
        f"{task_dir}.json",
    ]
    if pretrained:
        cmd += ["--pretrained", pretrained]
    return cmd


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    spec = get_task_spec(task)
    if limit := env.get("LIMIT", "").strip():
        logger.warning(
            "%s ignores LIMIT=%s (external evaluator runs full split).", task, limit
        )

    adapter = ClipBenchmarkAudioAdapter(model_path)
    model_type = model_flags or adapter.to_contrib_flags()
    model_name, pretrained = adapter.to_model_and_pretrained()
    cache_root = Path(
        env.get("CLIP_BENCHMARK_CACHE_DIR")
        or (
            Path(env["HF_HOME"]) / "clip_benchmark_audio"
            if env.get("HF_HOME")
            else Path(tempfile.gettempdir()) / "clip_benchmark_audio"
        )
    )

    with tempfile.TemporaryDirectory(prefix=f"clip_bench_{spec.subset}_") as tmp:
        task_dir = Path(tmp) / f"{spec.subset}_{spec.upstream_name}"
        cmd = _build_eval_cmd(
            cli_bin=_resolve_clip_benchmark_bin(env),
            spec=spec,
            model_type=model_type,
            model_name=model_name,
            pretrained=pretrained,
            cache_root=cache_root,
            task_dir=task_dir,
            batch_size=int(env.get("CLIP_BENCHMARK_AUDIO_BATCH_SIZE", "8")),
            num_workers=int(env.get("CLIP_BENCHMARK_AUDIO_NUM_WORKERS", "4")),
            seed=int(env.get("CLIP_BENCHMARK_AUDIO_SEED", "0")),
        )
        logger.info("CLIP_benchmark audio cmd: %s", " ".join(cmd))
        completed = subprocess.run(cmd, env=env, check=False)
        assert completed.returncode == 0, (
            f"clip_benchmark exited {completed.returncode} for {task!r}"
        )
        extractors = {
            "maeb": lambda: extract_maeb_metrics(task_dir, spec.upstream_name),
            "mseb": lambda: extract_mseb_metrics(task_dir, spec.upstream_name),
            "hear": lambda: extract_hear_metrics(task_dir),
        }
        metrics = extractors[spec.subset]()

    assert spec.primary_metric in metrics, (
        f"Primary metric {spec.primary_metric!r} missing for {task!r}"
    )
    write_result_json(output_path, model_path, task, n_shot, metrics)


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    return parse_prefixed_results(data, TASK_NAME_PREFIX)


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
