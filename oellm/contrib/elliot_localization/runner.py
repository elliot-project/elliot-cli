"""Inference: the evaluator's own ``run.py`` loop, driven from elliot-cli.

Nothing here generates or parses text itself. ``run_inference`` writes the
records and the adapter config to disk and calls the vendored
``run.run()`` exactly as ``orchestration/run_shard.sh`` does, so prompts,
batching, token-cap retries, per-sample error records, resume and the
prediction schema are the evaluator's. vLLM and transformers come from the
venv passed with ``--venv-path``; this suite does not install them.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# The defaults of orchestration/vllm_benchmark.sbatch and run_shard.sh, which
# produced the published numbers: BATCH_SIZE=64, MAX_NEW_TOKENS=4096 and no
# token-cap retry (run_shard.sh never passes --retry-max-new-tokens).
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_RETRY_MAX_NEW_TOKENS = 0


def _positive_int(env: dict[str, str], name: str, default: int, minimum: int = 1) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def read_settings(env: dict[str, str]) -> dict:
    """Generation settings, overridable per job through environment variables."""
    return {
        "batch_size": _positive_int(env, "ELLIOT_LOC_BATCH_SIZE", DEFAULT_BATCH_SIZE),
        "max_new_tokens": _positive_int(
            env, "ELLIOT_LOC_MAX_NEW_TOKENS", DEFAULT_MAX_NEW_TOKENS
        ),
        "retry_max_new_tokens": _positive_int(
            env, "ELLIOT_LOC_RETRY_MAX_NEW_TOKENS", DEFAULT_RETRY_MAX_NEW_TOKENS, 0
        ),
        # elliot-cli's --limit; 0 means every sample, as in run.py.
        "limit": _positive_int(env, "LIMIT", 0, 0),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_inference(
    *,
    records: list[dict],
    adapter: str,
    adapter_config: dict,
    prompt_family: str,
    settings: dict,
    workdir: Path,
) -> list[dict]:
    """Run the evaluator over *records*; return predictions in record order.

    *workdir* keeps the frozen inputs and the predictions. Rerunning with the
    same inputs and settings resumes from the predictions already written;
    different settings are refused by run.py's metadata check.
    """
    from oellm.contrib.elliot_localization._vendor import run as evaluator_run

    workdir.mkdir(parents=True, exist_ok=True)
    manifest = workdir / "manifest.jsonl"
    config = workdir / "adapter_config.json"
    predictions = workdir / "predictions.jsonl"
    _write_jsonl(manifest, records)
    config.write_text(json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8")

    args = argparse.Namespace(
        manifest=manifest,
        output=predictions,
        adapter=adapter,
        adapter_config=config,
        prompt_family=prompt_family,
        batch_size=settings["batch_size"],
        max_new_tokens=settings["max_new_tokens"],
        retry_max_new_tokens=settings["retry_max_new_tokens"],
        shard_index=0,
        num_shards=1,
        limit=settings["limit"],
        fail_fast=False,
        expected_manifest_sha256=None,
        expected_group_count=None,
    )
    summary = evaluator_run.run(args)
    logger.info("Inference summary: %s", summary)
    return merge(
        records[: settings["limit"]] if settings["limit"] else records, predictions
    )


def merge(expected_records: list[dict], predictions: Path) -> list[dict]:
    """``evaluator/merge.py`` for one shard: exact coverage, manifest order."""
    expected = [row["sample_id"] for row in expected_records]
    by_id: dict[str, dict] = {}
    for row in _read_jsonl(predictions):
        sample_id = row["sample_id"]
        if sample_id in by_id:
            raise ValueError(f"duplicate sample ID in predictions: {sample_id}")
        by_id[sample_id] = row
    missing = [sample_id for sample_id in expected if sample_id not in by_id]
    extra = sorted(set(by_id) - set(expected))
    if missing or extra:
        raise ValueError(f"coverage mismatch: {len(missing)} missing, {len(extra)} extra")
    adapters = {row["adapter"] for row in by_id.values()}
    if len(adapters) != 1:
        raise ValueError(f"predictions use different adapters: {sorted(adapters)}")
    return [by_id[sample_id] for sample_id in expected]
