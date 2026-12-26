"""TerraScope-Bench contrib suite — plugin protocol implementation.

TerraScope-Bench (Shu et al., CVPR 2026) asks multiple-choice questions about
land-cover coverage, area, ranking, boundaries and distances in Sentinel-2
RGB patches. :func:`run` runs one inference subprocess per GPU with one of two
backends, chosen per model by
:class:`~elliot_eval.contrib.terrascope_bench.adapter.TerraScopeBenchModelAdapter`:

``terrascope``
    TerraScope checkpoints: TerraScope's own ``infer_terrascope_bench.py``,
    unchanged.
``vlm``
    Any other vision-language model: :mod:`elliot_eval.contrib.terrascope_bench.vlm`,
    the paper's protocol for its baselines (Appendix F.2).

Both write the same per-question records, which are scored with the logic of
TerraScope's ``eval_terrascope_bench.py``
(:mod:`elliot_eval.contrib.terrascope_bench.metrics`).

Cluster setup
-------------
``TERRASCOPE_DIR`` (required for the ``terrascope`` backend)
    Absolute path to the ``TerraScope/`` folder of a clone of
    https://github.com/shuyansy/Earth-Observation-VLMs, i.e. the folder that
    contains ``projects/terrascope/evaluation/infer_terrascope_bench.py``.

``GPUS_PER_NODE`` (clusters.yaml, default 1)
    Number of shards run in parallel, one GPU each.

Optional:

``TERRASCOPE_BENCH_PARQUET``
    Local copy of ``TerraScope_bench.parquet``; skips the Hugging Face cache.
``LIMIT``
    Set by ``--limit``: evaluate only the first N questions of the file.
``TERRASCOPE_BENCH_MAX_NEW_TOKENS``
    ``vlm`` backend only: the generation cap (default 4096).

Output format
-------------
A lmms-eval-compatible JSON at *output_path*::

    {
      "model_name_or_path": "sy1998/TerraScope",
      "results": {
        "terrascope_bench": {
          "avg_accuracy": 0.72, "accuracy": 0.73,
          "acc_CA": 0.73, "acc_AQ": 0.70, "acc_CR": 0.72,
          "acc_BRD": 0.80, "acc_DM": 0.66,
          "n_samples": 3549, "n_correct": 2600, ...
        }
      },
      "configs": {"terrascope_bench": {"num_fewshot": 0, "limit": null,
                                       "backend": "terrascope"}}
    }

next to ``<stem>.samples.jsonl`` (one scored record per question) and
``<stem>.logs/shard_<i>.log`` (output of each inference subprocess).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from elliot_eval.contrib.terrascope_bench.task import (
    HF_DATASET_FILE,
    HF_DATASET_REPO,
    HF_DATASET_REVISION,
    SUITE_NAME,
    TerraScopeBenchTask,
)

logger = logging.getLogger(__name__)

# TERRASCOPE_DIR is needed by the terrascope backend only, so run() checks it
# for TerraScope models instead of the dispatcher requiring it for every model.
CLUSTER_ENV_VARS: list[str] = []

TASK_GROUPS: dict = TerraScopeBenchTask.to_task_groups_dict()

_TASK = TerraScopeBenchTask()
PRIMARY_METRIC = _TASK.primary_metric

# Relative to TERRASCOPE_DIR.
INFERENCE_SCRIPT = (
    Path("projects") / "terrascope" / "evaluation" / "infer_terrascope_bench.py"
)

PARQUET_ENV_VAR = "TERRASCOPE_BENCH_PARQUET"
MAX_NEW_TOKENS_VAR = "TERRASCOPE_BENCH_MAX_NEW_TOKENS"

# Columns infer_terrascope_bench.py reads.
_REQUIRED_COLUMNS = ("image", "question", "candidates", "answer", "task_type")


@dataclass
class _Shard:
    index: int
    first_row: int  # position of the shard's first question in the benchmark file
    parquet: Path
    output_json: Path
    modules_cache: Path  # private HF_MODULES_CACHE, see _run_shards()
    questions: list[str] = field(default_factory=list)


def detect_model_flags(model_path: str) -> str | None:
    """Delegate to TerraScopeBenchModelAdapter.to_contrib_flags()."""
    from elliot_eval.contrib.terrascope_bench.adapter import TerraScopeBenchModelAdapter

    return TerraScopeBenchModelAdapter(model_path).to_contrib_flags()


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Run TerraScope-Bench for *model_path* and write the results to *output_path*.

    1. Pick the backend from *model_flags* (``terrascope`` or ``vlm``).
    2. Resolve the benchmark parquet (``TERRASCOPE_BENCH_PARQUET`` or the HF
       cache) and keep its first ``LIMIT`` rows.
    3. Split those rows into ``GPUS_PER_NODE`` contiguous shards and run the
       backend's inference on each, one GPU per shard.
    4. Check that every question came back, in order, then score the records
       with :func:`elliot_eval.contrib.terrascope_bench.metrics.aggregate`.

    Raises ``RuntimeError`` for an unknown backend, a failed shard, missing
    or misaligned records, or a run in which every response is empty.
    """
    from elliot_eval.contrib.terrascope_bench.adapter import (
        TERRASCOPE_MODEL_TYPE,
        VLM_MODEL_TYPE,
        unknown_backend_message,
    )
    from elliot_eval.contrib.terrascope_bench.metrics import aggregate

    if task != _TASK.name:
        raise ValueError(f"Unknown task {task!r}. Expected {_TASK.name!r}.")
    backend = model_flags or detect_model_flags(model_path)

    max_new_tokens = None
    if backend == TERRASCOPE_MODEL_TYPE:
        terrascope_dir, script = _inference_script(env)
        command = _terrascope_command(script, model_path)
        cwd: Path | None = terrascope_dir
    elif backend == VLM_MODEL_TYPE:
        max_new_tokens = _read_max_new_tokens(env)
        command = _vlm_command(model_path, max_new_tokens)
        cwd = None
    else:
        raise RuntimeError(unknown_backend_message(model_path, model_flags))

    limit = _read_limit(env)
    num_gpus = _read_num_gpus(env)
    parquet = _resolve_parquet(env)
    output_path = Path(output_path)
    log_dir = output_path.with_name(output_path.stem + ".logs")

    with tempfile.TemporaryDirectory(prefix="terrascope_bench_") as tmp_dir:
        shards = _write_shards(parquet, Path(tmp_dir), num_gpus, limit)
        _run_shards(
            command=command,
            cwd=cwd,
            shards=shards,
            env=env,
            log_dir=log_dir,
        )
        expected_samples = sum(len(s.questions) for s in shards)
        records = _collect_records(shards)
    if len(records) != expected_samples:
        raise RuntimeError(
            f"Merged {len(records)} records for {expected_samples} questions. "
            "Refusing to report metrics over a subset of the benchmark."
        )

    _check_responses(records, log_dir)
    metrics = aggregate(records)
    if max_new_tokens is not None:
        metrics["max_new_tokens"] = max_new_tokens
        metrics["n_hit_token_limit"] = sum(
            bool(r.get("hit_token_limit")) for r in records
        )
        if metrics["n_hit_token_limit"]:
            logger.warning(
                "%d/%d replies were cut off at %s=%d before finishing; they are "
                "scored as they are",
                metrics["n_hit_token_limit"],
                len(records),
                MAX_NEW_TOKENS_VAR,
                max_new_tokens,
            )
    logger.info(
        "TerraScope-Bench %s (%s backend): avg_accuracy=%.4f accuracy=%.4f over %d questions",
        model_path,
        backend,
        metrics["avg_accuracy"],
        metrics["accuracy"],
        metrics["n_samples"],
    )

    _write_samples(output_path.with_name(output_path.stem + ".samples.jsonl"), records)
    result_json = {
        "model_name_or_path": model_path,
        "results": {task: metrics},
        "configs": {task: {"num_fewshot": n_shot, "limit": limit, "backend": backend}},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result_json, f, indent=2)
    logger.info("Results written to %s", output_path)


def _terrascope_command(script: Path, model_path: str) -> Callable[[_Shard], list[str]]:
    """TerraScope's own infer_terrascope_bench.py on one shard."""

    def command(shard: _Shard) -> list[str]:
        return [
            sys.executable,
            str(script),
            "--model-path",
            model_path,
            "--benchmark-parquet",
            str(shard.parquet),
            "--output-json",
            str(shard.output_json),
            "--filter-task-type",
            "None",
            "--device",
            "cuda:0",
        ]

    return command


def _vlm_command(model_path: str, max_new_tokens: int) -> Callable[[_Shard], list[str]]:
    """The vlm backend (elliot_eval.contrib.terrascope_bench.vlm) on one shard."""

    def command(shard: _Shard) -> list[str]:
        return [
            sys.executable,
            "-m",
            "elliot_eval.contrib.terrascope_bench.vlm",
            "--model-path",
            model_path,
            "--benchmark-parquet",
            str(shard.parquet),
            "--output-json",
            str(shard.output_json),
            "--max-new-tokens",
            str(max_new_tokens),
        ]

    return command


def _inference_script(env: dict[str, str]) -> tuple[Path, Path]:
    raw = env.get("TERRASCOPE_DIR", "").strip()
    if not raw:
        raise RuntimeError(
            "TerraScope checkpoints need TERRASCOPE_DIR, set to the TerraScope/ "
            "folder of a clone of "
            "https://github.com/shuyansy/Earth-Observation-VLMs. Add it to "
            "clusters.yaml for this cluster."
        )
    terrascope_dir = Path(raw).expanduser()
    script = terrascope_dir / INFERENCE_SCRIPT
    if not script.is_file():
        raise FileNotFoundError(
            f"TerraScope inference script not found: {script}\n"
            f"Check that TERRASCOPE_DIR={raw!r} points at the TerraScope/ folder "
            "of an Earth-Observation-VLMs clone."
        )
    return terrascope_dir, script


def _read_limit(env: dict[str, str]) -> int | None:
    raw = env.get("LIMIT", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"LIMIT must be an integer, got {raw!r}") from None
    return value if value > 0 else None


def _read_max_new_tokens(env: dict[str, str]) -> int:
    from elliot_eval.contrib.terrascope_bench.vlm import DEFAULT_MAX_NEW_TOKENS

    raw = env.get(MAX_NEW_TOKENS_VAR, "").strip()
    if not raw:
        return DEFAULT_MAX_NEW_TOKENS
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(
            f"{MAX_NEW_TOKENS_VAR} must be an integer, got {raw!r}"
        ) from None
    if value < 1:
        raise ValueError(f"{MAX_NEW_TOKENS_VAR} must be >= 1, got {value}")
    return value


def _read_num_gpus(env: dict[str, str]) -> int:
    raw = str(env.get("GPUS_PER_NODE", "1")).strip() or "1"
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"GPUS_PER_NODE must be an integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"GPUS_PER_NODE must be >= 1, got {value}")
    return value


def _resolve_parquet(env: dict[str, str]) -> Path:
    """The benchmark file: ``TERRASCOPE_BENCH_PARQUET`` if set, else the HF cache.

    The login node pre-downloads the pinned revision (``hf_dataset_files``),
    so on an offline compute node this is a cache lookup.
    """
    override = env.get(PARQUET_ENV_VAR, "").strip()
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{PARQUET_ENV_VAR}={override!r} is not a file.")
        return path

    from huggingface_hub import hf_hub_download

    hf_home = env.get("HF_HOME", "").strip()
    return Path(
        hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=HF_DATASET_FILE,
            repo_type="dataset",
            revision=HF_DATASET_REVISION,
            cache_dir=str(Path(hf_home) / "hub") if hf_home else None,
        )
    )


def _write_shards(
    parquet: Path, out_dir: Path, num_shards: int, limit: int | None
) -> list[_Shard]:
    """Write the first *limit* rows of *parquet* as contiguous shard files.

    Contiguous shards keep the benchmark's row order when their outputs are
    concatenated. Never more shards than rows: a shard without rows would
    still load the model onto a GPU for nothing.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(parquet)
    missing = [c for c in _REQUIRED_COLUMNS if c not in table.column_names]
    if missing:
        raise ValueError(f"{parquet} lacks the column(s) {missing} that inference reads.")
    if limit is not None:
        table = table.slice(0, limit)
    total = table.num_rows
    if total == 0:
        raise RuntimeError(f"{parquet} has no rows to evaluate.")

    num_shards = min(num_shards, total)
    questions = table.column("question").to_pylist()
    base, extra = divmod(total, num_shards)
    shards: list[_Shard] = []
    start = 0
    for idx in range(num_shards):
        size = base + (1 if idx < extra else 0)
        shard_dir = out_dir / f"shard_{idx}"
        shard_dir.mkdir()
        shard = _Shard(
            index=idx,
            first_row=start,
            parquet=shard_dir / "bench.parquet",
            output_json=shard_dir / "results.json",
            modules_cache=shard_dir / "hf_modules",
            questions=questions[start : start + size],
        )
        pq.write_table(table.slice(start, size), shard.parquet)
        shards.append(shard)
        start += size
    logger.info(
        "TerraScope-Bench: %d questions from %s in %d shard(s) of %s",
        total,
        parquet,
        num_shards,
        [len(s.questions) for s in shards],
    )
    return shards


def _gpu_devices(env: dict[str, str], count: int) -> list[str]:
    """One CUDA device per shard, taken from the job's CUDA_VISIBLE_DEVICES."""
    raw = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        devices = [d.strip() for d in raw.split(",") if d.strip()]
    else:
        devices = [str(i) for i in range(count)]
    if len(devices) < count:
        raise RuntimeError(
            f"{count} inference shards need {count} GPUs, but "
            f"CUDA_VISIBLE_DEVICES={raw!r} exposes {len(devices)}. Lower GPUS_PER_NODE."
        )
    return devices[:count]


def _run_shards(
    *,
    command: Callable[[_Shard], list[str]],
    cwd: Path | None,
    shards: list[_Shard],
    env: dict[str, str],
    log_dir: Path,
) -> None:
    """Run *command* on every shard in parallel and wait for all.

    Each shard sees one GPU (``CUDA_VISIBLE_DEVICES``) and gets its own
    ``HF_MODULES_CACHE``: transformers copies the checkpoint's remote code
    into that directory without a lock, so shards loading the model at the
    same time could otherwise import a half-written file.
    """
    devices = _gpu_devices(env, len(shards))
    log_dir.mkdir(parents=True, exist_ok=True)

    running: list[tuple[_Shard, subprocess.Popen, IO[str], Path]] = []
    try:
        for shard, device in zip(shards, devices, strict=True):
            running.append(
                _start_shard(
                    command=command,
                    cwd=cwd,
                    shard=shard,
                    device=device,
                    env=env,
                    log_dir=log_dir,
                    num_shards=len(shards),
                )
            )
    except BaseException:
        for _, proc, log_file, _ in running:
            proc.kill()
            proc.wait()
            log_file.close()
        raise

    # Wait for ALL shards before raising: raising on the first failure would
    # leave sibling GPU processes writing into a directory being deleted.
    failed = []
    for shard, proc, log_file, log_path in running:
        code = proc.wait()
        log_file.close()
        if code != 0:
            failed.append((shard.index, code, log_path))
            logger.error(
                "Shard %d exited with code %d; last lines of %s:\n%s",
                shard.index,
                code,
                log_path,
                _tail(log_path),
            )
    if failed:
        raise RuntimeError(
            "TerraScope-Bench inference shard(s) failed: "
            + ", ".join(
                f"shard {idx} exited with code {code} (log: {path})"
                for idx, code, path in failed
            )
        )


def _start_shard(
    *,
    command: Callable[[_Shard], list[str]],
    cwd: Path | None,
    shard: _Shard,
    device: str,
    env: dict[str, str],
    log_dir: Path,
    num_shards: int,
) -> tuple[_Shard, subprocess.Popen, IO[str], Path]:
    """Launch the inference command on one shard, with its output in a log file."""
    shard_env = dict(env)
    shard_env["CUDA_VISIBLE_DEVICES"] = device
    shard_env["HF_MODULES_CACHE"] = str(shard.modules_cache)
    cmd = command(shard)
    log_path = log_dir / f"shard_{shard.index}.log"
    logger.info(
        "Starting shard %d/%d on GPU %s (%d questions, log %s): %s",
        shard.index + 1,
        num_shards,
        device,
        len(shard.questions),
        log_path,
        " ".join(cmd),
    )
    log_file = open(log_path, "w")  # closed by _run_shards() once the process ends
    try:
        proc = subprocess.Popen(
            cmd,
            env=shard_env,
            cwd=str(cwd) if cwd is not None else None,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    except BaseException:
        log_file.close()
        raise
    return shard, proc, log_file, log_path


def _tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(log unavailable)"


def _collect_records(shards: list[_Shard]) -> list[dict]:
    """Concatenate the shards' per-question records in benchmark order.

    ``infer_terrascope_bench.py`` silently skips a row whose image cannot be
    decoded, so every shard must return exactly one record per input question,
    in input order — otherwise the metrics would cover a subset of the
    benchmark without saying so.
    """
    records: list[dict] = []
    for shard in shards:
        if not shard.output_json.is_file():
            raise RuntimeError(
                f"Shard {shard.index} wrote no output file {shard.output_json}. "
                "The inference script may have failed silently."
            )
        with open(shard.output_json) as f:
            data = json.load(f)
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise RuntimeError(
                f"Shard {shard.index} output {shard.output_json} has no 'results' list."
            )
        if len(rows) != len(shard.questions):
            raise RuntimeError(
                f"Shard {shard.index} returned {len(rows)} records for "
                f"{len(shard.questions)} questions (the inference script skips rows "
                "whose image it cannot decode). Refusing to report metrics over a "
                "subset of the benchmark."
            )
        for offset, (record, question) in enumerate(
            zip(rows, shard.questions, strict=True)
        ):
            if not isinstance(record, dict) or record.get("question") != question:
                raise RuntimeError(
                    f"Shard {shard.index} record {offset} does not belong to question "
                    f"{shard.first_row + offset} of the benchmark file. Refusing to "
                    "score misaligned output."
                )
            records.append({"row": shard.first_row + offset, **record})
    return records


def _check_responses(records: list[dict], log_dir: Path) -> None:
    """Fail when inference failed on every question instead of reporting 0.

    Both backends store an empty response when the model call raises (e.g.
    CUDA out of memory).
    Isolated empty responses count as wrong answers, as in the original
    evaluation; a run with no response at all is a failed run, not a score.
    """
    from elliot_eval.contrib.terrascope_bench.metrics import is_empty_response

    empty = sum(is_empty_response(r) for r in records)
    if empty == len(records):
        raise RuntimeError(
            f"All {len(records)} responses are empty: the model call failed on every "
            f"question. See the inference logs in {log_dir}."
        )
    if empty:
        logger.warning(
            "%d/%d responses are empty (the model call raised; see %s). They count "
            "as wrong answers, as in TerraScope's own evaluation.",
            empty,
            len(records),
            log_dir,
        )


def _write_samples(path: Path, records: list[dict]) -> None:
    """Per-question records with the verdict, for audits and score comparisons."""
    from elliot_eval.contrib.terrascope_bench.metrics import is_correct, task_label

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            row = {
                **record,
                "task": task_label(str(record.get("task_type", ""))),
                "correct": is_correct(record),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("Per-question records written to %s", path)


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it is this suite's output, else return ``None``.

    Detection: a ``results`` key that starts with ``"terrascope_"`` and holds
    the primary metric ``avg_accuracy``.
    """
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if not isinstance(task_name, str) or not task_name.startswith("terrascope_"):
            continue
        if not isinstance(task_results, dict) or PRIMARY_METRIC not in task_results:
            continue
        model_id = data.get("model_name_or_path") or data.get("model_name") or "unknown"
        configs = data.get("configs")
        task_config = configs.get(task_name) if isinstance(configs, dict) else None
        n_shot = task_config.get("num_fewshot") if isinstance(task_config, dict) else 0
        metrics = {
            key: float(value)
            for key, value in task_results.items()
            if isinstance(value, int | float) and not isinstance(value, bool)
        }
        return model_id, task_name, int(n_shot or 0), metrics
    return None


__all__ = [
    "CLUSTER_ENV_VARS",
    "SUITE_NAME",
    "TASK_GROUPS",
    "detect_model_flags",
    "parse_results",
    "run",
]
