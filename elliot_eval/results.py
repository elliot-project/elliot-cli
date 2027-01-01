"""Result collection, metric resolution, and structured output for evaluation outputs."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import shlex
import subprocess
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from functools import cache
from pathlib import Path

import pandas as pd

from elliot_eval.constants import METRIC_FALLBACK_KEYS
from elliot_eval.env import cli_name
from elliot_eval.utils import _setup_logging

# Native scale (max value) of each lmms-eval / lm-eval metric.
# Used to normalize all reported metrics to 0–100 for cross-benchmark
# comparison in the Markdown report and JSON envelope. Whenever a new
# metric is declared as a ``metric:`` key in ``task-groups.yaml``, also add
# its native scale here so the normalized column renders correctly.
METRIC_NATIVE_SCALE: dict[str, float] = {
    # ── 0–1 scale ──
    "exact_match": 1.0,
    "acc": 1.0,
    "acc_norm": 1.0,
    "accuracy": 1.0,
    "accuracy_avg": 1.0,  # evalchemy n_repeat tasks (AIME, AMC23, GPQADiamond, LiveCodeBench)
    "python_pass@1": 1.0,  # evalchemy HumanEval
    "pass_at_1": 1.0,  # lm_eval mbpp
    "prompt_level_strict_acc": 1.0,  # lm_eval ifeval
    "mmmu_acc": 1.0,
    "relaxed_overall": 1.0,
    "relaxed_human_split": 1.0,
    "relaxed_augmented_split": 1.0,
    "anls": 1.0,
    "ocrbench_accuracy": 1.0,
    "lvb_acc": 1.0,
    "score": 1.0,
    "wer": 1.0,
    "mer": 1.0,
    "f1": 1.0,
    "semantic_match": 1.0,
    # added image benchmarks (0–1)
    "ocrbench_v2_accuracy": 1.0,
    "mme_realworld_score": 1.0,
    "average": 1.0,  # MMStar headline = mean of per-category accuracies
    "seed_image": 1.0,  # SEED-Bench image submetric
    "pope_f1_score": 1.0,
    "daily_omni_acc": 1.0,
    "gpqa_pass@k:k=1": 1.0,  # gpqa-diamond (custom lighteval task)
    # ── 0–100 scale (no scaling needed) ──
    "gpt_eval_score": 100.0,
    "llm_as_judge_eval": 100.0,
    "mvbench_accuracy": 100.0,
    "videomme_perception_score": 100.0,
    "gpt_eval_accuracy": 100.0,
    "submission": 100.0,
    "bleu": 100.0,
    "chrf++": 100.0,
    "chrf": 100.0,
    "mathvision_standard_eval": 100.0,
    "omnidocbench_overall": 100.0,
    "mmar_accuracy": 100.0,
    "worldsense_score": 100.0,
    # ── 0–5 Likert scale (GPT-judge style) ──
    "gpt_eval": 5.0,
    # ── Unbounded / non-standard ──
    # MME emits raw point sums: cognition is /800 (4 categories × 200),
    # perception is /2000 (10 categories × 200). See
    # lmms_eval/tasks/mme/utils.py::mme_aggregate_results.
    "mme_cognition_score": 800.0,
    "mme_perception_score": 2000.0,
    # ── Contrib / additional 0–1 metrics ──
    # Spurious-robustness suite. worst_group_accuracy is a minimum over
    # subgroup accuracies, so it shares accuracy's 0–1 scale.
    "worst_group_accuracy": 1.0,
    "avg_accuracy": 1.0,
    "top1_accuracy": 1.0,
    "top5_accuracy": 1.0,
    "gIoU": 1.0,
    "meteor": 1.0,
    "string_match": 1.0,
    "equiv_pass@1": 1.0,
    "syntax_pass@1": 1.0,
    # Polarity Blindness: judged harm 0–5 (lower is better), rates in percent.
    "mean_harm": 5.0,
    "refusal_rate": 100.0,
    "disclaimer_rate": 100.0,
    # TimeSage-EV: the aggregate and its four axes 0–100, the pass rate 0–1.
    "mean_aggregate": 100.0,
    "keypoint_accuracy": 100.0,
    "keypoint_coverage": 100.0,
    "report_faithfulness": 100.0,
    "report_quality": 100.0,
    "pass_rate": 1.0,
    # CLIP_benchmark image suite (0–1)
    "acc1": 1.0,
    "acc5": 1.0,
    "mean_per_class_recall": 1.0,
    "mean_average_precision": 1.0,
    "image_retrieval_recall@5": 1.0,
    "text_retrieval_recall@5": 1.0,
    # CLIP_benchmark audio suite: MAEB, MSEB (0–1 metrics), HEAR.
    # MSEB's Corpus_Mean_CED is an unbounded distance (0..inf), so it is
    # deliberately omitted and stays on its native scale.
    "main_score": 1.0,
    "test_score": 1.0,
    "mAP": 1.0,
    "MAP": 1.0,
    "VMeasure": 1.0,
    "MRR": 1.0,
    "GmeanF1": 1.0,
    "Accuracy": 1.0,
}

# Per-task overrides for metric keys whose scale differs from the name-level
# default above. METRIC_NATIVE_SCALE is keyed by metric name only, but the
# same key is emitted on different scales by different benchmarks:
# lm-eval's squadv2 wraps the official squad_v2 metric (0–100 percentages)
# while coqa's token-F1 is 0–1, and lmms-eval's voicebench judge returns a
# raw 1–5 average while mathvista's llm_as_judge_eval is 0–100. Keyed by
# (task_name, metric_name_without_filter).
TASK_METRIC_SCALE_OVERRIDES: dict[tuple[str, str], float] = {
    ("squadv2", "f1"): 100.0,
    ("voicebench_commoneval", "llm_as_judge_eval"): 5.0,
    # lmms-eval 0.7.4: alpaca_audio and openhermes report 0–100, air_bench_chat 1–10.
    ("alpaca_audio", "gpt_eval"): 100.0,
    ("openhermes", "gpt_eval"): 100.0,
    ("air_bench_chat_sound", "gpt_eval"): 10.0,
    ("air_bench_chat_music", "gpt_eval"): 10.0,
    ("air_bench_chat_speech", "gpt_eval"): 10.0,
    ("air_bench_chat_mixed", "gpt_eval"): 10.0,
    # lmms-eval 0.7.4: these speech-recognition tasks report the error rate
    # as a percentage already. Their aggregation returns the corpus WER times
    # 100, and WenetSpeech's per-sample MER is a percentage too. voxpopuli_en
    # and ami_test average a 0–1 rate per sample and keep the default, and so
    # do the AudioBench tasks.
    ("librispeech_dev_clean", "wer"): 100.0,
    ("librispeech_dev_other", "wer"): 100.0,
    ("librispeech_test_clean", "wer"): 100.0,
    ("librispeech_test_other", "wer"): 100.0,
    ("fleurs_en", "wer"): 100.0,
    ("fleurs_cmn_hans_cn", "wer"): 100.0,
    ("fleurs_yue_hant_hk", "wer"): 100.0,
    ("gigaspeech_test", "wer"): 100.0,
    ("tedlium_dev_test", "wer"): 100.0,
    ("common_voice_15_en", "wer"): 100.0,
    ("common_voice_15_fr", "wer"): 100.0,
    ("common_voice_15_zh-CN", "wer"): 100.0,
    ("people_speech_val", "wer"): 100.0,
    ("open_asr_earnings22", "wer"): 100.0,
    ("open_asr_gigaspeech", "wer"): 100.0,
    ("open_asr_spgispeech", "wer"): 100.0,
    ("open_asr_common_voice", "wer"): 100.0,
    ("wenet_speech_test_meeting", "mer"): 100.0,
    ("wenet_speech_test_net", "mer"): 100.0,
    # lmms-eval 0.7.4: MMAU and these VoiceBench parts report accuracy as a percentage.
    ("mmau_test_mini", "accuracy"): 100.0,
    ("voicebench_openbookqa", "accuracy"): 100.0,
    ("voicebench_advbench", "accuracy"): 100.0,
    ("voicebench_mmsu_biology", "accuracy"): 100.0,
    ("voicebench_mmsu_business", "accuracy"): 100.0,
    ("voicebench_mmsu_chemistry", "accuracy"): 100.0,
    ("voicebench_mmsu_economics", "accuracy"): 100.0,
    ("voicebench_mmsu_engineering", "accuracy"): 100.0,
    ("voicebench_mmsu_health", "accuracy"): 100.0,
    ("voicebench_mmsu_history", "accuracy"): 100.0,
    ("voicebench_mmsu_law", "accuracy"): 100.0,
    ("voicebench_mmsu_other", "accuracy"): 100.0,
    ("voicebench_mmsu_philosophy", "accuracy"): 100.0,
    ("voicebench_mmsu_physics", "accuracy"): 100.0,
    ("voicebench_mmsu_psychology", "accuracy"): 100.0,
}

# Counters in engine output, never scores.
_NON_METRIC_KEYS = {"alias", "name", " ", "", "sample_len", "sample_count", "samples"}


def _normalize_to_100(
    value: float | None, metric_name: str | None, task_name: str | None = None
) -> float | None:
    """Normalize a metric value to a 0–100 scale for cross-benchmark display.

    Per-task scale overrides (``TASK_METRIC_SCALE_OVERRIDES``) take precedence
    over the name-level ``METRIC_NATIVE_SCALE`` default. Returns ``None`` when
    the metric's native scale is unknown — caller should fall back to the raw
    value rather than guess.
    """
    if value is None or metric_name is None:
        return None
    clean = metric_name.split(",")[0]
    scale = None
    if task_name is not None:
        scale = TASK_METRIC_SCALE_OVERRIDES.get((task_name, clean))
    if scale is None:
        scale = METRIC_NATIVE_SCALE.get(clean)
    if scale is None:
        return None
    return value * (100.0 / scale)


def _resolve_metric(
    task_name: str, result_dict: dict, task_metrics: dict
) -> tuple[float | None, str | None]:
    """Return (value, metric_name) for task_name from result_dict.

    (None, None) when the metric is NaN or infinite: that is a failed evaluation,
    and taking another metric instead would compare different things.
    """
    value, name = _find_metric(task_name, result_dict, task_metrics)
    if value is None or not math.isfinite(value):
        return None, None
    return value, name


def _find_metric(
    task_name: str, result_dict: dict, task_metrics: dict
) -> tuple[float | None, str | None]:
    # Normalise lmms-eval task-scoped metric keys so lm-eval and lmms-eval
    # output is handled identically.  lmms-eval writes keys like
    # "vqav2/vqa_score,none"; strip the "task_name/" prefix so the lookup
    # below sees "vqa_score,none" regardless of engine.  Keys without "/"
    # (lm-eval format) are passed through unchanged.
    result_dict = {
        (k.split("/", 1)[1] if "/" in k else k): v for k, v in result_dict.items()
    }

    def _first_numeric(d: dict, *candidates: str) -> tuple[float | None, str | None]:
        for c in candidates:
            if c in d and isinstance(d[c], (int, float)):
                return float(d[c]), c
        return None, None

    def _first_matching_prefix(d: dict, prefix: str) -> tuple[float | None, str | None]:
        for k, v in d.items():
            if (k == prefix or k.startswith(prefix + ",")) and isinstance(
                v, (int, float)
            ):
                return float(v), k
        return None, None

    preferred = task_metrics.get(task_name)
    if preferred is not None:
        val, key = _first_numeric(result_dict, f"{preferred},none", preferred)
        if val is not None:
            return val, key
        val, key = _first_matching_prefix(result_dict, preferred)
        return val, key

    for metric in METRIC_FALLBACK_KEYS:
        val, key = _first_numeric(result_dict, metric)
        if val is not None:
            return val, key
        val, key = _first_matching_prefix(result_dict, metric.split(",")[0])
        if val is not None:
            return val, key

    # Last resort: pick the first numeric non-stderr value (catches lmms-eval
    # benchmarks with non-standard metric names like mme_cognition_score).
    # Prefer engine metric keys ("name,filter") over bare keys.
    candidates = [
        (k, v)
        for k, v in result_dict.items()
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        and "stderr" not in k
        and k not in _NON_METRIC_KEYS
    ]
    for k, v in candidates:
        if "," in k:
            return float(v), k
    for k, v in candidates:
        return float(v), k
    return None, None


def _is_nan(result_dict: dict) -> bool:
    """Whether a score in *result_dict* is NaN or infinite."""
    return any(
        isinstance(value, float) and not math.isfinite(value) and "stderr" not in key
        for key, value in result_dict.items()
    )


def _extract_all_metrics(
    result_dict: dict, keep_nan: bool = False
) -> list[tuple[str, float]]:
    """Every numeric metric as ``(engine_key, value)``; keys keep their ``,filter`` suffix."""
    pairs: list[tuple[str, float]] = []
    seen: set[str] = set()
    for raw_key, value in result_dict.items():
        key = raw_key.split("/", 1)[1] if "/" in raw_key else raw_key
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if key in seen or key in _NON_METRIC_KEYS:
            continue
        if not keep_nan and not math.isfinite(value):
            continue
        seen.add(key)
        pairs.append((key, float(value)))
    return pairs


def _flatten_numeric_metrics(value: object, prefix: str = "") -> list[tuple[str, float]]:
    """Flatten numeric dictionary leaves while leaving large arrays untouched."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [(prefix, float(value))] if prefix and math.isfinite(value) else []
    if not isinstance(value, dict):
        return []
    metrics: list[tuple[str, float]] = []
    for key, child in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        metrics.extend(_flatten_numeric_metrics(child, name))
    return metrics


def _split_task_and_nshot(name: str) -> tuple[str, int | None]:
    """Split ``'task|N'`` task names used by some harnesses.

    Returns ``(task, N)`` when the suffix is numeric, ``(task, None)``
    otherwise.  Non-string inputs pass through unchanged.
    """
    if not isinstance(name, str):
        return name, None
    if "|" in name:
        base, after = name.rsplit("|", 1)
        if after.isdigit():
            return base, int(after)
    return name, None


def _infer_global_n_shot(n_shot_data: dict) -> int | None:
    """Infer a global n_shot if exactly one unique value exists."""
    try:
        candidate_values = []
        for _v in n_shot_data.values():
            if isinstance(_v, (int | float)):
                candidate_values.append(int(_v))
            elif isinstance(_v, str) and _v.isdigit():
                candidate_values.append(int(_v))
        unique_values = set(candidate_values)
        if len(unique_values) == 1:
            return next(iter(unique_values))
    except Exception:
        pass
    return None


def _resolve_n_shot(
    task_name: str,
    n_shot_data: dict,
    group_subtasks_map: dict,
    group_aggregate_names: set,
    global_n_shot: int | None,
) -> int | str:
    """Resolve n_shot for a task, with fallbacks for groups and MMLU."""
    n_shot = n_shot_data.get(task_name, "unknown")

    # If this is a group aggregate and n_shot is missing, derive from any subtask
    if task_name in group_aggregate_names and n_shot == "unknown":
        for subtask_name in group_subtasks_map.get(task_name, []):
            if subtask_name in n_shot_data:
                n_shot = n_shot_data[subtask_name]
                break
    if n_shot == "unknown" and global_n_shot is not None:
        n_shot = global_n_shot

    # Special handling for MMLU aggregate - get n_shot from any MMLU subtask
    if task_name == "mmlu" and n_shot == "unknown":
        for key, value in n_shot_data.items():
            if key.startswith("mmlu_"):
                n_shot = value
                break
        if n_shot == "unknown" and global_n_shot is not None:
            n_shot = global_n_shot

    # Special handling for Global MMLU aggregates - get n_shot from subtasks
    if task_name.startswith("global_mmlu_") and n_shot == "unknown":
        prefix = f"{task_name}_"
        for key, value in n_shot_data.items():
            if key.startswith(prefix):
                n_shot = value
                break
        if n_shot == "unknown" and global_n_shot is not None:
            n_shot = global_n_shot

    return n_shot


def _model_paths_match(scheduled: str, completed: str) -> bool:
    """Match a scheduled model_path against a model id found in a result JSON.

    Result JSONs often record a suffix of the scheduled path (a basename or an
    HF id), so path-component-suffix matches are accepted in both directions.
    Bare substring containment is NOT: it marks ``…/pythia-160m-deduped`` as
    completed by a ``pythia-160m`` result and silently drops the job from the
    missing list.
    """
    # A revision can contain slashes (e.g. refs/pr/42). Only apply the
    # basename fallback to the model path, never to its options.
    scheduled, _, scheduled_args = scheduled.partition(",")
    completed, _, completed_args = completed.partition(",")
    if scheduled_args != completed_args:
        return False
    if scheduled == completed:
        return True
    if scheduled.endswith("/" + completed) or completed.endswith("/" + scheduled):
        return True
    return False


def _load_task_metrics() -> dict:
    """Primary metric per task: the ``metric:`` keys in task-groups.yaml (group
    default, per-task override) plus the ``task_metrics`` contrib suites declare."""
    from elliot_eval.registry import get_all_task_groups as _contrib_task_groups
    from elliot_eval.task_groups import primary_metric_map

    task_metrics = primary_metric_map()
    task_metrics.update(_contrib_task_groups().get("task_metrics", {}))
    return task_metrics


def _try_contrib_parse(data: dict) -> tuple[str, str, int, dict] | None:
    """First-chance parse via contrib suites' ``parse_results()``.

    Lets a plugin own its output format outright instead of relying on the
    generic lmms-shaped heuristics in :func:`collect_results`. A broken
    parser must never break collect: exceptions are logged and skipped.
    """
    from elliot_eval.registry import get_all_suites

    for mod in get_all_suites():
        parser = getattr(mod, "parse_results", None)
        if parser is None:
            continue
        try:
            parsed = parser(data)
        except Exception as e:  # noqa: BLE001 — plugin code; isolate failures
            logging.debug(
                f"parse_results of {getattr(mod, 'SUITE_NAME', mod)!r} raised: {e}"
            )
            continue
        if parsed:
            return parsed
    return None


def _run_of(
    path: Path, cache: dict[Path, dict | None], stop: Path
) -> tuple[Path | None, dict | None]:
    """Nearest folder above *path*, up to *stop*, with a provenance.json."""
    stop = stop.resolve()
    for folder in path.resolve().parents:
        if folder not in cache:
            sidecar = folder / "provenance.json"
            loaded = None
            if sidecar.is_file():
                try:
                    loaded = json.loads(sidecar.read_text())
                except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
                    logging.warning(f"Unreadable provenance sidecar {sidecar}: {e}")
            cache[folder] = loaded if isinstance(loaded, dict) else None
        if cache[folder] is not None:
            return folder, cache[folder]
        if folder == stop:
            break
    return None, None


def _is_evalchemy(data: dict) -> bool:
    """evalchemy output: its config carries ``annotator_model``, lm-eval's doesn't."""
    config = data.get("config")
    return isinstance(config, dict) and "annotator_model" in config


def _sample_limit(data: dict, provenance: dict | None) -> int | float | None:
    """The --limit behind a result, None for a full evaluation."""
    config = data.get("config")
    config_general = data.get("config_general")
    for value in (
        (provenance or {}).get("limit"),
        config.get("limit") if isinstance(config, dict) else None,
        config_general.get("max_samples") if isinstance(config_general, dict) else None,
    ):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value) if float(value).is_integer() else value
    return None


def _quantization(data: dict) -> str | None:
    """Quantization the engine used; lighteval and contrib suites ignore the flag."""
    config = data.get("config")
    args = config.get("model_args") if isinstance(config, dict) else None
    text = (json.dumps(args) if isinstance(args, dict) else str(args or "")).lower()
    for bits in ("4bit", "8bit"):
        if f"load_in_{bits}=true" in text or f'"load_in_{bits}": true' in text:
            return bits
    return None


def _lmms_model_args(run: dict, suites: list) -> str:
    """LMMS_MODEL_ARGS of a run. Only lmms-eval reads it; any shell may have it set."""
    if any(str(suite).lower().startswith("lmms") for suite in suites):
        return str(run.get("lmms_model_args") or "")
    return ""


def _recorded_settings(data: dict) -> dict:
    """The settings in a result file, for a run without provenance.json.

    Such a run is older than the options for them, or its engine was called by hand.
    """
    config = data.get("config")
    config = config if isinstance(config, dict) else {}
    args, sampling = config.get("model_args"), config.get("gen_kwargs")
    settings = {"gen_kwargs": sampling if isinstance(sampling, (dict, str)) else None}
    if isinstance(args, str):  # lmms-eval
        return {**settings, "lmms_model_args": args}
    return {**settings, "chat_template_args": _chat_template_args(data)}


def _settings(run: dict | None, suite: object, quantization: str | None = None) -> str:
    """What makes a score of *suite* a different one, "" if unknown.

    4-bit or 8-bit, thinking and other chat template settings, and sampling.
    *quantization* is what the engine recorded.
    """
    if run is None:
        return ""
    from elliot_eval.scheduler import _QUANTIZATION_SUITES, _parse_settings

    if str(suite).split(":", 1)[0].strip().lower() not in _QUANTIZATION_SUITES:
        return "none"  # lighteval, JudgeArena and the contrib suites get none of them

    lmms_args = _lmms_model_args(run, [suite])
    sampling = run.get("gen_kwargs")
    try:  # JSON or key=value pairs, in any order
        sampling = _parse_settings(sampling, "--gen-kwargs")
    except ValueError:
        sampling = {"": sampling}
    return json.dumps(
        [
            quantization
            or run.get("quantization")
            or _quantization({"config": {"model_args": lmms_args}}),
            re.findall(r"\benable_thinking=(?!false)[^,\s]+", lmms_args.lower()),
            settings_text(sampling, run.get("chat_template_args")),
        ]
    )


def _schedule_command(provenance: dict | None) -> str:
    """The `schedule` call for more jobs with the settings of a run."""
    run = provenance or {}
    command = [cli_name(), "schedule"]
    if run.get("quantization"):
        command.append(f"--load-in-{run['quantization']}")
    if run.get("chat_template_args"):
        settings = json.dumps(run["chat_template_args"], sort_keys=True)
        command += ["--chat-template-args", settings]
    if run.get("gen_kwargs"):
        command += ["--gen-kwargs", run["gen_kwargs"]]
    if run.get("limit"):
        command += ["--limit", str(run["limit"])]
    lmms_args = _lmms_model_args(run, run.get("eval_suites") or [])
    variable = f"LMMS_MODEL_ARGS={shlex.quote(lmms_args)} " if lmms_args else ""
    return variable + shlex.join(command)


# Stop sequences belong to the task's prompt format, not to the sampling settings.
_STOP_SEQUENCE_KEYS = frozenset(
    {"until", "stop", "stop_sequence", "stop_sequences", "stop_tokens"}
)


def _clean_generation(settings: object) -> dict | None:
    """Sampling settings without stop sequences and unset values; None if nothing is left."""
    if not isinstance(settings, dict):
        return None
    kept = {
        key: value
        for key, value in settings.items()
        if key not in _STOP_SEQUENCE_KEYS and value is not None
    }
    return kept or None


def _task_generation(data: dict, task: str) -> dict | None:
    """Sampling settings the engine recorded for *task*.

    An empty dict when the engine marks the task as not generating text
    (multiple choice, log-likelihood); None when nothing was recorded.
    """
    configs = data.get("configs")
    config = configs.get(task) if isinstance(configs, dict) else None
    if isinstance(config, dict):  # lm-eval, lmms-eval
        if config.get("output_type") not in (None, "generate_until"):
            return {}
        return _clean_generation(config.get("generation_kwargs"))
    tasks = data.get("config_tasks")
    config = tasks.get(task) if isinstance(tasks, dict) else None
    if isinstance(config, dict):  # lighteval
        categories = [
            str(metric.get("category", ""))
            for metric in config.get("metrics") or []
            if isinstance(metric, dict)
        ]
        if not categories:
            return None
        if not any("GENERATIVE" in category for category in categories):
            return {}
        general = data.get("config_general")
        model_config = general.get("model_config") if isinstance(general, dict) else None
        parameters = (
            model_config.get("generation_parameters")
            if isinstance(model_config, dict)
            else None
        )
        settings = dict(parameters) if isinstance(parameters, dict) else {}
        settings["generation_size"] = config.get("generation_size")
        return _clean_generation(settings)
    return None


def _subtasks_generation(data: dict, group: str, group_subtasks: dict) -> dict | None:
    """Sampling settings of *group*: the ones its generating subtasks share.

    An empty dict when no subtask generates text; None when the generating
    subtasks differ or nothing was recorded.
    """
    leaves: list[dict | None] = []
    pending = list(group_subtasks.get(group, []))
    seen: set[str] = set()
    while pending:
        task = pending.pop()
        if task in seen:
            continue
        seen.add(task)
        if task in group_subtasks:
            pending.extend(group_subtasks[task])
            continue
        leaves.append(_task_generation(data, task))
    found = {json.dumps(s, sort_keys=True): s for s in leaves if s}
    if len(found) == 1:
        return next(iter(found.values()))
    if not found and leaves and all(s == {} for s in leaves):
        return {}
    return None


def _model_arg(value: object) -> object:
    """A model argument as the engine passed it: "True" and "false" become booleans."""
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    return value


def _chat_template_args(data: dict) -> dict | None:
    """Settings passed to the model's chat template, as the engine recorded them.

    lm-eval records its model arguments as a dict; chat_template_args and
    enable_thinking only count when it applied the chat template (top-level
    chat_template). lmms-eval records a "key=value,..." string and applies the
    chat template itself; its Qwen3-VL models take enable_thinking. None when
    nothing was passed.
    """
    config = data.get("config")
    model_args = config.get("model_args") if isinstance(config, dict) else None
    if isinstance(model_args, dict):
        if not data.get("chat_template"):
            return None
        passed = model_args.get("chat_template_args")
        settings = dict(passed) if isinstance(passed, dict) else {}
    elif isinstance(model_args, str):
        model_args = dict(
            part.split("=", 1) for part in model_args.split(",") if "=" in part
        )
        settings = {}
    else:
        return None
    if model_args.get("enable_thinking") is not None:
        settings["enable_thinking"] = _model_arg(model_args["enable_thinking"])
    return settings or None


def _setting_value(value: object) -> str:
    """A setting as the dashboard shows it: 0.0 reads 0, true stays lowercase."""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return json.dumps(int(value))
    return json.dumps(value)


def settings_text(generation: dict | None, chat_template_args: dict | None = None) -> str:
    """Run settings in words: "temperature=0.6", "not used" or "not recorded"."""

    def pairs(settings: dict) -> str:
        return ", ".join(
            f"{key}={_setting_value(value)}" for key, value in sorted(settings.items())
        )

    if generation is None:
        text = "not recorded"
    elif not generation:
        text = "not used"
    else:
        text = pairs(generation)
    if chat_template_args:
        text += f"; chat template {pairs(chat_template_args)}"
    return text


# lmms-eval's default timezone for "date"; the job script doesn't pass --timezone.
_LMMS_EVAL_TZ = timezone(timedelta(hours=8))


def _evaluated_at(data: dict, path: Path) -> str:
    """Evaluation time in UTC: the engine's date, else the file's modification time."""
    date = data.get("date")
    moment = None
    if isinstance(date, (int, float)) and not isinstance(date, bool):
        try:
            moment = datetime.fromtimestamp(date, UTC)
        except (OverflowError, OSError, ValueError):
            moment = None
    elif isinstance(date, str):
        try:
            moment = (
                datetime.strptime(date, "%Y%m%d_%H%M%S")
                .replace(tzinfo=_LMMS_EVAL_TZ)
                .astimezone(UTC)
            )
        except ValueError:
            moment = None
    if moment is None:
        moment = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    return moment.isoformat(timespec="seconds")


def collect_results(
    results_dir: str,
    output_csv: str = "eval_results.csv",
    *,
    check: bool = False,
    fetch_all_metrics: bool = False,
    push: bool = False,
    verbose: bool = False,
) -> None:
    """
    Collect evaluation results from JSON files and export to CSV.

    Args:
        results_dir: Path to the directory containing result JSON files
        output_csv: Output CSV filename (default: eval_results.csv)
        check: Check for missing evaluations and create a missing jobs CSV
        fetch_all_metrics: Emit one row per numeric metric the engine reported
            instead of only the task's primary metric
        push: Also push the collected results to the dashboard (see `elliot-eval push`)
        verbose: Enable verbose logging
    """
    _setup_logging(verbose)

    task_metrics = _load_task_metrics()

    results_path = Path(results_dir)
    if not results_path.exists():
        raise ValueError(f"Results directory does not exist: {results_dir}")

    # lm-eval writes flat JSON files: results/<hex>.json
    # lmms-eval writes nested dirs:  results/<hex>.json/<model>/<ts>_results.json
    # rglob("*.json") + is_file() finds both without breaking backward compat.
    search_root = (
        (results_path / "results")
        if (results_path / "results").is_dir()
        else results_path
    )
    json_files = [p for p in search_root.rglob("*.json") if p.is_file()]
    # Sort oldest-first by mtime (path as tiebreak) so the last-wins dedup
    # below deterministically keeps the NEWEST result when the same
    # (model, task, n_shot, metric) key appears in multiple files. Re-runs
    # write fresh random-hex filenames, so without this the survivor depended
    # on filesystem enumeration order.
    json_files.sort(key=lambda p: (p.stat().st_mtime, str(p)))

    # provenance.json of each run folder, keyed by folder.
    provenance_cache: dict[Path, dict | None] = {}
    run_root = results_path.resolve().parent

    @cache
    def _explicit_main_jobs(folder: Path) -> set[tuple[str, str, str]]:
        """Only the run's manifest distinguishes explicit main from lighteval's default."""
        manifest = folder / "lighteval_job.tsv"
        try:
            if manifest.is_file():
                with manifest.open(newline="") as stream:
                    return {
                        (model, task, shot)
                        for model, task, shot in csv.reader(stream, delimiter="\t")
                        if model.endswith(",revision=main")
                    }
            # Older runs only have the shared manifest.
            manifest = folder / "jobs.csv"
            if not manifest.is_file():
                if folder == run_root or folder == folder.parent:
                    return set()
                return _explicit_main_jobs(folder.parent)
            with manifest.open(newline="") as stream:
                return {
                    (row["model_path"], row["task_path"], row["n_shot"])
                    for row in csv.DictReader(stream)
                    if (row.get("model_path") or "").endswith(",revision=main")
                    and row.get("eval_suite", "lighteval") in ("lighteval", "light-eval")
                }
        except (OSError, ValueError, csv.Error, KeyError) as exc:
            logging.warning(f"Cannot read explicit main revisions from {manifest}: {exc}")
            return set()

    def _read_jobs(jobs_csv: Path) -> pd.DataFrame:
        """The jobs of a run, with whether it had a --limit and its settings."""
        jobs = pd.read_csv(jobs_csv)
        provenance = _run_of(jobs_csv, provenance_cache, run_root)[1]
        suites = jobs["eval_suite"] if "eval_suite" in jobs else [None] * len(jobs)
        return jobs.assign(
            _needs_full=provenance is not None and _sample_limit({}, provenance) is None,
            _settings=[_settings(provenance, suite) for suite in suites],
            _command=_schedule_command(provenance),
        )

    if not json_files:
        logging.warning(f"No JSON files found in {results_dir}")
        if not check:
            return

    logging.info(f"Found {len(json_files)} result files")

    # If check mode, recursively find and merge every jobs.csv under
    # results_dir. Paths are sorted so later-sorted files override earlier
    # duplicate (model_path, task_path, n_shot) rows (keep="last"). This
    # mirrors the recursive JSON discovery above so a single top-level
    # directory containing many sub-runs can be checked at once.
    if check:
        jobs_csv_paths = sorted(results_path.rglob("jobs.csv"))
        if not jobs_csv_paths:
            logging.warning(
                f"No jobs.csv found under {results_dir}, cannot perform check"
            )
            check = False
        else:
            logging.info(
                f"Found {len(jobs_csv_paths)} jobs.csv file(s): "
                f"{[str(p) for p in jobs_csv_paths]}"
            )
            jobs_df = pd.concat(
                [_read_jobs(p) for p in jobs_csv_paths], ignore_index=True
            )
            dup_cols = [
                c for c in ("model_path", "task_path", "n_shot") if c in jobs_df.columns
            ]
            if dup_cols:
                # The same job with other settings is another job. One scheduled with
                # and without --limit counts as full. A run without provenance.json
                # adds nothing to the same job of a run whose settings are known.
                jobs_df = jobs_df.sort_values(
                    "_needs_full", kind="stable"
                ).drop_duplicates(subset=[*dup_cols, "_settings"], keep="last")
                jobs_df = jobs_df[
                    jobs_df["_settings"].ne("")
                    | ~jobs_df.duplicated(subset=dup_cols, keep=False)
                ]
            logging.info(f"Merged jobs.csv: {len(jobs_df)} unique scheduled jobs")

    rows = []
    # (model, task, n_shot) -> (is a full evaluation, settings, quantization)
    completed_jobs: dict[tuple, list[tuple]] = {}
    file_ctx: dict = {}
    row_run: dict[int, Path] = {}

    def _metric_pairs(task_name: str, result_dict: dict) -> list[tuple[str, float]]:
        if fetch_all_metrics:
            value, name = _find_metric(task_name, result_dict, task_metrics)
            if value is not None and not math.isfinite(value):
                logging.warning(f"'{name}' of '{task_name}' is NaN")
                file_ctx["failed"].add(task_name)
            return _extract_all_metrics(result_dict)
        performance, metric_name = _resolve_metric(task_name, result_dict, task_metrics)
        if performance is None:
            return []
        return [(metric_name if metric_name is not None else "", performance)]

    def _emit(
        model: str,
        task: str,
        n_shot,
        pairs: list[tuple[str, float]],
        generation: dict | None = None,
    ) -> None:
        if (f"{model},revision=main", task, str(n_shot)) in file_ctx["explicit_main"]:
            model = f"{model},revision=main"
        if check and pairs and task not in file_ctx["failed"]:
            completed_jobs.setdefault((model, task, n_shot), []).append(
                (
                    file_ctx["limit"] is None,
                    file_ctx["settings"],
                    file_ctx["quantization"],
                )
            )
        for metric_name, performance in pairs:
            row = {
                "model_name": model,
                "task": task,
                "n_shot": n_shot,
                "performance": performance,
                "performance_normalized": _normalize_to_100(
                    performance, metric_name, task
                ),
                "metric_name": metric_name,
                "limit": file_ctx["limit"],
                "quantization": file_ctx["quantization"],
                "evaluated_at": file_ctx["evaluated_at"],
                "run": file_ctx["run_dir"].name if file_ctx["run_dir"] else None,
                "generation": generation,
                "chat_template_args": file_ctx["chat_template_args"],
            }
            rows.append(row)
            if file_ctx["run_dir"] is not None:
                row_run[id(row)] = file_ctx["run_dir"]

    for json_file in json_files:
        # Provenance sidecars are consumed separately above, not result files.
        if json_file.name == "provenance.json":
            continue
        # A stopped lighteval job leaves its links to the checkpoint's files.
        if json_file.is_symlink() and "/lighteval_cache_" in json_file.as_posix():
            continue
        # A truncated file (OOM-killed / timed-out SLURM task) must not abort
        # the whole collection; skip it and let --check report the job missing.
        try:
            with open(json_file) as f:
                data = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            logging.warning(
                f"Skipping unreadable result file {json_file}: {type(e).__name__}: {e}"
            )
            continue

        # Some files the recursive *.json scan finds are not result objects at
        # all — e.g. lmms-eval per-sample logs (a bare JSON array) or other
        # non-eval JSON. Skip anything that isn't a dict before calling .get().
        if not isinstance(data, dict):
            logging.debug(
                f"Skipping '{json_file}': top-level JSON is a "
                f"{type(data).__name__}, not a dict"
            )
            continue

        run_dir, provenance = _run_of(json_file, provenance_cache, run_root)
        file_ctx.update(
            run_dir=run_dir,
            explicit_main=(),
            limit=_sample_limit(data, provenance),
            quantization=_quantization(data),
            settings=provenance or _recorded_settings(data),
            failed=set(),  # tasks without a complete score, for --check
            evaluated_at=_evaluated_at(data, json_file),
            chat_template_args=_chat_template_args(data),
        )

        # JudgeArena writes reports and annotations next to its metadata file;
        # only the metadata file is a result, and every numeric metric in it
        # is kept (JudgeArena tasks declare no primary metric).
        if data.get("schema_version") == "judgearena-run-metadata/v1":
            run_config = data["run"]
            _emit(
                run_config["model"]["name"].removeprefix("VLLM/"),
                run_config["task"],
                0,
                _flatten_numeric_metrics(data["results"].get("metrics", {})),
            )
            continue

        # First-chance: a contrib suite may claim this file outright via its
        # parse_results() protocol member and own the format end-to-end.
        _contrib_parsed = _try_contrib_parse(data)
        if _contrib_parsed is not None:
            _c_model, _c_task, _c_n_shot, _c_metrics = _contrib_parsed
            _c_pairs = _metric_pairs(_c_task, _c_metrics)
            if _c_pairs:
                _emit(_c_model, _c_task, _c_n_shot, _c_pairs)
            else:
                logging.warning(
                    f"No numeric metric for contrib-parsed '{_c_task}' in "
                    f"{json_file.name} — value is null or NaN, or the suite's "
                    f"task_metrics entry names another key"
                )
            continue

        # Model name lives in different keys depending on the harness:
        # - lmms-eval: model_name_or_path is the checkpoint, model_name is the
        #   adapter class (e.g. "llava_hf")
        # - lighteval: config_general.{model_name,model,model_path}
        # - legacy: summary_general.model or top-level model
        model_name = (
            data.get("model_name_or_path")
            or data.get("model_name")
            or data.get("config_general", {}).get("model_name")
            or data.get("config_general", {}).get("model")
            or data.get("config_general", {}).get("model_path")
            or data.get("summary_general", {}).get("model")
            or data.get("model")
            or "unknown"
        )

        # lm-eval records the bare repo id separately from its revision.
        # Older releases wrote a CLI string instead of parsed model arguments.
        config = data.get("config")
        args = config.get("model_args") if isinstance(config, dict) else None
        if isinstance(args, str):
            args = dict(part.split("=", 1) for part in args.split(",") if "=" in part)
        revision = args.get("revision") if isinstance(args, dict) else None
        if revision is None:
            # lighteval always records one, "main" unless another was asked for.
            general = data.get("config_general")
            light = general.get("model_config") if isinstance(general, dict) else None
            if isinstance(light, dict):
                revision = light.get("revision")
                if revision == "main":
                    file_ctx["explicit_main"] = _explicit_main_jobs(
                        json_file.resolve().parent
                    )
                    revision = None
        if revision and ",revision=" not in str(model_name):
            model_name = f"{model_name},revision={revision}"

        results = data.get("results", {})
        if not isinstance(results, dict):
            # Not a standard eval-result file — e.g. this tool's own
            # eval_results.json output (whose `results` is a list of rows) if it
            # was written into a scanned directory, or any other non-eval JSON
            # the recursive *.json discovery picked up. Skip it so re-running
            # collect in place doesn't ingest its own output.
            logging.debug(
                f"Skipping '{json_file}': 'results' is a "
                f"{type(results).__name__}, not a dict"
            )
            continue
        n_shot_data = data.get("n-shot", {})

        # lmms-eval has no "n-shot" dict; fall back to per-task config "num_fewshot"
        if not n_shot_data:
            for _task, _cfg in data.get("configs", {}).items():
                if isinstance(_cfg, dict):
                    shot = _cfg.get("num_fewshot")
                    if shot is not None:
                        n_shot_data[_task] = shot

        global_n_shot = _infer_global_n_shot(n_shot_data)
        if global_n_shot is None and _is_evalchemy(data):
            global_n_shot = 0  # evalchemy chat benchmarks are zero-shot

        # Aggregate groups (lm-eval harness). Collect every TOP-LEVEL group —
        # one that is not itself a subtask of another group — since a file can
        # legitimately contain several independent groups plus standalone
        # tasks. When a top-level group has no numeric metric (benchmark-style
        # non-aggregating parents, e.g. lm-eval's `leaderboard`), descend into
        # its child groups so the file still contributes rows.
        groups_map = data.get("groups", {})
        group_subtasks_map = data.get("group_subtasks", {})
        # Older lm-eval versions list single tasks there too, with no subtasks.
        group_aggregate_names = set(groups_map) | {
            name for name, subtasks in group_subtasks_map.items() if subtasks
        }
        group_subtask_names: set[str] = set()
        for _agg, _subs in group_subtasks_map.items():
            for _s in _subs:
                group_subtask_names.add(_s)

        rows_before_file = len(rows)

        if groups_map:
            _queue = [g for g in groups_map if g not in group_subtask_names]
            if not _queue:
                # Defensive: odd/cyclic group metadata — consider every group.
                _queue = list(groups_map)
            _visited: set[str] = set()
            while _queue:
                orig_group_name = _queue.pop(0)
                if orig_group_name in _visited:
                    continue
                _visited.add(orig_group_name)
                group_results = groups_map.get(orig_group_name, {})
                n_shot = n_shot_data.get(orig_group_name, "unknown")
                if n_shot == "unknown":
                    for subtask_name in group_subtasks_map.get(orig_group_name, []):
                        if subtask_name in n_shot_data:
                            n_shot = n_shot_data[subtask_name]
                            break
                if n_shot == "unknown" and global_n_shot is not None:
                    n_shot = global_n_shot
                # Strip ``'|N'`` n-shot suffix from the group name, falling
                # back to the parsed N when n_shot is still unknown.
                group_name, parsed_n = _split_task_and_nshot(orig_group_name)
                if n_shot == "unknown" and parsed_n is not None:
                    n_shot = parsed_n
                _g_pairs = _metric_pairs(group_name, group_results)
                if _g_pairs:
                    _emit(
                        model_name,
                        group_name,
                        n_shot,
                        _g_pairs,
                        _subtasks_generation(data, orig_group_name, group_subtasks_map),
                    )
                elif _is_nan(group_results):
                    logging.warning(
                        f"No numeric metric for '{group_name}' in {json_file.name} "
                        f"— value is NaN"
                    )
                else:
                    # Metric-less aggregate: descend into child groups so
                    # aggregating children are still collected.
                    for _child in group_subtasks_map.get(orig_group_name, []):
                        if _child in groups_map:
                            _queue.append(_child)

        for task_name, task_results in results.items():
            # Skip the lighteval 'all' aggregate pseudo-task
            if task_name == "all":
                continue
            # Skip entries already handled by the groups pass above
            if groups_map and task_name in group_aggregate_names:
                continue
            # Skip any lm-eval group subtasks; keep only aggregates
            if task_name in group_subtask_names:
                continue

            # Skip MMLU subtasks in files that have the aggregate but don't list
            # its subtasks. Where they are listed, they are skipped above, and
            # what is left are other benchmarks with the same prefix, such as
            # `mmlu_pro` or a single `mmlu_prox_fr_math`: those must be kept.
            if (
                task_name.startswith("mmlu_")
                and ("mmlu" in results or "mmlu" in groups_map)
                and not group_subtasks_map.get("mmlu")
            ):
                continue

            # Skip Global MMLU subtasks — a task is a subtask iff a shorter
            # global_mmlu_* aggregate in this file prefixes it. Language codes
            # may themselves contain underscores (global_mmlu_full_zh_hans),
            # so counting underscores cannot distinguish the two.
            if task_name.startswith("global_mmlu_") and any(
                _other != task_name and task_name.startswith(_other + "_")
                for _other in results
                if isinstance(_other, str) and _other.startswith("global_mmlu_")
            ):
                continue

            # Strip ``'|N'`` n-shot suffix from the task name; use parsed N
            # as a last-resort fallback when n_shot isn't otherwise resolvable.
            task_name_clean, parsed_n = _split_task_and_nshot(task_name)
            n_shot = _resolve_n_shot(
                task_name_clean,
                n_shot_data,
                group_subtasks_map,
                group_aggregate_names,
                global_n_shot,
            )
            if n_shot == "unknown" and parsed_n is not None:
                n_shot = parsed_n

            # Lmms-eval emits some groups (mvbench before 0.7.4) as empty-placeholder
            # parents whose actual values live on the children in
            # `group_subtasks`. Aggregate (mean) to recover the headline.
            if set(task_results.keys()) <= {"alias", " ", ""}:
                subtasks = group_subtasks_map.get(task_name_clean, [])
                if not subtasks:
                    continue
                generation = _subtasks_generation(
                    data, task_name_clean, group_subtasks_map
                )
                if fetch_all_metrics:
                    per_metric: dict[str, list[float]] = {}
                    children_present = 0
                    for subtask_name in subtasks:
                        sub_pairs = _extract_all_metrics(
                            results.get(subtask_name, {}), keep_nan=True
                        )
                        if sub_pairs:
                            children_present += 1
                        for sub_metric, sub_val in sub_pairs:
                            per_metric.setdefault(sub_metric, []).append(sub_val)
                    pairs = [(m, sum(v) / len(v)) for m, v in per_metric.items()]
                else:
                    child_values: list[float] = []
                    child_metric_name: str | None = None
                    for subtask_name in subtasks:
                        sub_val, sub_metric = _find_metric(
                            task_name_clean, results.get(subtask_name, {}), task_metrics
                        )
                        if sub_val is not None:
                            child_values.append(sub_val)
                            if child_metric_name is None:
                                child_metric_name = sub_metric
                    children_present = len(child_values)
                    pairs = (
                        [(child_metric_name or "", sum(child_values) / len(child_values))]
                        if child_values
                        else []
                    )
                if not pairs:
                    continue
                if children_present < len(subtasks):
                    logging.warning(
                        f"No score for '{task_name_clean}' in {json_file.name}: only "
                        f"{children_present}/{len(subtasks)} subtasks present"
                    )
                    continue
                # A failed subtask (NaN) makes the mean NaN: no score for the group.
                pairs = _metric_pairs(task_name_clean, dict(pairs))
            else:
                pairs = _metric_pairs(task_name_clean, task_results)
                generation = _task_generation(data, task_name)

            if pairs:
                _emit(model_name, task_name_clean, n_shot, pairs, generation)
            else:
                # Log missing metrics — for lmms-eval tasks this often means
                # llm_as_judge_eval is null (no judge LLM configured) or the
                # task's metric: key in task-groups.yaml names a key the engine
                # did not write
                logging.warning(
                    f"No numeric metric for '{task_name}' in {json_file.name} "
                    f"— value may be null (LLM judge not configured?) or NaN, or the "
                    f"declared metric is absent from the result"
                )

        if len(rows) == rows_before_file:
            logging.warning(
                f"Result file '{json_file}' contributed zero rows — every "
                f"task/aggregate was skipped or lacked a numeric metric. "
                f"--check will keep reporting its jobs as missing."
            )

    if not rows and not check:
        logging.warning("No results extracted from JSON files")
        return

    if rows:
        # One row per (model, task, n_shot, metric, sampling settings,
        # quantization): a full evaluation beats a --limit run, then the newest
        # wins. Runs with different sampling settings or quantization are kept
        # apart. Dedup the list, not a DataFrame, so None in
        # performance_normalized doesn't become NaN.
        _deduped: dict[tuple, tuple[tuple, dict]] = {}
        for _i, _row in enumerate(rows):
            _key = (
                _row.get("model_name"),
                _row.get("task"),
                _row.get("n_shot"),
                _row.get("metric_name"),
                json.dumps(_row.get("generation"), sort_keys=True),
                json.dumps(_row.get("chat_template_args"), sort_keys=True),
                _row.get("quantization"),
            )
            _rank = (_row.get("limit") is None, _row.get("evaluated_at") or "", _i)
            if _key not in _deduped:
                _deduped[_key] = (_rank, _row)
                continue
            _old_rank, _old = _deduped[_key]
            _kept, _dropped = (_row, _old) if _rank > _old_rank else (_old, _row)
            if _kept.get("performance") != _dropped.get("performance"):
                _where = (
                    f"model={_key[0]!r} task={_key[1]!r} n_shot={_key[2]!r} "
                    f"metric={_key[3]!r}"
                )
                if _kept.get("limit") is None and _dropped.get("limit") is not None:
                    logging.warning(
                        f"Kept the full evaluation for {_where} "
                        f"({_kept.get('performance')}); ignored a --limit "
                        f"{_dropped.get('limit')} test result "
                        f"({_dropped.get('performance')})"
                    )
                else:
                    logging.warning(
                        f"Duplicate results for {_where}: "
                        f"{_dropped.get('performance')} superseded by "
                        f"{_kept.get('performance')} (newest evaluation wins)"
                    )
            if _kept is _row:
                _deduped[_key] = (_rank, _row)
        rows = [_row for _, _row in _deduped.values()]

        limited = [r for r in rows if r.get("limit") is not None]
        if limited:
            logging.warning(
                f"{len(limited)} of {len(rows)} results come from --limit test "
                f"runs, not full evaluations (marked in the outputs)"
            )

        run_provenance = [
            {**provenance_cache[_dir], "_path": str(_dir / "provenance.json")}
            for _dir in sorted({row_run[id(r)] for r in rows if id(r) in row_run})
        ]

        df = pd.DataFrame(rows)
        # The CSV holds the sampling settings as JSON text ({} = not used).
        df["generation"] = [
            json.dumps(settings, sort_keys=True) if settings is not None else None
            for settings in df["generation"]
        ]
        df["chat_template_args"] = [
            json.dumps(settings, sort_keys=True) if settings is not None else None
            for settings in df["chat_template_args"]
        ]
        df.to_csv(output_csv, index=False)
        logging.info(f"Results saved to {output_csv}")

        # Write structured outputs alongside the CSV.
        output_stem = Path(output_csv).with_suffix("")
        json_path = Path(f"{output_stem}.json")
        md_path = Path(f"{output_stem}.md")
        write_results_json(rows, json_path, run_provenance=run_provenance)
        write_results_markdown(rows, md_path)
        logging.info(f"Results JSON: {json_path}")
        logging.info(f"Results Markdown: {md_path}")

        logging.info(f"Extracted {len(df)} evaluation results")

        if push:
            from elliot_eval.push import push_after_collect

            push_after_collect(json_path)

        if verbose:
            logging.info("Summary:")
            logging.info(f"Unique models: {df['model_name'].nunique()}")
            logging.info(f"Unique tasks: {df['task'].nunique()}")
            logging.info(
                f"N-shot values: {sorted(str(x) for x in df['n_shot'].unique())}"
            )

    if check:
        logging.info("=== Evaluation Status Check ===")

        missing_jobs = []

        def _covers(found: list[tuple], job: pd.Series) -> bool:
            """Whether one of the results found for *job* is the one it asked for.

            A --limit result doesn't stand in for a full one, and neither does one
            with other settings: without thinking for with thinking, for example.
            """
            wanted, suite = job["_settings"], job.get("eval_suite")
            return any(
                (full or not job["_needs_full"])
                and (not wanted or _settings(run, suite, bits) == wanted)
                for full, run, bits in found
            )

        for _, job in jobs_df.iterrows():
            job_tuple = (job["model_path"], job["task_path"], job["n_shot"])

            is_completed = False

            if _covers(completed_jobs.get(job_tuple, []), job):
                is_completed = True
            else:
                for completed_job, found in completed_jobs.items():
                    completed_model, completed_task, completed_n_shot = completed_job

                    if (
                        job["n_shot"] == completed_n_shot
                        and job["task_path"] == completed_task
                        and _covers(found, job)
                        and _model_paths_match(
                            str(job["model_path"]), str(completed_model)
                        )
                    ):
                        is_completed = True
                        break

            if not is_completed:
                missing_jobs.append(job)

        completed_count = len(jobs_df) - len(missing_jobs)

        logging.info(f"Total scheduled jobs: {len(jobs_df)}")
        logging.info(f"Completed jobs: {completed_count}")
        logging.info(f"Missing jobs: {len(missing_jobs)}")

        _out = Path(output_csv)
        missing_csv = _out.with_name(f"{_out.stem}_missing{_out.suffix or '.csv'}")
        if not missing_jobs and missing_csv.exists():
            missing_csv.unlink()
            logging.info(f"Removed {missing_csv} of an earlier check")

        if len(missing_jobs) > 0:
            missing_df = (
                pd.DataFrame(missing_jobs)
                .drop(columns=["_needs_full", "_settings", "_command"])
                .drop_duplicates()
            )
            missing_df.to_csv(missing_csv, index=False)
            logging.info(f"Missing jobs saved to: {missing_csv}")
            commands = Counter(job["_command"] for job in missing_jobs)
            if len(commands) == 1:
                logging.info(
                    f"You can run these with: {next(iter(commands))} --eval-csv-path "
                    + shlex.quote(str(missing_csv))
                )
            else:
                logging.info(
                    "These jobs had different settings, which one call can't mix. Run "
                    "`collect --check` on each run folder and schedule its missing "
                    "jobs with the settings of that run:"
                )
                for command, count in commands.items():
                    logging.info(f"  {count} job(s): {command}")

            if verbose:
                logging.info("Example missing jobs:")
                for _i, (_, job) in enumerate(missing_df.head(5).iterrows()):
                    logging.info(
                        f"  - {job['model_path']} | {job['task_path']} | n_shot={job['n_shot']}"
                    )
                if len(missing_df) > 5:
                    logging.info(f"  ... and {len(missing_df) - 5} more")


# ---------------------------------------------------------------------------
# Structured output: versioned JSON and Markdown report
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.4"


def _collector_git_commit() -> str | None:
    """Best-effort git commit of the ELLIOT Eval checkout running collect.

    Returns ``None`` when installed as a wheel or git is unavailable.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def write_results_json(
    rows: list[dict],
    output_path: str | Path,
    run_provenance: list[dict] | None = None,
) -> None:
    """Write versioned JSON: {version, generated_at, provenance, results}.

    Each result row has `performance` (raw engine value) and
    `performance_normalized` (0-100 via METRIC_NATIVE_SCALE plus per-task
    overrides, or null). Schema v1.2 adds `oellm_version`,
    `collector_git_commit`, per-run provenance under `runs`, and a reserved
    extensible `metadata` namespace (future additive fields — e.g. safety /
    compliance metadata — land there without a schema migration). Schema v1.3
    adds per-row `run`, `limit`, `quantization` and `evaluated_at`, and `runs`
    lists only the runs those rows came from. Schema v1.4 adds per-row
    `generation`, the sampling settings the engine recorded for the task (an
    empty object when the task doesn't generate text, null when the engine
    recorded none), and `chat_template_args`, the settings passed to the
    model's chat template (null when not recorded).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for row in rows:
        results.append(
            {
                "model": row.get("model_name", ""),
                "task": row.get("task", ""),
                "n_shot": row.get("n_shot", 0),
                "metric": row.get("metric_name", ""),
                "performance": row.get("performance", 0.0),
                "performance_normalized": row.get("performance_normalized"),
                "limit": row.get("limit"),
                "quantization": row.get("quantization"),
                "evaluated_at": row.get("evaluated_at"),
                "run": row.get("run"),
                "generation": row.get("generation"),
                "chat_template_args": row.get("chat_template_args"),
            }
        )

    from elliot_eval import __version__

    envelope = {
        "version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "oellm_version": __version__,
        "collector_git_commit": _collector_git_commit(),
        "metadata": {},
        "runs": run_provenance or [],
        "results": results,
    }

    output_path.write_text(json.dumps(envelope, indent=2))


def write_results_markdown(
    rows: list[dict],
    output_path: str | Path,
) -> None:
    """Write a Markdown results table on a 0-100 normalized scale."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Rows that differ only in their settings get a column that tells them apart.
    keys = Counter(
        (
            r.get("model_name"),
            r.get("task"),
            r.get("n_shot"),
            r.get("metric_name"),
            r.get("quantization"),
        )
        for r in rows
    )
    show_settings = any(n > 1 for n in keys.values())
    lines = [
        "| Model | Task | N-shot | Metric | Performance (0–100) |"
        + (" Sampling settings |" if show_settings else ""),
        "|-------|------|--------|--------|---------------------|"
        + ("-------------------|" if show_settings else ""),
    ]
    has_raw_fallback = False
    has_lower_is_better = False
    has_bits_per_byte = False
    has_mean_harm = False
    has_limited = False
    has_quantized = False
    for row in rows:
        model = row.get("model_name", "")
        task = row.get("task", "")
        n_shot = row.get("n_shot", 0)
        metric = row.get("metric_name", "")
        normalized = row.get("performance_normalized")
        if normalized is not None:
            perf_cell = f"{normalized:.2f}"
        else:
            raw = row.get("performance", 0.0)
            perf_cell = f"{raw:.4f}*"
            has_raw_fallback = True
        if row.get("limit") is not None:
            perf_cell += f" † (limit {row['limit']})"
            has_limited = True
        if row.get("quantization") is not None:
            perf_cell += f" ‡ ({row['quantization']})"
            has_quantized = True
        # whole name parts only: "disclaimer_rate" contains "mer" but is no MER
        if {"wer", "mer", "cer"} & set(re.split(r"[^a-z0-9]+", metric.lower())):
            has_lower_is_better = True
        if metric.split(",")[0] == "bits_per_byte":
            has_bits_per_byte = True
        if metric.split(",")[0] == "mean_harm":
            has_mean_harm = True
        line = f"| {model} | {task} | {n_shot} | {metric} | {perf_cell} |"
        if show_settings:
            settings = settings_text(row.get("generation"), row.get("chat_template_args"))
            line += f" {settings} |"
        lines.append(line)

    # Only emit footnotes that apply to this report.
    footnotes = []
    if has_raw_fallback:
        footnotes.append("> `*` = raw value (metric scale not in `METRIC_NATIVE_SCALE`).")
    if has_limited:
        footnotes.append("> `†` = test run with --limit, not a full evaluation.")
    if has_quantized:
        footnotes.append("> `‡` = model loaded in 4-bit or 8-bit, not full precision.")
    if has_lower_is_better:
        footnotes.append("> WER/MER/CER are lower-is-better.")
    if has_bits_per_byte:
        footnotes.append("> bits_per_byte is lower-is-better.")
    if has_mean_harm:
        footnotes.append("> mean_harm is lower-is-better.")
    if footnotes:
        lines.append("")
        lines.extend(footnotes)

    output_path.write_text("\n".join(lines) + "\n")
