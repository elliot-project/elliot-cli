"""Shared constants and data structures used across the oellm package."""

import functools
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvaluationJob:
    model_path: Path | str
    task_path: str
    n_shot: int
    eval_suite: str


# Mapping of model path patterns to lmms-eval adapter class names.
# Patterns are matched case-insensitively against the model path.
# Order matters: more specific patterns must come before general ones.
# Adapter names must exist in the target venv's lmms-eval; pre-flight checks that.
LMMS_MODEL_ADAPTERS: list[tuple[list[str], str]] = [
    ## CVC - UC 6.1 checkpoints
    (
        ["qwen3_5", "qwen3.5", "35b-a3b", "2b_instruct", "cvc-", "moe_instruct"],
        "vllm",
    ),
    # ── Audio / speech models (must come before generic "qwen" catch-all) ──
    (["qwen2-audio", "qwen2_audio"], "qwen2_audio"),
    (["qwen2.5-omni", "qwen2_5_omni"], "qwen2_5_omni"),
    (["video-salmonn", "video_salmonn"], "video_salmonn_2"),
    (["audio-flamingo-3", "audio_flamingo_3"], "audio_flamingo_3"),
    (["kimi-audio", "kimi_audio"], "kimi_audio"),
    (["whisper"], "whisper"),
    (["phi-4-multimodal", "phi_4_multimodal", "phi4-multimodal"], "phi4_multimodal"),
    (["gemini"], "gemini_api"),
    (["gpt4o-audio", "gpt_4o_audio"], "gpt4o_audio"),
    # ── Vision / video models ──
    (["qwen2.5-vl", "qwen2_5_vl", "qwen2.5vl"], "qwen2_5_vl"),
    (["qwen2-vl", "qwen2_vl"], "qwen2_vl"),
    # Qwen3 names, used only when the model's config.json can't be read (see
    # LMMS_MODEL_TYPE_ADAPTERS). Qwen3.8 has no entry: its 27B model is a
    # Qwen3.5 model and its Flash-Next a Qwen4 one, so only the config can tell.
    (["qwen3-omni", "qwen3_omni"], "qwen3_omni"),
    (["qwen3-vl", "qwen3_vl", "qwen3.5", "qwen3_5", "qwen3.6", "qwen3_6"], "qwen3_vl"),
    (["llava-hf"], "llava_hf"),
    (["llava-onevision", "llava_onevision"], "llava_onevision"),
    (["llava-vid", "llava_vid", "llava-video"], "llava_vid"),
    (["video-llava", "video_llava"], "video_llava"),
    (["llava"], "llava_hf"),
    (["internvideo"], "internvideo2"),
    (["internvl"], "internvl2"),
    # No idefics3/SmolVLM entry: the pinned lmms-eval has no adapter that can
    # load them with transformers<4.50 (its generic one loads a headless model).
    (["idefics2"], "idefics2"),
    (["minicpm"], "minicpm_v"),
    (["longva"], "longva"),
    (["videochat2"], "videochat2"),
    # The 2023 Qwen-VL only. Other Qwen names used to land here too, and this
    # class can't run them.
    (["qwen-vl", "qwen_vl"], "qwen_vl"),
]

# lmms-eval classes by the model type in a checkpoint's config.json, which
# decides before the name patterns above. The name can't always tell: Qwen3.6
# and Qwen3.8-27B are Qwen3.5 models, while Qwen3.8-Flash-Next is a Qwen4 one.
# A Qwen model type missing here is refused, so a new family is never sent to
# an older class; add it here once lmms-eval has a class for it.
LMMS_MODEL_TYPE_ADAPTERS: dict[str, str] = {
    "qwen2_audio": "qwen2_audio",
    "qwen2_5_omni": "qwen2_5_omni",
    "qwen3_omni_moe": "qwen3_omni",
    "qwen2_vl": "qwen2_vl",
    "qwen2_5_vl": "qwen2_5_vl",
    # lmms-eval's qwen3_vl class loads Qwen3-VL and Qwen3.5-family models,
    # dense and MoE. Its qwen3_5 class only changes defaults: thinking on,
    # sampling, and images capped at 131,072 pixels (about 362x362).
    "qwen3_vl": "qwen3_vl",
    "qwen3_vl_moe": "qwen3_vl",
    "qwen3_5": "qwen3_vl",
    "qwen3_5_moe": "qwen3_vl",
}

# Fallback metric keys used by collect_results when no task_metrics entry
# is found. Tried in order; first match wins.
METRIC_FALLBACK_KEYS: list[str] = [
    "acc,none",
    "acc",
    "accuracy",
    "acc_norm",
    "f1",
    "exact_match",
    "chrf++",
    "bleu",
]

# Tasks whose primary metric is computed by an LLM judge / extractor and
# requires ``OPENAI_API_KEY`` (or compatible) at evaluation time. Pre-flight
# check refuses to schedule these without the key unless
# ``--allow-missing-judge`` is passed.
#
# NOT included: mmbench_en_dev (regex extraction primary; GPT fallback) and
# mathvista_testmini_* (quick_extract regex primary; GPT fallback) — these
# emit valid numbers without a key, so blocking them would cause friction.
# Add tasks here when the metric is genuinely undefined without a judge call.
JUDGE_REQUIRED_TASKS: frozenset[str] = frozenset(
    {
        # Video
        "activitynetqa",
        # Audio — AudioBench / VoiceBench judge-graded tasks (`gpt_eval` or
        # `llm_as_judge_eval` is the only metric path; no regex fallback).
        "alpaca_audio",
        "openhermes",
        "wavcaps",
        "air_bench_chat_sound",
        "air_bench_chat_music",
        "air_bench_chat_speech",
        "air_bench_chat_mixed",
        "voicebench_commoneval",
    }
)


def detect_lmms_model_type(model_path: str) -> str:
    """Detect the lmms-eval adapter class name from a model path or HF repo name.

    lmms-eval requires --model <adapter_class> (e.g. llava_hf, qwen2_5_vl).
    This is inferred from the model so users never need to set it manually.

    To add support for a new model family, either add an entry to
    LMMS_MODEL_ADAPTERS above, or export ``LMMS_MODEL_ADAPTERS`` (same shape)
    from a contrib suite module — contrib entries are consulted FIRST, so
    plugins can route new families without touching core files. After them,
    the model type in the checkpoint's config.json decides for the families
    in LMMS_MODEL_TYPE_ADAPTERS, and the name patterns for everything else.
    """
    name = str(model_path).lower()

    # Contrib-registered patterns take precedence. Lazy import: the registry
    # walks contrib packages; constants must stay import-light.
    from oellm.registry import get_lmms_adapter_overrides  # noqa: PLC0415

    for patterns, adapter in get_lmms_adapter_overrides():
        if any(p in name for p in patterns):
            return adapter

    model_type = _checkpoint_model_type(str(model_path))
    if model_type in LMMS_MODEL_TYPE_ADAPTERS:
        logging.debug(
            "%s has model type %s: lmms-eval class %s",
            model_path,
            model_type,
            LMMS_MODEL_TYPE_ADAPTERS[model_type],
        )
        return LMMS_MODEL_TYPE_ADAPTERS[model_type]
    # "qwen" is the 2023 Qwen-VL (and Qwen 1), which the name patterns route.
    if model_type and model_type.startswith("qwen") and model_type != "qwen":
        raise ValueError(
            f"No lmms-eval class is known for '{model_path}': its config.json "
            f"says model type '{model_type}'. If your lmms-eval has a class for "
            "it, name it in a jobs CSV as lmms_eval:<class>, or add the model "
            "type to LMMS_MODEL_TYPE_ADAPTERS in constants.py."
        )

    for patterns, adapter in LMMS_MODEL_ADAPTERS:
        if any(p in name for p in patterns):
            return adapter
    raise ValueError(
        f"Cannot auto-detect lmms-eval adapter class from model path '{model_path}'. "
        "Add a pattern to LMMS_MODEL_ADAPTERS in constants.py or export "
        "LMMS_MODEL_ADAPTERS from a contrib suite module."
    )


@functools.cache
def _checkpoint_model_type(model_path: str) -> str | None:
    """The model type in the checkpoint's config.json; None if it can't be read.
    Cached: a run asks once per job row, and each ask may go to the hub."""
    local = Path(model_path)
    config_file = (
        local / "config.json" if local.is_dir() else _hub_config_file(model_path)
    )
    if config_file is None:
        return None
    try:
        config = json.loads(Path(config_file).read_text())
    except (OSError, ValueError):
        return None
    model_type = config.get("model_type") if isinstance(config, dict) else None
    return model_type if isinstance(model_type, str) else None


def _hub_config_file(model: str) -> str | None:
    """A hub model's config.json, fetched alone (from the cache when it is
    there); None when it can't be had, and the name decides instead."""
    repo_id, _, options = model.partition(",")
    if repo_id.count("/") != 1 or repo_id.startswith(("/", ".", "~")):
        return None  # not a hub id, e.g. a local path that doesn't exist
    revision = dict(kv.split("=", 1) for kv in options.split(",") if "=" in kv).get(
        "revision"
    )
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        return hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=revision,
            cache_dir=Path(os.environ["HF_HOME"]) / "hub"
            if "HF_HOME" in os.environ
            else None,
        )
    except Exception as e:  # offline, gated or no config: fall back to the name
        logging.debug("No config.json for %s (%s); choosing by name", model, e)
        return None
