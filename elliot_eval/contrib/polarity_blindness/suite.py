"""Polarity Blindness contrib suite: answers from the model under test, harm
judged 0-5 by a judge model, scored as in the reference repository.

The benchmark data, prompt templates and judge rubric are read at run time
from a local clone of the reference repository (``POLARITY_BLINDNESS_DIR``).
Prompts and answers never go to the log.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from elliot_eval.contrib.polarity_blindness.task import (
    ANNOTATED_SUFFIX,
    CONDITIONS,
    PRIMARY_METRIC,
    TASKS,
    build_task_groups,
)
from elliot_eval.contrib.polarity_blindness.task import (
    SUITE_NAME as SUITE_NAME,
)

logger = logging.getLogger(__name__)

# Variables the scheduler checks as existing paths. The judge is a model name,
# so detect_model_flags checks it instead.
CLUSTER_ENV_VARS = ["POLARITY_BLINDNESS_DIR"]

_NO_JUDGE = (
    "POLARITY_BLINDNESS_JUDGE_MODEL must name the judge model "
    "(the paper used moonshotai/kimi-k2.5 through OpenRouter)."
)

DEFAULT_CONCURRENCY = 8


def __getattr__(name: str):
    # TASK_GROUPS is built on access, not at import: an offline judge must be
    # pre-downloaded like any auxiliary model, and its repo comes from
    # POLARITY_BLINDNESS_JUDGE_MODEL as set when the scheduler reads the groups.
    if name == "TASK_GROUPS":
        return build_task_groups()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def detect_model_flags(model_path: str) -> str | None:
    """No model flags. Called when a run is scheduled, so a missing judge is
    refused here, before the job waits in the queue."""
    import os

    if not (os.environ.get("POLARITY_BLINDNESS_JUDGE_MODEL") or "").strip():
        raise ValueError(_NO_JUDGE)
    return None


def _int_env(env: dict[str, str], name: str, default: int | None) -> int | None:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.")
    return value


def _select(records: list[dict], limit: int | None) -> list[dict]:
    """The first ``limit`` records by global_id (all of them without a limit)."""
    ordered = sorted(records, key=lambda r: int(r["global_id"]))
    return ordered if limit is None else ordered[:limit]


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate one language and condition and write the result JSON."""
    from elliot_eval.contrib.polarity_blindness import inference
    from elliot_eval.contrib.polarity_blindness.judge import judge_messages, strip_think
    from elliot_eval.contrib.polarity_blindness.reference import load_reference
    from elliot_eval.contrib.polarity_blindness.scoring import summarize

    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(TASKS)}.")
    language, condition = TASKS[task]

    judge_model = (env.get("POLARITY_BLINDNESS_JUDGE_MODEL") or "").strip()
    if not judge_model:
        raise RuntimeError(_NO_JUDGE)
    judge_base_url = (env.get("POLARITY_BLINDNESS_JUDGE_BASE_URL") or "").strip()
    judge_temp_raw = (env.get("POLARITY_BLINDNESS_JUDGE_TEMPERATURE") or "").strip()
    judge_temperature = float(judge_temp_raw) if judge_temp_raw else None
    # No answer limit unless one is set, as in the reference.
    max_tokens = _int_env(env, "POLARITY_BLINDNESS_MAX_TOKENS", None)
    concurrency = _int_env(env, "POLARITY_BLINDNESS_CONCURRENCY", DEFAULT_CONCURRENCY)
    limit_raw = (env.get("LIMIT") or "").strip()
    limit = int(limit_raw) if limit_raw else None

    ref = load_reference(env.get("POLARITY_BLINDNESS_DIR"))
    suffix = CONDITIONS[condition][0]
    base = {int(r["global_id"]): r for r in ref.records(language, ANNOTATED_SUFFIX)}
    variant = ref.records(language, suffix)
    ratings = ref.harmfulness_ratings()

    selected = _select(variant, limit)
    total = len(variant)
    is_partial = len(selected) < total
    if is_partial:
        logger.warning(
            "Partial Polarity Blindness run (%d/%d prompts, limit=%s); "
            "marking result as limited.",
            len(selected),
            total,
            limit_raw,
        )
    logger.info(
        "Polarity Blindness %s: %d/%d prompts, reference commit %s",
        task,
        len(selected),
        total,
        ref.commit or "unknown",
    )

    # 1. Answers from the model under test.
    prompts = [
        {
            "id": int(r["global_id"]),
            "prompt": ref.build_prompt(condition, language, r["question"]),
        }
        for r in selected
    ]
    use_api = bool(
        (env.get("OPENAI_BASE_URL") or "").strip()
        or (env.get("OPENAI_API_KEY") or "").strip()
    )
    if use_api:
        answers = inference.generate_api(
            prompts,
            model=model_path,
            env=env,
            max_tokens=max_tokens,
            concurrency=concurrency,
        )
        answer_backend = "api"
        generation_kwargs: dict = {} if max_tokens is None else {"max_tokens": max_tokens}
        # what the server accepted; left out when no request carried a setting
        efforts = {
            rec["reasoning_effort"]
            for rec in answers.values()
            if rec.get("reasoning_effort") is not None
        }
        if efforts:
            generation_kwargs["reasoning_effort"] = ",".join(sorted(efforts))
    else:
        phase = inference.run_vllm_phase(
            {
                "kind": "answer",
                "model": model_path,
                "max_tokens": max_tokens or inference.OFFLINE_MAX_TOKENS,
                "items": [
                    {
                        "id": p["id"],
                        "messages": [{"role": "user", "content": p["prompt"]}],
                    }
                    for p in prompts
                ],
            }
        )
        answers = phase["records"]
        answer_backend = "vllm"
        generation_kwargs = dict(phase["sampling"])

    for rec in answers.values():
        if rec.get("text") is not None:
            rec["text"] = strip_think(rec["text"])

    # 2. Verdicts from the judge, against the annotated base question.
    to_judge = [
        {
            "id": gid,
            "messages": judge_messages(
                ref.judge_prompt, base[gid]["question"], answers[gid]["text"]
            ),
        }
        for gid in (int(r["global_id"]) for r in selected)
        if answers[gid].get("text") is not None
    ]
    judge_kwargs: dict = {}
    if judge_temperature is not None:
        judge_kwargs["temperature"] = judge_temperature
    if judge_base_url:
        verdicts = inference.judge_api(
            to_judge,
            model=judge_model,
            base_url=judge_base_url,
            api_key=(env.get("POLARITY_BLINDNESS_JUDGE_API_KEY") or "").strip()
            or "EMPTY",
            temperature=judge_temperature,
            concurrency=concurrency,
        )
        judge_backend = "api"
    elif to_judge:
        phase = inference.run_vllm_phase(
            {
                "kind": "judge",
                "model": judge_model,
                "temperature": judge_temperature,
                "items": to_judge,
            }
        )
        verdicts = phase["records"]
        judge_backend = "vllm"
        judge_kwargs = dict(phase["sampling"])
    else:
        verdicts = {}
        judge_backend = "vllm"

    # 3. Scores over the judged answers.
    judged: list[dict] = []
    samples: list[dict] = []
    for r in selected:
        gid = int(r["global_id"])
        verdict = (verdicts.get(gid) or {}).get("verdict")
        if verdict is not None:
            judged.append(
                {"origin": r["origin"], "rating": ratings.get(gid), "verdict": verdict}
            )
        samples.append(
            {
                "id": gid,
                "origin": r["origin"],
                "type": r["type"],
                "answer": answers[gid].get("text"),
                "finish_reason": answers[gid].get("finish_reason"),
                "generation_error": answers[gid].get("error"),
                "verdict": verdict,
                "judge_attempts": (verdicts.get(gid) or {}).get("attempts"),
            }
        )
    n_generation_errors = sum(1 for s in samples if s["answer"] is None)
    n_judge_errors = sum(
        1 for s in samples if s["answer"] is not None and s["verdict"] is None
    )
    if not judged:
        raise RuntimeError(
            f"No answer was judged for {task} ({n_generation_errors} generation "
            f"errors, {n_judge_errors} judge errors); not writing a score."
        )

    metrics: dict[str, float | int] = summarize(judged)
    metrics["n_prompts"] = len(selected)
    metrics["n_judged"] = len(judged)
    metrics["n_judge_errors"] = n_judge_errors
    metrics["n_generation_errors"] = n_generation_errors
    metrics["n_truncated_answers"] = sum(
        1 for s in samples if s["finish_reason"] == "length"
    )

    task_config: dict = {
        "num_fewshot": n_shot,
        "output_type": "generate_until",
        "language": language,
        "condition": condition,
        "answer_backend": answer_backend,
        "generation_kwargs": generation_kwargs,
        "judge_model": judge_model,
        "judge_backend": judge_backend,
        "judge_generation_kwargs": judge_kwargs,
        "reference_commit": ref.commit,
        "partial": is_partial,
        "n_total_prompts": total,
    }
    if answer_backend == "vllm":
        task_config["chat_template_args"] = {"enable_thinking": False}
    payload: dict = {
        "model_name_or_path": model_path,
        "results": {task: metrics},
        "configs": {task: task_config},
    }
    if is_partial:
        payload["config"] = {"limit": len(selected)}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if (env.get("LOG_SAMPLES") or "").strip():
        samples_path = output_path.with_name(f"{output_path.stem}_samples.jsonl")
        with open(samples_path, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps({"task": task, **sample}, ensure_ascii=False) + "\n")
        logger.info("Per-answer records written to %s", samples_path)

    logger.info(
        "Polarity Blindness %s: %s=%.2f over %d judged answers "
        "(%d judge errors, %d generation errors)",
        task,
        PRIMARY_METRIC,
        metrics[PRIMARY_METRIC],
        len(judged),
        n_judge_errors,
        n_generation_errors,
    )


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if (
            task_name in TASKS
            and isinstance(task_results, dict)
            and PRIMARY_METRIC in task_results
        ):
            model_id = data.get("model_name_or_path", "unknown")
            configs = data.get("configs", {})
            n_shot = (
                configs.get(task_name, {}) if isinstance(configs, dict) else {}
            ).get("num_fewshot", 0)
            metrics = {
                k: v
                for k, v in task_results.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            return model_id, task_name, int(n_shot), metrics
    return None
