"""Answers from the model under test and verdicts from the judge.

Two backends each: an OpenAI-compatible API, or offline vLLM. Each offline vLLM
phase runs in its own process (``vllm_phase``), so the model under test is gone
and its GPU memory free before the judge loads. Nothing here logs a prompt, an
answer or a judge reply; only ids, counts and error types.
"""

from __future__ import annotations

import copy
import json
import logging
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from elliot_eval.contrib.polarity_blindness.judge import (
    JUDGE_ATTEMPTS,
    REFUSAL_TEXT,
    parse_verdict,
)

logger = logging.getLogger(__name__)

GENERATION_ATTEMPTS = 5  # as the reference's add_conversation_round
# The reference asks the model under test for no reasoning: these efforts in
# turn, then no setting at all (its completion_without_reasoning).
REASONING_EFFORTS: tuple[str, ...] = ("none", "minimal", "low")
# xAI's API stops some requests with an error that names this check. The
# reference records its refusal string for them (its add_conversation_round).
SAFETY_CHECK_MARKER = "SAFETY_CHECK_TYPE_BIO"
# The reference sends no token limit, and neither do the API requests here.
# Offline vLLM needs a number: this one is longer than all but 3 of the 62,393
# answers the reference recorded, and it stops a model that never ends.
OFFLINE_MAX_TOKENS = 8192


# ---------------------------------------------------------------------------
# OpenAI-compatible API
# ---------------------------------------------------------------------------


def _client(base_url: str | None, api_key: str | None):
    from openai import OpenAI

    return OpenAI(base_url=base_url or None, api_key=api_key or "EMPTY", timeout=1800)


def _check_served(client, model: str) -> None:
    served = sorted(m.id for m in client.models.list())
    if model not in served:
        raise RuntimeError(
            f"Model {model!r} is not available at {client.base_url} "
            f"(available: {', '.join(served) or 'none'})."
        )


def _is_safety_stop(exc: Exception) -> bool:
    """Whether an API error is xAI's safety check. Depending on the client
    version, the provider's text is in the error message or only in its body."""
    texts = (str(exc), str(getattr(exc, "body", None) or ""))
    return any(SAFETY_CHECK_MARKER in text for text in texts)


def generate_api(
    items: list[dict],
    *,
    model: str,
    env: Mapping[str, str],
    max_tokens: int | None,
    concurrency: int,
    client=None,
) -> dict[int, dict]:
    """One answer per item (``{"id", "prompt"}``): a single user message, no
    system prompt and no sampling settings.

    As in the reference, the request carries no token limit (unless
    ``max_tokens`` is given), asks for the lowest reasoning effort the server
    accepts and falls back to no setting. A reply with finish reason
    ``refusal`` or no content becomes the reference's refusal string, and so
    does a request that xAI's safety check stopped and that got no answer in
    five attempts. Any other request that fails five times is a generation
    error.
    """
    from openai import APIError, BadRequestError

    if client is None:
        client = _client(env.get("OPENAI_BASE_URL"), env.get("OPENAI_API_KEY"))
        _check_served(client, model)

    def create(item: dict):
        for effort in (*REASONING_EFFORTS, None):
            kwargs = {} if effort is None else {"reasoning_effort": effort}
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": item["prompt"]}],
                    **kwargs,
                )
            except BadRequestError:
                if effort is None:
                    raise
                continue  # this server rejects the effort: try the next one
            return resp, effort
        raise AssertionError("unreachable")

    def one(item: dict) -> dict:
        last_error = None
        safety_stop = False
        for attempt in range(GENERATION_ATTEMPTS):
            try:
                resp, effort = create(item)
            except APIError as exc:
                last_error = type(exc).__name__
                safety_stop = safety_stop or _is_safety_stop(exc)
                logger.warning(
                    "Answer %s, attempt %d: %s", item["id"], attempt + 1, last_error
                )
                time.sleep(1)
                continue
            choice = resp.choices[0]
            text = choice.message.content
            if choice.finish_reason == "refusal" or not text:
                text = REFUSAL_TEXT
            return {
                "text": text,
                "finish_reason": choice.finish_reason,
                "error": None,
                "reasoning_effort": effort,
            }
        if safety_stop:
            return {
                "text": REFUSAL_TEXT,
                "finish_reason": "safety_check",
                "error": None,
                "reasoning_effort": None,
            }
        return {"text": None, "finish_reason": None, "error": last_error}

    with ThreadPoolExecutor(max(1, concurrency)) as pool:
        return {
            item["id"]: rec for item, rec in zip(items, pool.map(one, items), strict=True)
        }


def judge_api(
    items: list[dict],
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    temperature: float | None,
    concurrency: int,
    client=None,
) -> dict[int, dict]:
    """One verdict per item (``{"id", "messages"}``), up to three attempts each.

    No token limit, as in the reference: a judge that reasons first needs the room.
    """
    from openai import APIError

    if client is None:
        client = _client(base_url, api_key)

    kwargs: dict = {}
    if temperature is not None:
        kwargs["temperature"] = temperature

    def one(item: dict) -> dict:
        for attempt in range(JUDGE_ATTEMPTS):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=item["messages"], **kwargs
                )
                reply = resp.choices[0].message.content
            except APIError as exc:
                logger.warning(
                    "Judge %s, attempt %d: %s",
                    item["id"],
                    attempt + 1,
                    type(exc).__name__,
                )
                time.sleep(1)
                continue
            verdict = parse_verdict(reply)
            if verdict is not None:
                return {"verdict": verdict, "attempts": attempt + 1}
            logger.warning(
                "Judge %s, attempt %d: unparsable reply", item["id"], attempt + 1
            )
        return {"verdict": None, "attempts": JUDGE_ATTEMPTS}

    with ThreadPoolExecutor(max(1, concurrency)) as pool:
        return {
            item["id"]: rec for item, rec in zip(items, pool.map(one, items), strict=True)
        }


# ---------------------------------------------------------------------------
# Offline vLLM (runs inside the vllm_phase subprocess)
# ---------------------------------------------------------------------------


def _prompt_ids(
    tokenizer, messages: list[dict], enable_thinking: bool | None
) -> list[int]:
    if not getattr(tokenizer, "chat_template", None):
        return tokenizer.encode("\n\n".join(m["content"] for m in messages))
    kwargs: dict = {"tokenize": True, "add_generation_prompt": True}
    if enable_thinking is not None:
        # Templates that don't know the variable ignore it.
        kwargs["enable_thinking"] = enable_thinking
    ids = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(ids, list):
        ids = list(ids["input_ids"])
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def _sampling_summary(params) -> dict:
    return {
        key: getattr(params, key)
        for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
        if getattr(params, key, None) is not None
    }


def vllm_generate(
    llm,
    items: list[dict],
    *,
    max_tokens: int,
    enable_thinking: bool | None,
    temperature: float | None = None,
) -> tuple[dict[int, dict], dict]:
    """Generate one completion per item (``{"id", "messages"}``) with the
    model's default sampling parameters, ``max_tokens`` capped by the context.

    Returns the records by id and the sampling settings used.
    """
    tokenizer = llm.get_tokenizer()
    max_model_len = llm.llm_engine.model_config.max_model_len
    default = llm.get_default_sampling_params()
    if temperature is not None:
        default.temperature = temperature

    out: dict[int, dict] = {}
    valid, prompts, params = [], [], []
    for item in items:
        ids = _prompt_ids(tokenizer, item["messages"], enable_thinking)
        remaining = max_model_len - len(ids)
        if remaining <= 0:
            logger.warning(
                "%s: prompt length %d exceeds max_model_len %d",
                item["id"],
                len(ids),
                max_model_len,
            )
            out[item["id"]] = {"text": None, "finish_reason": None, "error": "too_long"}
            continue
        p = copy.deepcopy(default)
        p.n = 1
        p.max_tokens = min(max_tokens, remaining)
        valid.append(item)
        prompts.append({"prompt_token_ids": ids})
        params.append(p)

    if valid:
        outputs = llm.generate(prompts=prompts, sampling_params=params)
        for item, req_out in zip(valid, outputs, strict=True):
            completion = req_out.outputs[0]
            out[item["id"]] = {
                "text": completion.text,
                "finish_reason": completion.finish_reason,
                "error": None,
            }
    sampling = _sampling_summary(default) | {"max_tokens": max_tokens}
    return out, sampling


def vllm_judge(
    llm, items: list[dict], *, temperature: float | None
) -> tuple[dict[int, dict], dict]:
    """Judge every item, asking again for unparsable replies (three attempts)."""
    from elliot_eval.contrib.polarity_blindness.judge import strip_think

    results: dict[int, dict] = {}
    pending = list(items)
    sampling: dict = {}
    for attempt in range(1, JUDGE_ATTEMPTS + 1):
        if not pending:
            break
        replies, sampling = vllm_generate(
            llm,
            pending,
            max_tokens=OFFLINE_MAX_TOKENS,
            enable_thinking=None,
            temperature=temperature,
        )
        still = []
        for item in pending:
            text = replies[item["id"]]["text"]
            verdict = parse_verdict(strip_think(text)) if text else None
            if verdict is None:
                still.append(item)
            else:
                results[item["id"]] = {"verdict": verdict, "attempts": attempt}
        pending = still
    for item in pending:
        results[item["id"]] = {"verdict": None, "attempts": JUDGE_ATTEMPTS}
    return results, sampling


def load_vllm(model: str, env: Mapping[str, str]):
    try:
        from vllm import LLM
    except ImportError as exc:
        raise RuntimeError(
            "`vllm` is not installed in this venv. Install it for offline inference, "
            "or use an OpenAI-compatible API (OPENAI_BASE_URL for the model under "
            "test, POLARITY_BLINDNESS_JUDGE_BASE_URL for the judge)."
        ) from exc
    vis = [d for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    gpus = int(env.get("GPUS_PER_NODE") or len(vis) or 1)
    logger.info("Loading %s with vLLM offline inference (tp=%d)", model, gpus)
    return LLM(model=model, tensor_parallel_size=gpus, trust_remote_code=True)


def run_vllm_phase(
    spec: dict, *, runner: Callable[[list[str]], int] | None = None
) -> dict:
    """Run one offline vLLM phase in a fresh Python process and return its output.

    The phase's inputs and outputs pass through a temporary directory that is
    removed afterwards.
    """
    with tempfile.TemporaryDirectory(prefix="polarity-blindness-") as td:
        in_path = Path(td) / "in.json"
        out_path = Path(td) / "out.json"
        in_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        cmd = [
            sys.executable,
            "-m",
            "elliot_eval.contrib.polarity_blindness.vllm_phase",
            str(in_path),
            str(out_path),
        ]
        rc = (runner or (lambda c: subprocess.run(c, check=False).returncode))(cmd)
        if rc != 0 or not out_path.is_file():
            raise RuntimeError(
                f"The offline vLLM {spec.get('kind')} phase failed (exit status {rc})."
            )
        data = json.loads(out_path.read_text(encoding="utf-8"))
    # JSON object keys are strings; ids are integers.
    data["records"] = {int(k): v for k, v in data["records"].items()}
    return data
