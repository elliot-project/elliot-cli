"""NotSoTiny contrib suite: offline vLLM or OpenAI-compatible inference + CVDP scoring."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from oellm.contrib.notsotiny.task import (
    SUITE_NAME as SUITE_NAME,
)
from oellm.contrib.notsotiny.task import (
    TASKS,
    NotSoTiny2512Task,
    NotSoTiny2607Task,
)

logger = logging.getLogger(__name__)

CLUSTER_ENV_VARS = ["NOTSOTINY_EVAL_SIF"]

DEFAULT_N_SAMPLES = 5
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.95

TASK_GROUPS: dict = {"task_metrics": {}, "task_groups": {}}
for _task_cls in (NotSoTiny2512Task, NotSoTiny2607Task):
    _tg = _task_cls.to_task_groups_dict()
    TASK_GROUPS["task_metrics"].update(_tg.get("task_metrics", {}))
    TASK_GROUPS["task_groups"].update(_tg.get("task_groups", {}))


def _model_dir(model_path: str) -> str:
    return (
        Path(model_path).name
        if os.path.isabs(model_path)
        else model_path.replace("/", "__")
    )


def _load_generations(base: Path, shuttles: set[str]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for shuttle in shuttles:
        path = base / shuttle / "generations.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    records[rec["id"]] = rec
                except json.JSONDecodeError:
                    pass  # truncated trailing line from a killed job
    return records


def _append_generation(base: Path, shuttle: str, record: dict) -> None:
    path = base / shuttle / "generations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _pass_rates(
    groups: list[list[tuple[bool, bool]]], n_samples: int
) -> dict[str, float]:
    denom = len(groups) * n_samples
    return {
        "syntax_pass@1": sum(s for g in groups for s, _ in g) / denom,
        "equiv_pass@1": sum(e for g in groups for _, e in g) / denom,
    }


def _prompt_ids(tokenizer, prompt: str) -> list[int]:
    if not getattr(tokenizer, "chat_template", None):
        return tokenizer.encode(prompt)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if not isinstance(ids, list):
        ids = list(ids["input_ids"])
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def _generate_openai(
    todo: list,
    *,
    model_path: str,
    base: Path,
    n_samples: int,
    temperature: float,
    top_p: float,
    env: dict[str, str],
) -> dict[str, dict]:
    from openai import BadRequestError, OpenAI

    client = OpenAI(
        base_url=env.get("OPENAI_BASE_URL"),
        api_key=env.get("OPENAI_API_KEY") or "EMPTY",
        timeout=3 * 3600,
    )
    served = sorted(m.id for m in client.models.list())
    if model_path not in served:
        raise RuntimeError(
            f"Model {model_path!r} is not available at {client.base_url} "
            f"(available: {', '.join(served) or 'none'})."
        )

    concurrency = int(env.get("NOTSOTINY_CONCURRENCY") or 32)
    lock = threading.Lock()

    def generate(problem) -> dict:
        try:
            resp = client.chat.completions.create(
                model=model_path,
                messages=[{"role": "user", "content": problem.prompt}],
                n=n_samples,
                temperature=temperature,
                top_p=top_p,
            )
            record = {
                "id": problem.id,
                "error": None,
                "completions": [c.message.content or "" for c in resp.choices],
                "finish_reasons": [c.finish_reason for c in resp.choices],
            }
        except BadRequestError as e:
            logger.warning("%s: request rejected: %s", problem.id, e)
            record = {
                "id": problem.id,
                "error": str(e),
                "completions": [],
                "finish_reasons": [],
            }
        with lock:
            _append_generation(base, problem.shuttle, record)
        return record

    with ThreadPoolExecutor(concurrency) as pool:
        return {rec["id"]: rec for rec in pool.map(generate, todo)}


def _generate_offline_vllm(
    todo: list,
    *,
    model_path: str,
    base: Path,
    n_samples: int,
    temperature: float,
    top_p: float,
    env: dict[str, str],
) -> dict[str, dict]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "OPENAI_BASE_URL is not set and `vllm` is not installed in this venv "
            "(set OPENAI_BASE_URL or install vllm for offline inference)."
        ) from exc

    vis = [d for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    gpus = int(env.get("GPUS_PER_NODE") or len(vis) or 1)
    logger.info("Loading %s with vLLM offline inference (tp=%d)", model_path, gpus)
    llm = LLM(model=model_path, tensor_parallel_size=gpus, trust_remote_code=True)
    tokenizer = llm.get_tokenizer()
    max_model_len = llm.llm_engine.model_config.max_model_len

    out: dict[str, dict] = {}
    valid, prompts, params = [], [], []
    for problem in todo:
        ids = _prompt_ids(tokenizer, problem.prompt)
        remaining = max_model_len - len(ids)
        if remaining <= 0:
            msg = f"prompt length {len(ids)} exceeds max_model_len {max_model_len}"
            logger.warning("%s: %s", problem.id, msg)
            rec = {
                "id": problem.id,
                "error": msg,
                "completions": [],
                "finish_reasons": [],
            }
            _append_generation(base, problem.shuttle, rec)
            out[problem.id] = rec
            continue
        valid.append(problem)
        prompts.append({"prompt_token_ids": ids})
        params.append(
            SamplingParams(
                n=n_samples,
                temperature=temperature,
                top_p=top_p,
                max_tokens=remaining,
            )
        )

    if valid:
        outputs = llm.generate(prompts=prompts, sampling_params=params)
        for problem, req_out in zip(valid, outputs, strict=True):
            rec = {
                "id": problem.id,
                "error": None,
                "completions": [o.text for o in req_out.outputs],
                "finish_reasons": [o.finish_reason for o in req_out.outputs],
            }
            _append_generation(base, problem.shuttle, rec)
            out[problem.id] = rec
    return out


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate a NotSoTiny release via offline vLLM or an OpenAI-compatible API."""
    from oellm.contrib.notsotiny.data import load_problems, release_path
    from oellm.contrib.notsotiny.scoring import extract_code, score

    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(TASKS)}.")

    sif = env.get("NOTSOTINY_EVAL_SIF", "")
    if not sif:
        raise RuntimeError("NOTSOTINY_EVAL_SIF must point to the eval Singularity image.")

    limit_raw = env.get("LIMIT", "").strip()
    shuttles_raw = env.get("NOTSOTINY_SHUTTLES", "").strip()
    shuttles = {s.strip() for s in shuttles_raw.split(",") if s.strip()} or None
    n_samples = int(env.get("NOTSOTINY_N_SAMPLES", "").strip() or DEFAULT_N_SAMPLES)
    temperature = float(
        env.get("NOTSOTINY_TEMPERATURE", "").strip() or DEFAULT_TEMPERATURE
    )
    top_p = float(env.get("NOTSOTINY_TOP_P", "").strip() or DEFAULT_TOP_P)

    data_path = release_path(task)
    problems, total_problems = load_problems(
        data_path, int(limit_raw) if limit_raw else None, shuttles
    )
    if not problems:
        raise RuntimeError(f"No problems selected (NOTSOTINY_SHUTTLES={shuttles_raw!r}).")

    is_partial = len(problems) < total_problems
    if is_partial:
        logger.warning(
            "Partial NotSoTiny run (%d/%d problems, shuttles=%s, limit=%s); "
            "marking result as limited.",
            len(problems),
            total_problems,
            shuttles_raw or "all",
            limit_raw or "none",
        )

    revision = (
        data_path.parent.name
        if data_path.parent.parent.name == "snapshots"
        else "unknown"
    )
    root = Path(
        env.get("NOTSOTINY_GENERATIONS_DIR")
        or Path(env.get("EVAL_OUTPUT_DIR") or output_path.parent) / "notsotiny"
    )
    base = root / TASKS[task].repo_name / _model_dir(model_path)
    generations = _load_generations(base, {p.shuttle for p in problems})
    todo = [
        p
        for p in problems
        if p.id not in generations
        or (
            generations[p.id]["error"] is None
            and len(generations[p.id]["completions"]) < n_samples
        )
    ]
    logger.info(
        "NotSoTiny %s: %d/%d problems (shuttles=%s, revision=%s, %d stored, %d to generate)",
        task,
        len(problems),
        total_problems,
        shuttles_raw or "all",
        revision,
        len(problems) - len(todo),
        len(todo),
    )

    if todo:
        use_api = bool(
            env.get("OPENAI_BASE_URL", "").strip()
            or env.get("OPENAI_API_KEY", "").strip()
        )
        generate_fn = _generate_openai if use_api else _generate_offline_vllm
        generations.update(
            generate_fn(
                todo,
                model_path=model_path,
                base=base,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                env=env,
            )
        )
    logger.info("Generation done; scoring %d problems", len(problems))

    jobs = [
        (problem, extract_code(text))
        for problem in problems
        for text in generations[problem.id]["completions"][:n_samples]
    ]
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 8
    with ThreadPoolExecutor(workers) as pool:
        job_scores = list(pool.map(lambda j: score(j[0], j[1], sif), jobs))

    per_problem: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for (problem, _), sc in zip(jobs, job_scores, strict=True):
        per_problem[problem.id].append(sc)

    by_shuttle: dict[str, list[list[tuple[bool, bool]]]] = defaultdict(list)
    for problem in problems:
        by_shuttle[problem.shuttle].append(per_problem[problem.id])

    selected = [generations[p.id] for p in problems]
    metrics: dict[str, float] = _pass_rates(
        [per_problem[p.id] for p in problems], n_samples
    )
    for shuttle, groups in sorted(by_shuttle.items()):
        metrics.update(
            {f"{m}_{shuttle}": v for m, v in _pass_rates(groups, n_samples).items()}
        )
    metrics["n_problems"] = len(problems)
    metrics["n_rejected_requests"] = sum(g["error"] is not None for g in selected)
    metrics["n_truncated_samples"] = sum(
        r == "length" for g in selected for r in g["finish_reasons"]
    )

    payload: dict = {
        "model_name_or_path": model_path,
        "results": {task: metrics},
        "configs": {
            task: {
                "num_fewshot": n_shot,
                "dataset_revision": revision,
                "shuttles": sorted(by_shuttle),
                "partial": is_partial,
                "n_total_problems": total_problems,
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "generations_dir": str(base),
            }
        },
    }
    if is_partial:
        payload["config"] = {"limit": len(problems)}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(
        "NotSoTiny %s: syntax_pass@1=%.4f equiv_pass@1=%.4f",
        task,
        metrics["syntax_pass@1"],
        metrics["equiv_pass@1"],
    )


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if (
            task_name in TASKS
            and isinstance(task_results, dict)
            and "equiv_pass@1" in task_results
        ):
            model_id = data.get("model_name_or_path", "unknown")
            n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
            metrics = {
                k: v for k, v in task_results.items() if isinstance(v, (int, float))
            }
            return model_id, task_name, int(n_shot), metrics
    return None
