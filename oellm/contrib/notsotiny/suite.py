"""NotSoTiny contrib suite: OpenAI-compatible inference and CVDP harness scoring."""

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


def _pass_rates(scores: list[tuple[bool, bool]]) -> dict[str, float]:
    n = len(scores)
    return {
        "syntax_pass@1": sum(s for s, _ in scores) / n,
        "equiv_pass@1": sum(e for _, e in scores) / n,
    }


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate a NotSoTiny release against an OpenAI-compatible endpoint."""
    from openai import BadRequestError, OpenAI

    from oellm.contrib.notsotiny.data import load_problems, release_path
    from oellm.contrib.notsotiny.scoring import extract_code, score

    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(TASKS)}.")

    sif = env.get("NOTSOTINY_EVAL_SIF", "")
    if not sif:
        raise RuntimeError("NOTSOTINY_EVAL_SIF must point to the eval Singularity image.")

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

    limit_raw = env.get("LIMIT", "").strip()
    shuttles_raw = env.get("NOTSOTINY_SHUTTLES", "").strip()
    shuttles = {s.strip() for s in shuttles_raw.split(",") if s.strip()} or None

    data_path = release_path(task)
    problems = load_problems(data_path, int(limit_raw) if limit_raw else None, shuttles)
    if not problems:
        raise RuntimeError(f"No problems selected (NOTSOTINY_SHUTTLES={shuttles_raw!r}).")

    revision = (
        data_path.parent.name
        if data_path.parent.parent.name == "snapshots"
        else "unknown"
    )
    logger.info(
        "NotSoTiny %s: %d problems (shuttles=%s, revision=%s), endpoint=%s, model=%s",
        task,
        len(problems),
        shuttles_raw or "all",
        revision,
        client.base_url,
        model_path,
    )

    root = Path(
        env.get("NOTSOTINY_GENERATIONS_DIR")
        or Path(env.get("EVAL_OUTPUT_DIR") or output_path.parent) / "notsotiny"
    )
    base = root / TASKS[task].repo_name / _model_dir(model_path)
    generations = _load_generations(base, {p.shuttle for p in problems})
    todo = [p for p in problems if p.id not in generations]
    logger.info(
        "Generations in %s: %d stored, %d to generate",
        base,
        len(problems) - len(todo),
        len(todo),
    )

    lock = threading.Lock()

    def generate(problem) -> dict:
        try:
            resp = client.chat.completions.create(
                model=model_path,
                messages=[{"role": "user", "content": problem.prompt}],
                n=1,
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
        path = base / problem.shuttle / "generations.jsonl"
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record

    concurrency = int(env.get("NOTSOTINY_CONCURRENCY") or 32)
    with ThreadPoolExecutor(concurrency) as pool:
        for record in pool.map(generate, todo):
            generations[record["id"]] = record
    logger.info("Generation done; scoring %d problems", len(problems))

    def score_one(problem) -> tuple[bool, bool]:
        completions = generations[problem.id]["completions"]
        if not completions:
            return False, False
        return score(problem, extract_code(completions[0]), sif)

    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 8
    with ThreadPoolExecutor(workers) as pool:
        all_scores = list(pool.map(score_one, problems))

    by_shuttle: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for problem, sc in zip(problems, all_scores, strict=True):
        by_shuttle[problem.shuttle].append(sc)

    selected = [generations[p.id] for p in problems]
    metrics: dict[str, float] = _pass_rates(all_scores)
    for shuttle, scores in sorted(by_shuttle.items()):
        metrics.update({f"{m}_{shuttle}": v for m, v in _pass_rates(scores).items()})
    metrics["n_problems"] = len(problems)
    metrics["n_rejected_requests"] = sum(g["error"] is not None for g in selected)
    metrics["n_truncated_samples"] = sum(
        r == "length" for g in selected for r in g["finish_reasons"]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name_or_path": model_path,
                "results": {task: metrics},
                "configs": {
                    task: {
                        "num_fewshot": n_shot,
                        "dataset_revision": revision,
                        "shuttles": sorted(by_shuttle),
                        "n_samples": 1,
                        "generations_dir": str(base),
                    }
                },
            },
            f,
            indent=2,
        )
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
