"""NotSoTiny contrib suite (both OpenAI and vLLM inference)

@inproceedings{9.1145/3770743.3804379,
    author = {Ghorab, Razine Moundir and Parisi, Emanuele and Gutierrez, Cristian. and Alberti-Binimelis, Miquel and Moreto, Miquel and Garcia-Gasulla, Dario and Kestor, Gokcen},
    title = {NotSoTiny: A Large, Living Benchmark for RTL Code Generation},
    year = {2026},
    isbn = {9798400722547},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    url = {https://doi.org/10.1145/3770743.3804379},
    doi = {10.1145/3770743.3804379},
    booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference},
    articleno = {176},
    numpages = {7},
    location = {Long Beach, CA, USA},
    series = {DAC '26}
}
"""

from __future__ import annotations

import logging
from pathlib import Path

from oellm.contrib.notsotiny.task import SUITE_NAME, TASKS

logger = logging.getLogger(__name__)

CLUSTER_ENV_VARS = ["NOTSOTINY_DATA_DIR", "NOTSOTINY_EVAL_SIF"]

# One sample per problem. No sampling parameters are sent, so the server's
# defaults apply (vLLM: the model's generation_config.json).
N_SAMPLES = 1
KS = (1,)

TASK_GROUPS: dict = {
    "task_metrics": {t.engine_task_name: t.primary_metric for t in TASKS.values()},
    "task_groups": {
        **{
            t.task_group_name: {
                "suite": SUITE_NAME,
                "n_shots": t.n_shots,
                "description": t.description,
                "tasks": [{"task": t.engine_task_name}],
            }
            for t in TASKS.values()
        },
        "notsotiny": {
            "suite": SUITE_NAME,
            "n_shots": [0],
            "description": "Every NotSoTiny release (25-12 and 26-07).",
            "tasks": [{"task": t.engine_task_name} for t in TASKS.values()],
        },
    },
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
    """Evaluate one release against an OpenAI-compatible endpoint (a vLLM
    server or a hosted API) at OPENAI_BASE_URL. ``max_tokens`` is never sent,
    so the server's default applies (vLLM: ``max_model_len - prompt_tokens``).
    """
    import json
    import os
    import threading
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    from openai import BadRequestError, OpenAI

    from oellm.contrib.notsotiny.data import (
        RELEASE_FILES,
        dataset_revision,
        load_problems,
    )
    from oellm.contrib.notsotiny.scoring import extract_code, pass_at_k, score

    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Expected one of {sorted(TASKS)}.")

    # Fail on configuration before any request is sent.
    data_dir = env.get("NOTSOTINY_DATA_DIR", "")
    if not data_dir:
        raise RuntimeError(
            "NOTSOTINY_DATA_DIR must point at the cloned NotSoTiny-*-CVDP repos."
        )
    sif = env.get("NOTSOTINY_EVAL_SIF", "")
    if not sif:
        raise RuntimeError(
            "NOTSOTINY_EVAL_SIF must point at the eval image (iverilog + yosys)."
        )
    # A vLLM server started without --api-key accepts any key. Long generations
    # (no max_tokens) can take well over the client's default 10 minutes.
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
    problems = load_problems(
        data_dir, task, int(limit_raw) if limit_raw else None, shuttles
    )
    if not problems:
        raise RuntimeError(f"No problems selected (NOTSOTINY_SHUTTLES={shuttles_raw!r}).")
    revision = dataset_revision(data_dir, task)
    logger.info(
        "NotSoTiny %s: %d problems (shuttles %s, dataset revision %s), endpoint %s, model %s",
        task,
        len(problems),
        shuttles_raw or "all",
        revision,
        client.base_url,
        model_path,
    )

    # Generations are stored as they arrive, under
    # <root>/<dataset>/<model>/<shuttle>/, so a job that is killed (e.g. by its
    # time limit) loses no answer already received: a relaunch skips stored
    # problems.
    root = Path(
        env.get("NOTSOTINY_GENERATIONS_DIR")
        or Path(env.get("EVAL_OUTPUT_DIR") or output_path.parent) / "notsotiny"
    )
    model_dir = (
        Path(model_path).name
        if os.path.isabs(model_path)
        else model_path.replace("/", "__")
    )
    base = root / RELEASE_FILES[task].split("/")[0] / model_dir
    lock = threading.Lock()

    def store(shuttle: str, record: dict) -> None:
        path = base / shuttle / "generations.jsonl"
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def stored() -> list[dict]:
        records = []
        for shuttle in {p.shuttle for p in problems}:
            path = base / shuttle / "generations.jsonl"
            if path.exists():
                for line in path.read_text().splitlines():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # last line cut off by a killed job
        return records

    # 1. Generation: one chat request per problem, N_SAMPLES choices each.
    # max_tokens is not sent; a prompt longer than the context is rejected by
    # the server (400) and counts as failed samples.
    def generate(problem):
        try:
            resp = client.chat.completions.create(
                model=model_path,
                messages=[{"role": "user", "content": problem.prompt}],
                n=N_SAMPLES,
            )
            gen = {
                "error": None,
                "completions": [c.message.content or "" for c in resp.choices],
                "finish_reasons": [c.finish_reason for c in resp.choices],
            }
        except BadRequestError as e:
            logger.warning("%s: request rejected: %s", problem.id, e)
            gen = {"error": str(e), "completions": [], "finish_reasons": []}
        record = {"id": problem.id, **gen}
        store(problem.shuttle, record)
        return record

    generations = {r["id"]: r for r in stored()}
    todo = [p for p in problems if p.id not in generations]
    logger.info(
        "Generations in %s: %d stored, %d to generate",
        base,
        len(problems) - len(todo),
        len(todo),
    )
    concurrency = int(env.get("NOTSOTINY_CONCURRENCY") or 32)
    with ThreadPoolExecutor(concurrency) as pool:
        for record in pool.map(generate, todo):
            generations[record["id"]] = record
    logger.info("Generation done; scoring %d problems", len(problems))

    # 2. Scoring: every sample through the record's own harness. Not stored:
    # it is cheap next to generation, and the result file holds the scores.
    jobs = [
        (problem, extract_code(text))
        for problem in problems
        for text in generations[problem.id]["completions"]
    ]
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 8
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda j: score(j[0], j[1], sif), jobs))
    per_problem: dict[str, list[dict]] = defaultdict(list)
    for (problem, _), result in zip(jobs, results, strict=True):
        per_problem[problem.id].append(result)

    # 3. Metrics, overall and per shuttle. Missing samples (rejected requests)
    # count as failures: every problem is scored over N_SAMPLES.
    by_shuttle: dict[str, list[list[dict]]] = defaultdict(list)
    for problem in problems:
        by_shuttle[problem.shuttle].append(per_problem[problem.id])

    def rates(groups: list[list[dict]]) -> dict[str, float]:
        out = {}
        for check in ("syntax", "equiv"):
            for k in KS:
                vals = [
                    pass_at_k(N_SAMPLES, sum(s[check] for s in samples), k)
                    for samples in groups
                ]
                out[f"{check}_pass@{k}"] = sum(vals) / len(vals)
        return out

    selected = [generations[p.id] for p in problems]
    metrics: dict[str, float] = rates([per_problem[p.id] for p in problems])
    for shuttle, groups in sorted(by_shuttle.items()):
        metrics.update({f"{m}_{shuttle}": v for m, v in rates(groups).items()})
    metrics["n_problems"] = len(problems)
    metrics["n_rejected_requests"] = sum(g["error"] is not None for g in selected)
    metrics["n_truncated_samples"] = sum(
        r == "length" for g in selected for r in g["finish_reasons"]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(
            {
                "model_name_or_path": model_path,
                "results": {task: metrics},
                "configs": {
                    task: {
                        "num_fewshot": n_shot,
                        "dataset_revision": revision,
                        "shuttles": sorted(by_shuttle),
                        "n_samples": N_SAMPLES,
                        "generations_dir": str(base),
                    }
                },
            },
            f,
            indent=2,
        )
    logger.info(
        "NotSoTiny %s: %s",
        task,
        {k: metrics[k] for k in ("syntax_pass@1", "equiv_pass@1")},
    )


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it is this suite's output, else return None."""
    results = data.get("results", {})
    if not isinstance(results, dict):
        return None
    for task_name, task_results in results.items():
        if task_name not in TASKS or not isinstance(task_results, dict):
            continue
        if "equiv_pass@1" not in task_results:
            continue
        model_id = data.get("model_name_or_path", "unknown")
        n_shot = data.get("configs", {}).get(task_name, {}).get("num_fewshot", 0)
        metrics = {k: v for k, v in task_results.items() if isinstance(v, (int, float))}
        return model_id, task_name, int(n_shot), metrics
    return None
