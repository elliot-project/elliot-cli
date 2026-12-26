"""BoundingDocs contrib suite (https://huggingface.co/datasets/letxbe/BoundingDocs)."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SUITE_NAME = "boundingdocs"

CLUSTER_ENV_VARS: list[str] = []

from elliot_eval.contrib.boundingdocs.task import BoundingDocsTask  # noqa: E402

_TASK = BoundingDocsTask()

TASK_GROUPS: dict = BoundingDocsTask.to_task_groups_dict()


def detect_model_flags(model_path: str) -> str | None:
    """Delegate to BoundingDocsAdapter.to_contrib_flags()."""
    from elliot_eval.contrib.boundingdocs.adapter import BoundingDocsAdapter

    return BoundingDocsAdapter(model_path).to_contrib_flags()


def run(
    *,
    model_path: str,
    task: str,
    n_shot: int,
    output_path: Path,
    model_flags: str | None,
    env: dict[str, str],
) -> None:
    """Evaluate *task* and write a lmms-eval-compatible JSON to *output_path*."""
    if task != _TASK.engine_task_name:
        raise ValueError(f"Unknown task {task!r}. Expected {_TASK.engine_task_name!r}")

    import json

    from elliot_eval.contrib.boundingdocs.datasets import decode_page, load_samples
    from elliot_eval.contrib.boundingdocs.metrics import aggregate, score_prediction
    from elliot_eval.contrib.boundingdocs.runner import (
        MAX_NEW_TOKENS_VAR,
        generate_reply,
        read_max_new_tokens,
    )
    from elliot_eval.contrib.boundingdocs.subset import load_manifest
    from elliot_eval.contrib.docvqa2026.runner import (
        load_model,
        read_limit,
        resolve_device,
        write_results,
    )

    limit = read_limit(env)
    max_new_tokens = read_max_new_tokens(env)

    device = resolve_device()
    model, processor = load_model(model_path, device)

    samples = load_samples(load_manifest(), limit=limit)
    logger.info(
        "BoundingDocs: %d questions from %d sources",
        len(samples),
        len({s.source for s in samples}),
    )

    partial_path = output_path.parent / (output_path.stem + ".partial.jsonl")
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    hit_token_limit = 0
    with open(partial_path, "w") as partial:
        for i, sample in enumerate(samples, 1):
            raw, hit_limit = generate_reply(
                model,
                processor,
                sample.question,
                decode_page(sample),
                device,
                max_new_tokens,
            )
            hit_token_limit += hit_limit
            record = {
                "question_key": sample.question_key,
                "source": sample.source,
                "answer": sample.answer,
                "gt_box": list(sample.gt_box),
                **score_prediction(raw, sample.answer, sample.gt_box),
                "hit_token_limit": hit_limit,
                "raw": raw,
            }
            records.append(record)
            partial.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial.flush()
            if i % 10 == 0 or i == len(samples):
                logger.info("scored %d/%d questions", i, len(samples))

    metrics = aggregate(records)
    metrics["max_new_tokens"] = max_new_tokens
    metrics["n_hit_token_limit"] = hit_token_limit
    if hit_token_limit:
        logger.warning(
            "%d/%d replies were cut off at %s=%d before finishing",
            hit_token_limit,
            len(records),
            MAX_NEW_TOKENS_VAR,
            max_new_tokens,
        )
    if not metrics["valid_rate"]:
        logger.warning(
            "no reply carried both a 'content' and a four-number 'position': "
            "this measures instruction following, not document understanding"
        )

    write_results(output_path, model_path, task, n_shot, metrics)


def parse_results(data: dict) -> tuple[str, str, int, dict[str, float]] | None:
    """Claim *data* if it is this suite's output, else return None."""
    from elliot_eval.contrib.boundingdocs.runner import parse_suite_results

    return parse_suite_results(data, "boundingdocs")
