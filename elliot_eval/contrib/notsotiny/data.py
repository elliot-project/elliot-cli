"""Load NotSoTiny CVDP problems from the local HF cache."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from elliot_eval.contrib.notsotiny.task import TASKS


@dataclass(frozen=True)
class Problem:
    id: str
    shuttle: str
    prompt: str
    harness_files: dict[str, str] = field(repr=False)


def release_path(task: str) -> Path:
    from huggingface_hub import hf_hub_download

    spec = TASKS[task]
    return Path(
        hf_hub_download(
            spec.repo_id,
            spec.jsonl_filename,
            repo_type="dataset",
            local_files_only=True,
        )
    )


def load_problems(
    path: Path, limit: int | None = None, shuttles: set[str] | None = None
) -> tuple[list[Problem], int]:
    problems: list[Problem] = []
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            if limit is not None and len(problems) >= limit:
                continue
            row = json.loads(line)
            shuttle = row["id"].split("-", 1)[0]
            if shuttles is not None and shuttle not in shuttles:
                continue
            problems.append(
                Problem(
                    id=row["id"],
                    shuttle=shuttle,
                    prompt=row["input"]["prompt"],
                    harness_files=dict(row["harness"]["files"]),
                )
            )
    return problems, total
