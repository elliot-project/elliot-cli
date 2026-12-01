"""Loading NotSoTiny problems from the CVDP dataset JSONL in the HF cache.

The login node downloads it before submission (the task's ``hf_dataset_files``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

RELEASE_FILES: dict[str, str] = {
    "notsotiny_25_12": "NotSoTiny-25-12-CVDP/NotSoTiny-25-12-cvdp.jsonl",
    "notsotiny_26_07": "NotSoTiny-26-07-CVDP/NotSoTiny-26-07-cvdp.jsonl",
}


@dataclass(frozen=True)
class Problem:
    id: str
    shuttle: str
    prompt: str
    # Harness files keyed by their path inside the eval container
    # (src/input_project.v, src/golden_solution.v, scripts/run_equiv_check.sh, ...).
    harness_files: dict[str, str] = field(repr=False)
    categories: tuple[str, ...] = ()


def release_path(task: str) -> Path:
    """The release JSONL in the HF cache (``.../snapshots/<commit>/<file>``)."""
    from huggingface_hub import hf_hub_download

    repo, filename = RELEASE_FILES[task].split("/")
    return Path(
        hf_hub_download(
            f"HPAI-BSC/{repo}", filename, repo_type="dataset", local_files_only=True
        )
    )


def load_problems(
    task: str, limit: int | None = None, shuttles: set[str] | None = None
) -> list[Problem]:
    """Read a release's JSONL, keeping only ``shuttles`` (all when None);
    ``limit`` then keeps the first N of those."""
    problems: list[Problem] = []
    with open(release_path(task), encoding="utf-8") as f:
        for line in f:
            if limit is not None and len(problems) >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            # Task IDs start with the shuttle: "ttsky26b-<project>-task_<module>_<n>".
            shuttle = row["id"].split("-", 1)[0]
            if shuttles is not None and shuttle not in shuttles:
                continue
            problems.append(
                Problem(
                    id=row["id"],
                    shuttle=shuttle,
                    prompt=row["input"]["prompt"],
                    harness_files=dict(row["harness"]["files"]),
                    categories=tuple(row.get("categories") or ()),
                )
            )
    return problems
