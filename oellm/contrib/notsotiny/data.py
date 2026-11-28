"""Loading NotSoTiny problems from a local clone of the CVDP dataset repos.

Expected layout of ``NOTSOTINY_DATA_DIR`` (plain ``git clone`` of each repo)::

    $NOTSOTINY_DATA_DIR/
    ├── NotSoTiny-25-12-CVDP/NotSoTiny-25-12-cvdp.jsonl
    └── NotSoTiny-26-07-CVDP/NotSoTiny-26-07-cvdp.jsonl
"""

from __future__ import annotations

import json
import subprocess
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


def release_path(data_dir: str | Path, task: str) -> Path:
    if task not in RELEASE_FILES:
        raise ValueError(
            f"Unknown NotSoTiny task {task!r}; expected one of {sorted(RELEASE_FILES)}"
        )
    path = Path(data_dir) / RELEASE_FILES[task]
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. NOTSOTINY_DATA_DIR must hold a clone of "
            f"HPAI-BSC/{RELEASE_FILES[task].split('/')[0]} (git lfs pull included)."
        )
    return path


def load_problems(
    data_dir: str | Path,
    task: str,
    limit: int | None = None,
    shuttles: set[str] | None = None,
) -> list[Problem]:
    """Read a release's JSONL, keeping only ``shuttles`` (all when None);
    ``limit`` then keeps the first N of those."""
    problems: list[Problem] = []
    with open(release_path(data_dir, task), encoding="utf-8") as f:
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


def dataset_revision(data_dir: str | Path, task: str) -> str | None:
    """Git commit of the release's clone, recorded so scores stay traceable."""
    repo = Path(data_dir) / RELEASE_FILES[task].split("/")[0]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None
