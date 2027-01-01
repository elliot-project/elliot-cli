"""The TimeSage-EV runner from a local clone of the reference repository.

The suite does not copy any of the reference code: it runs the reference's own
``evsandbox episode`` command with the reference's own Python environment, and
reads the files that command writes.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from elliot_eval.contrib.timesage_ev.task import REFERENCE_COMMIT, TIER

logger = logging.getLogger(__name__)

# Files a usable clone must have.
REQUIRED_FILES = (
    "evsandbox/evsandbox/cli.py",
    "evsandbox/evsandbox/runner.py",
    "evbench/engine/tasks.py",
    "evbench/evaluator/judge.py",
    "agents/smolagents_agent/smolagents_agent/worker.py",
)

# The experiment name inside the run's own output folder.
TARGET = "elliot"

# The reference writes every run to <repo>/exp. This runs its CLI unchanged,
# with that one constant pointed at the run's own folder instead.
_ENTRY = (
    "import sys\n"
    "from pathlib import Path\n"
    "import evsandbox.runner as runner\n"
    "import evsandbox.cli as cli\n"
    "runner.EXP_ROOT = cli.EXP_ROOT = Path(sys.argv[1])\n"
    "sys.exit(cli.main(sys.argv[2:]))\n"
)

_CLONE_HINT = (
    "Clone the reference repository at the tested commit and install its "
    "environment:\n"
    "  git clone https://github.com/TimeSage-Series/TimeSage-EV /path/to/TimeSage-EV\n"
    f"  git -C /path/to/TimeSage-EV checkout {REFERENCE_COMMIT}\n"
    "  cd /path/to/TimeSage-EV && uv sync\n"
    "then set TIMESAGE_EV_DIR=/path/to/TimeSage-EV."
)


@dataclass
class Upstream:
    root: Path
    python: str
    commit: str | None


def _git_head(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def python_for(root: Path, env: Mapping[str, str]) -> Path:
    raw = (env.get("TIMESAGE_EV_PYTHON") or "").strip()
    return Path(raw).expanduser() if raw else root / ".venv" / "bin" / "python"


def check_clone(env: Mapping[str, str]) -> tuple[Path, Path]:
    """The clone and its Python, or a ValueError that says how to set them up."""
    raw = (env.get("TIMESAGE_EV_DIR") or "").strip()
    if not raw:
        raise ValueError(f"TIMESAGE_EV_DIR is not set. {_CLONE_HINT}")
    root = Path(raw).expanduser().resolve()
    missing = [f for f in REQUIRED_FILES if not (root / f).is_file()]
    if missing:
        raise ValueError(
            f"{root} is not a TimeSage-EV clone (missing {', '.join(missing)}). "
            f"{_CLONE_HINT}"
        )
    python = python_for(root, env)
    if not python.exists():
        raise ValueError(
            f"No Python environment for TimeSage-EV at {python}: run `uv sync` in "
            "the clone, or set TIMESAGE_EV_PYTHON to an interpreter that has its "
            "packages (evbench, evsandbox, smolagents_agent)."
        )
    return root, python


def locate(env: Mapping[str, str]) -> Upstream:
    """Check the clone, its commit and its Python environment."""
    try:
        root, python = check_clone(env)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None
    probe = subprocess.run(
        [str(python), "-I", "-c", "import evsandbox.cli, smolagents_agent.worker"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if probe.returncode != 0:
        tail = "\n".join(probe.stderr.strip().splitlines()[-5:])
        raise RuntimeError(
            f"{python} cannot import the TimeSage-EV runner and agent:\n{tail}\n"
            "Run `uv sync` in the clone."
        )
    commit = _git_head(root)
    if commit != REFERENCE_COMMIT:
        logger.warning(
            "TimeSage-EV clone %s is at commit %s; this suite was tested with %s.",
            root,
            commit or "unknown",
            REFERENCE_COMMIT,
        )
    return Upstream(root=root, python=str(python), commit=commit)


def episode_command(
    up: Upstream, exp_root: Path, scenario_dir: Path, args: list[str]
) -> list[str]:
    """The reference's ``evsandbox episode`` for one scenario, writing to exp_root."""
    return [
        up.python,
        "-I",
        "-c",
        _ENTRY,
        str(exp_root),
        "episode",
        str(scenario_dir),
        "--target",
        TARGET,
        *args,
    ]


def run_episode(
    up: Upstream,
    exp_root: Path,
    scenario_dir: Path,
    args: list[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
) -> int:
    cmd = episode_command(up, exp_root, scenario_dir, args)
    exp_root.mkdir(parents=True, exist_ok=True)
    logger.info("Running the TimeSage-EV episode for %s", scenario_dir.name)
    return subprocess.run(
        cmd, cwd=str(cwd), env=dict(env), stdin=subprocess.DEVNULL
    ).returncode


@dataclass
class Episode:
    dir: Path
    scores: dict
    meta: dict
    config: dict


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} is not a JSON object.")
    return data


def read_episode(exp_root: Path, scenario_id: str) -> Episode:
    """The one episode the run wrote: its scores, metadata and the run settings."""
    found = sorted(
        p.parent
        # <target>/<model>/<tier>/<scenario>[.<stamp>]; any target, in case
        # TIMESAGE_EV_ARGS sets its own
        for p in exp_root.glob(f"*/*/{TIER}/*/episode_scores.json")
        if p.parent.name.split(".")[0] == scenario_id
    )
    if not found:
        raise RuntimeError(
            f"The TimeSage-EV runner wrote no episode for {scenario_id} under {exp_root}."
        )
    if len(found) > 1:
        raise RuntimeError(f"More than one TimeSage-EV episode under {exp_root}: {found}")
    episode_dir = found[0]
    config_path = episode_dir.parents[2] / "config.json"
    return Episode(
        dir=episode_dir,
        scores=_read_json(episode_dir / "episode_scores.json"),
        meta=_read_json(episode_dir / "episode_meta.json"),
        config=_read_json(config_path) if config_path.is_file() else {},
    )


def period_records(episode: Episode) -> list[dict]:
    """One record per played period: answer, report, scores and per-keypoint detail."""
    out = []
    for period in episode.scores.get("periods") or []:
        rec = dict(period)
        run_record = (
            episode.dir / "instances" / str(period.get("period")) / "run_record.json"
        )
        if run_record.is_file():
            data = _read_json(run_record)
            answer = data.get("structured_answer")
            report = data.get("report")
            if report is None and isinstance(answer, dict):
                report = answer.get("report")
            rec["report"] = report
        out.append(rec)
    return out
