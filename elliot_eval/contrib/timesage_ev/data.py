"""The scenario data: the pinned Hugging Face dataset revision, as `schedule` cached it."""

from __future__ import annotations

from pathlib import Path

from elliot_eval.contrib.timesage_ev.task import (
    DATASET_REPO,
    DATASET_REVISION,
    SCENARIOS,
    TIER,
)


def scenario_dir(scenario_id: str) -> Path:
    """The scenario's folder (``<tier>/<domain>/<id>``) in the dataset snapshot.

    On a compute node HF_HUB_OFFLINE=1, so this only looks the files up in the
    cache that `schedule` filled on the login node.
    """
    from huggingface_hub import snapshot_download

    domain = SCENARIOS[scenario_id]
    try:
        root = snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=[f"{TIER}/{domain}/{scenario_id}/*"],
        )
    except Exception as exc:  # noqa: BLE001 - offline and not cached, or no network
        raise RuntimeError(
            f"TimeSage-EV data for {scenario_id} ({DATASET_REPO} at revision "
            f"{DATASET_REVISION[:10]}) is not in the Hugging Face cache and could not "
            f"be downloaded ({type(exc).__name__}). `elliot-eval schedule` downloads "
            "it before submitting the jobs."
        ) from exc
    path = Path(root) / TIER / domain / scenario_id
    if not (path / "instances").is_dir():
        raise RuntimeError(
            f"TimeSage-EV data for {scenario_id} is missing from {root}; "
            "`elliot-eval schedule` downloads it before submitting the jobs."
        )
    return path


def periods(path: Path) -> list[str]:
    """The scenario's periods in chronological order, as the reference lists them."""
    inst = path / "instances"
    return sorted(p.name for p in inst.iterdir() if p.is_dir())
