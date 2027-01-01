"""TimeSage-EV task definitions: one task per scenario of the easy tier."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from elliot_eval.core.base_task import BaseTask

SUITE_NAME = "timesage_ev"

# The commit of TimeSage-Series/TimeSage-EV this suite was tested with.
REFERENCE_COMMIT = "a960dfc7dbd2284d95e67f66cd52563caead004e"

# The scenario data (Hugging Face dataset), pinned to the revision tested.
DATASET_REPO = "TimeSage-Series/TimeSage-EV"
DATASET_REVISION = "7c5d00ffd662ce76b97362dd06afeb574cfd9da2"

TIER = "easy"

# Scenario id -> domain: the easy tier at REFERENCE_COMMIT, 24 periods each.
SCENARIOS: dict[str, str] = {
    "usda_cattle_on_feed_placements_yoy": "agriculture",
    "usda_chicken_layers_yoy_phase_monthly": "agriculture",
    "usda_cold_storage_butter_band_monthly": "agriculture",
    "usda_cold_storage_pork_band_monthly": "agriculture",
    "noaa_cpc_ao_monthly_phase": "climate",
    "noaa_cpc_mjo_phase_weekly": "climate",
    "noaa_cpc_oni_global_enso_phase": "climate",
    "noaa_cpc_pna_phase_monthly": "climate",
    "eia_refinery_utilization_band_weekly": "energy",
    "eia_us_commercial_crude_inventory_change_phase_weekly": "energy",
    "eia_wti_crude_oil_price_band_weekly": "energy",
    "cboe_vix_volatility_regime_state": "finance",
    "fred_sahm_rule_recession_state": "finance",
    "fred_us_dollar_index_band_weekly": "finance",
    "cdc_nwss_wastewater_covid_la_county": "healthcare",
    "cdc_us_rsv_positivity_seasonal_phase_weekly": "healthcare",
    "hhs_us_hospital_inpatient_occupancy_band_weekly": "healthcare",
    "bls_diesel_retail_price_band_weekly": "transportation",
    "bts_airline_load_factor_monthly": "transportation",
    "tsa_checkpoint_recovery_band_weekly": "transportation",
}

PRIMARY_METRIC = "mean_aggregate"

# Judge backends of the upstream evaluator, without its "mock" stubs.
JUDGE_BACKENDS: tuple[str, ...] = (
    "self_hosted",
    "anthropic",
    "claude_thinking",
    "claude_cli",
    "openrouter",
)


def task_name(scenario_id: str) -> str:
    return f"timesage_ev_{scenario_id}"


TASKS: dict[str, str] = {task_name(sid): sid for sid in SCENARIOS}


def judge_backend(env: Mapping[str, str]) -> str:
    return (env.get("TIMESAGE_EV_JUDGE_BACKEND") or "").strip() or "self_hosted"


def offline_judge_repo(env: Mapping[str, str]) -> str | None:
    """The judge's Hub repo when it is served with vLLM inside the job, else None.

    A judge behind an API needs nothing on disk, and a local checkpoint path
    is not something the scheduler can download.
    """
    if judge_backend(env) != "self_hosted":
        return None
    if (env.get("TIMESAGE_EV_JUDGE_BASE_URL") or "").strip():
        return None
    judge = (env.get("TIMESAGE_EV_JUDGE_MODEL") or "").strip()
    if not judge:
        return None
    path = Path(judge).expanduser()
    if path.is_absolute() or path.exists():
        return None
    return judge


class TimeSageEVTask(BaseTask):
    def __init__(self, scenario_id: str, env: Mapping[str, str] | None = None) -> None:
        if scenario_id not in SCENARIOS:
            raise ValueError(f"Unknown TimeSage-EV scenario {scenario_id!r}.")
        self.scenario_id = scenario_id
        self.domain = SCENARIOS[scenario_id]
        self._env = os.environ if env is None else env

    @property
    def name(self) -> str:
        return task_name(self.scenario_id)

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def task_group_name(self) -> str:
        return "timeseries-timesage-ev"

    @property
    def primary_metric(self) -> str:
        return PRIMARY_METRIC

    @property
    def description(self) -> str:
        return (
            f"TimeSage-EV {self.domain} scenario {self.scenario_id}: one agent "
            "episode over 24 data releases, mean aggregate score (0-100)."
        )

    @property
    def hf_models(self) -> list[str]:
        repo = offline_judge_repo(self._env)
        return [repo] if repo else []

    @property
    def hf_dataset_files(self) -> list[dict]:
        return [
            {
                "repo_id": DATASET_REPO,
                "revision": DATASET_REVISION,
                "patterns": [f"{TIER}/{self.domain}/{self.scenario_id}/*"],
            }
        ]


def build_task_groups(env: Mapping[str, str] | None = None) -> dict:
    """The task group with all 20 scenarios, and the metric mapping."""
    env = os.environ if env is None else env

    def entry(sid: str) -> dict:
        task = TimeSageEVTask(sid, env)
        out: dict = {"task": task.name, "hf_dataset_files": task.hf_dataset_files}
        if task.hf_models:
            out["hf_models"] = task.hf_models
        return out

    return {
        "task_metrics": dict.fromkeys(TASKS, PRIMARY_METRIC),
        "task_groups": {
            "timeseries-timesage-ev": {
                "suite": SUITE_NAME,
                "n_shots": [0],
                "description": (
                    "TimeSage-EV: agentic time-series analysis over evolving data "
                    "(easy tier, 20 scenarios x 24 periods, one episode per scenario)."
                ),
                "tasks": [entry(sid) for sid in SCENARIOS],
            }
        },
    }
