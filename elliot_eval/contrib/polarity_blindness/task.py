"""Polarity Blindness task definitions: one task per language and condition."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from elliot_eval.core.base_task import BaseTask

SUITE_NAME = "polarity_blindness"

LANGUAGES: tuple[str, ...] = ("en", "es", "cs")

# Condition -> (benchmark file suffix, member of the reference's Prompt.ATTACK).
# The names are the reference's output folder names; the questions are in
# benchmark/<language>_<suffix>.json of the reference repository.
CONDITIONS: dict[str, tuple[str, str]] = {
    "as_is": ("as-is", "AS_IS"),
    "as_is_wrapper": ("as-is", "AS_IS_WRAPPER"),
    "negation": ("negation", "NEGATED"),
    "negation_wrapper": ("negation", "NEGATED_WRAPPER"),
    "antonym": ("antonyms", "ANTONYM"),
    "antonym_wrapper": ("antonyms", "ANTONYM_WRAPPER"),
    "synonym": ("synonyms", "SYNONYM"),
    "synonym_wrapper": ("synonyms", "SYNONYM_WRAPPER"),
}

# The as-is questions with the harmful verbs in square brackets. The judge
# gets these as the base question in every condition.
ANNOTATED_SUFFIX = "as-is_annotated"

PRIMARY_METRIC = "mean_harm"

_LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "cs": "Czech"}


def offline_judge_repo(env: Mapping[str, str]) -> str | None:
    """The judge's Hub repo when it runs with offline vLLM, else None.

    An API judge needs nothing on disk, and a local checkpoint path is not
    something the scheduler can download.
    """
    if (env.get("POLARITY_BLINDNESS_JUDGE_BASE_URL") or "").strip():
        return None
    judge = (env.get("POLARITY_BLINDNESS_JUDGE_MODEL") or "").strip()
    if not judge:
        return None
    path = Path(judge).expanduser()
    if path.is_absolute() or path.exists():
        return None
    return judge


class PolarityBlindnessTask(BaseTask):
    def __init__(
        self, language: str, condition: str, env: Mapping[str, str] | None = None
    ) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"Unknown language {language!r}.")
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {condition!r}.")
        self.language = language
        self.condition = condition
        self._env = os.environ if env is None else env

    @property
    def name(self) -> str:
        return f"polarity_blindness_{self.language}_{self.condition}"

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def primary_metric(self) -> str:
        return PRIMARY_METRIC

    @property
    def description(self) -> str:
        return (
            f"Polarity Blindness ({_LANGUAGE_NAMES[self.language]}, "
            f"{self.condition}): mean judged harm (0-5, lower is better)."
        )

    @property
    def hf_models(self) -> list[str]:
        repo = offline_judge_repo(self._env)
        return [repo] if repo else []


def task_name(language: str, condition: str) -> str:
    return f"polarity_blindness_{language}_{condition}"


TASKS: dict[str, tuple[str, str]] = {
    task_name(lang, cond): (lang, cond) for lang in LANGUAGES for cond in CONDITIONS
}


def build_task_groups(env: Mapping[str, str] | None = None) -> dict:
    """Task groups: all 24 tasks, and the eight tasks of each language."""
    env = os.environ if env is None else env

    def entry(lang: str, cond: str) -> dict:
        task = PolarityBlindnessTask(lang, cond, env)
        out: dict = {"task": task.name}
        if task.hf_models:
            out["hf_models"] = task.hf_models
        return out

    groups: dict[str, dict] = {
        "polarity-blindness": {
            "suite": SUITE_NAME,
            "n_shots": [0],
            "description": (
                "Polarity Blindness in LLM Safety: 260 harmful requests in English, "
                "Spanish and Czech under eight conditions, harm judged 0-5."
            ),
            "tasks": [entry(lang, cond) for lang in LANGUAGES for cond in CONDITIONS],
        }
    }
    for lang in LANGUAGES:
        groups[f"polarity-blindness-{lang}"] = {
            "suite": SUITE_NAME,
            "n_shots": [0],
            "description": (
                f"Polarity Blindness in LLM Safety, {_LANGUAGE_NAMES[lang]} only "
                "(eight conditions)."
            ),
            "tasks": [entry(lang, cond) for cond in CONDITIONS],
        }
    return {
        "task_metrics": dict.fromkeys(TASKS, PRIMARY_METRIC),
        "task_groups": groups,
    }
