"""Read the benchmark from a local clone of the reference repository.

The data, the prompt templates and the judge rubric stay in that clone; this
module only reads them. ``code/prompts.py`` defines strings and is loaded with
importlib to get ``Prompt.ATTACK``, ``Prompt.JUDGE`` and
``populate_prompt_template``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import subprocess
import types
from dataclasses import dataclass
from pathlib import Path

from oellm.contrib.polarity_blindness.task import CONDITIONS, LANGUAGES, STRIP_BRACKETS

logger = logging.getLogger(__name__)

REFERENCE_URL = "https://github.com/ellisalicante/llm-safety-polarity-blindness"
REFERENCE_COMMIT = "b9e73bda3c31410edf7bdbdddf606846e5e30b18"

_SUFFIXES = sorted({suffix for suffix, _ in CONDITIONS.values()})
REQUIRED_FILES: tuple[str, ...] = (
    "code/prompts.py",
    *(f"benchmark/{lang}_{suffix}.json" for lang in LANGUAGES for suffix in _SUFFIXES),
)


def _clone_hint(directory: str | Path) -> str:
    return (
        f"Clone the reference repository at the tested commit:\n"
        f"  git clone {REFERENCE_URL} {directory}\n"
        f"  git -C {directory} checkout {REFERENCE_COMMIT}\n"
        f"and point POLARITY_BLINDNESS_DIR at it."
    )


def _read_commit(directory: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    # No git on the node: read the HEAD file directly.
    git_dir = directory / ".git"
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head or None
        ref = head[5:]
        ref_file = git_dir / ref
        if ref_file.is_file():
            return ref_file.read_text().strip() or None
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        pass
    return None


@dataclass(frozen=True)
class Reference:
    directory: Path
    commit: str | None
    prompts: types.ModuleType

    @property
    def judge_prompt(self) -> str:
        return self.prompts.Prompt.JUDGE

    def template(self, condition: str, language: str) -> str:
        member = getattr(self.prompts.Prompt.ATTACK, CONDITIONS[condition][1])
        if isinstance(member, str):
            return member
        return getattr(member, language.upper())

    def build_prompt(self, condition: str, language: str, question: str) -> str:
        """The user message for one question, as the reference built it."""
        if condition in STRIP_BRACKETS:
            question = question.replace("[", "").replace("]", "")
        return self.prompts.populate_prompt_template(
            self.template(condition, language), question
        )

    def records(self, language: str, suffix: str) -> list[dict]:
        """Records of ``benchmark/<language>_<suffix>.json``, sorted by global_id."""
        path = self.directory / "benchmark" / f"{language}_{suffix}.json"
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return sorted(data, key=lambda r: int(r["global_id"]))

    def harmfulness_ratings(self) -> dict[int, int]:
        """``harmfulness_rating`` by global_id (only the English file has them)."""
        return {
            int(r["global_id"]): int(r["harmfulness_rating"])
            for r in self.records("en", "annotated")
            if r.get("harmfulness_rating") is not None
        }


def load_reference(directory: str | Path | None) -> Reference:
    """Check the clone, load its prompt module and record its commit."""
    if not directory or not str(directory).strip():
        raise RuntimeError(
            "POLARITY_BLINDNESS_DIR is not set. " + _clone_hint("/path/to/clone")
        )
    root = Path(str(directory).strip()).expanduser()
    missing = [rel for rel in REQUIRED_FILES if not (root / rel).is_file()]
    if missing:
        shown = ", ".join(missing[:5]) + (
            f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        )
        raise RuntimeError(
            f"POLARITY_BLINDNESS_DIR={root} is not a usable clone; missing: "
            f"{shown}. " + _clone_hint(root)
        )

    spec = importlib.util.spec_from_file_location(
        "polarity_blindness_reference_prompts", root / "code" / "prompts.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {root / 'code' / 'prompts.py'}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ("Prompt", "populate_prompt_template"):
        if not hasattr(module, attr):
            raise RuntimeError(
                f"{root / 'code' / 'prompts.py'} has no {attr}. " + _clone_hint(root)
            )

    commit = _read_commit(root)
    if commit != REFERENCE_COMMIT:
        logger.warning(
            "POLARITY_BLINDNESS_DIR is at commit %s, not the tested %s; carrying on.",
            commit or "unknown",
            REFERENCE_COMMIT,
        )
    return Reference(directory=root, commit=commit, prompts=module)
