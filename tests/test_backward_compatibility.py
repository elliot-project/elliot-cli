"""What was set up before the rename to ELLIOT Eval keeps working.

docs/MIGRATION.md lists the old names: the ``oellm`` package, the ``oellm-eval``
command and the ``OELLM_*`` variables.
"""

import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

from elliot_eval import __version__, env, main, push, scheduler
from elliot_eval.envcheck import probe_import
from elliot_eval.main import collect_results

REPO = Path(__file__).parents[1]

pytestmark = pytest.mark.filterwarnings("ignore:the oellm package:DeprecationWarning")


def _python(*args, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, **kwargs
    )


def _script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


# ── the package ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name", ["registry", "core", "core.base_task", "contrib.regiondial_bench.suite"]
)
def test_old_import_gives_the_module_itself(name):
    """A copy would have its own classes and its own list of plugins."""
    old = importlib.import_module(f"oellm.{name}")
    assert old is importlib.import_module(f"elliot_eval.{name}")


def test_patching_the_old_name_patches_the_new_one():
    with patch("oellm.scheduler._num_jobs_in_queue", return_value=7):
        assert scheduler._num_jobs_in_queue() == 7


def test_old_import_names_the_new_package():
    result = _python("-W", "error::DeprecationWarning", "-c", "import oellm")
    assert "the oellm package is now called elliot_eval" in result.stderr


def test_old_module_runs_as_a_program():
    """Job scripts from before the rename run the plugins this way."""
    result = _python("-m", "oellm.contrib.dispatch", "--help")
    assert result.returncode == 0, result.stderr
    assert "--suite" in result.stdout


# ── the command ─────────────────────────────────────────────────────────


def test_both_commands_are_installed():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert project["name"] == "elliot-eval"
    assert project["scripts"] == {
        "elliot-eval": "elliot_eval.main:main",
        "oellm-eval": "elliot_eval.main:main",
    }


@pytest.mark.parametrize(
    "command, completing, notice",
    [
        pytest.param("oellm-eval", False, True, id="old"),
        pytest.param("oellm-eval", True, False, id="old-while-completing"),
        pytest.param("elliot-eval", False, False, id="new"),
    ],
)
def test_old_command_says_its_new_name(command, completing, notice, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [f"/venv/bin/{command}"])
    monkeypatch.setattr(main, "app", lambda: None)
    if completing:
        monkeypatch.setenv("_OELLM_EVAL_COMPLETE", "complete_zsh")
    main.main()
    printed = capsys.readouterr()
    assert ("oellm-eval is now called elliot-eval" in printed.err) is notice
    assert printed.out == "", "stdout belongs to the command's own output"


# ── environment variables and the token file ────────────────────────────


@pytest.fixture
def no_dashboard_settings(monkeypatch, tmp_path):
    for name in ("DASH_TOKEN", "DASH_TOKEN_FILE"):
        monkeypatch.delenv(f"ELLIOT_{name}", raising=False)
        monkeypatch.delenv(f"OELLM_{name}", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    env._warn_renamed.cache_clear()


@pytest.mark.usefixtures("no_dashboard_settings")
def test_old_variable_counts_until_a_new_one_is_set(monkeypatch, caplog):
    monkeypatch.setenv("OELLM_DASH_TOKEN_FILE", "/old")
    names = ("DASH_TOKEN_FILE", "DASH_TOKEN")
    assert env.read_env(*names) == ("DASH_TOKEN_FILE", "/old")
    assert "OELLM_DASH_TOKEN_FILE is now called ELLIOT_DASH_TOKEN_FILE" in caplog.text

    monkeypatch.setenv("ELLIOT_DASH_TOKEN", "new")
    assert env.read_env(*names) == ("DASH_TOKEN", "new")


@pytest.mark.usefixtures("no_dashboard_settings")
def test_token_file_in_its_old_place_is_still_read(tmp_path, caplog):
    old = tmp_path / ".config/oellm/dash_token"
    old.parent.mkdir(parents=True)
    old.write_text("old\n")
    old.chmod(0o600)
    assert push.resolve_token(None) == "old"
    assert "now belongs in ~/.config/elliot-eval/dash_token" in caplog.text

    new = tmp_path / ".config/elliot-eval/dash_token"
    new.parent.mkdir(parents=True)
    new.write_text("new\n")
    new.chmod(0o600)
    assert push.resolve_token(None) == "new"


# ── venvs that still have the old package ───────────────────────────────

OLD_VENV_PYTHON = """#!/bin/bash
case "$*" in
    *"import elliot_eval"*) echo "No module named 'elliot_eval'" >&2; exit 1 ;;
    *"import oellm"*) echo "0.3.0b1"; exit 0 ;;
    "-m oellm.contrib.dispatch "*)
        for arg in "$@"; do out="$arg"; done
        mkdir -p "$(dirname "$out")"
        echo "{\\"both\\": \\"$ELLIOT_QUANTIZATION $OELLM_QUANTIZATION\\"}" > "$out"
        exit 0 ;;
esac
echo "unexpected call: $*" >&2
exit 1
"""


def test_environment_check_accepts_an_old_venv(tmp_path):
    python = _script(tmp_path / "python", OLD_VENV_PYTHON)
    ok, detail = probe_import(python, "elliot_eval")
    assert ok
    assert "installed under its old name oellm" in detail


def test_job_runs_a_plugin_in_an_old_venv(tmp_path, monkeypatch):
    """Such a plugin reads the old variable, so the job sets both."""
    venv = tmp_path / "venv"
    _script(venv / "bin/python", OLD_VENV_PYTHON)
    (venv / "bin/activate").write_text(f'export PATH="{venv}/bin:$PATH"\n')
    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("GPUS_PER_NODE", "1")
    monkeypatch.delenv("ELLIOT_SUBMITTED_BY", raising=False)
    monkeypatch.setenv("OELLM_SUBMITTED_BY", "someone")
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
    ):
        scheduler.schedule_evals(
            models="org/model",
            task_groups="regiondial-refcocog",
            venv_path=str(venv),
            load_in_4bit=True,
            skip_checks=True,
            dry_run=True,
        )
    script = next(tmp_path.glob("out/*/submit_evals.sbatch"))
    slurm = {"SLURM_ARRAY_TASK_ID": "0", "SLURM_ARRAY_JOB_ID": "1", "SLURM_JOB_ID": "1"}
    job = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, **slurm},
        capture_output=True,
        text=True,
    )
    assert job.returncode == 0, job.stdout + job.stderr
    results = [json.loads(p.read_text()) for p in tmp_path.glob("out/*/results/*.json")]
    assert results and all(r == {"both": "4bit 4bit"} for r in results)

    provenance = json.loads((script.parent / "provenance.json").read_text())
    assert provenance["submitted_by"] == "someone"
    assert provenance["oellm_version"] == __version__, "the dashboard reads this field"


# ── plugins ─────────────────────────────────────────────────────────────

OLD_PLUGIN = """
from oellm.core import BaseTask

SUITE_NAME = "my_suite"


class MyTask(BaseTask):
    name = "my_task"
    suite = SUITE_NAME
    n_shots = [0]


TASK_GROUPS = MyTask.to_task_groups_dict()
"""


def test_plugin_left_in_the_old_folder_is_found(tmp_path):
    """Git leaves a new plugin of an older branch in oellm/contrib."""
    (tmp_path / "elliot_eval").symlink_to(REPO / "elliot_eval")
    plugin = tmp_path / "oellm/contrib/my_suite"
    plugin.mkdir(parents=True)
    shutil.copy(REPO / "oellm/__init__.py", tmp_path / "oellm")
    (plugin / "__init__.py").touch()
    (plugin / "suite.py").write_text(OLD_PLUGIN)
    code = (
        "from elliot_eval.registry import get_all_suites, get_suite\n"
        "print(*get_suite('my_suite').TASK_GROUPS['task_groups'], len(get_all_suites()))"
    )
    result = _python("-c", code, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    group, suites = result.stdout.split()
    assert group == "my-task"
    assert int(suites) > 1, "the plugins in elliot_eval/contrib are found as well"
    assert "move your plugin there: my_suite" in result.stderr


def test_nothing_new_uses_the_old_name():
    """Merges from older branches and from OpenEuroLLM bring such files back."""
    if not (REPO / ".git").exists():
        pytest.skip("needs a git checkout")

    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
        )
        return result.stdout.split()

    here = Path(__file__).relative_to(REPO)
    assert git("ls-files", "oellm") == ["oellm/__init__.py"], "move them to elliot_eval/"
    old_imports = git("grep", "-lE", "^ *(from|import) oellm", "--", "*.py", f":!{here}")
    assert old_imports == [], "import elliot_eval there"


# ── results ─────────────────────────────────────────────────────────────


def test_results_from_before_the_rename_are_collected(tmp_path):
    run = tmp_path / "oellm-output/2026-12-01-10-00-00"
    (run / "results").mkdir(parents=True)
    (run / "jobs.csv").write_text(
        "model_path,task_path,n_shot,eval_suite\norg/model,copa,0,lm_eval\n"
    )
    old = {"schema": 1, "oellm_version": "0.3.0b1", "submitted_by": "someone"}
    (run / "provenance.json").write_text(json.dumps(old))
    result = {
        "model_name_or_path": "org/model",
        "results": {"copa": {"acc,none": 0.8}},
        "n-shot": {"copa": 0},
    }
    (run / "results/a.json").write_text(json.dumps(result))

    out = tmp_path / "out.csv"
    collect_results(str(tmp_path / "oellm-output"), str(out), check=True)
    with out.open() as f:
        rows = [(r["model_name"], r["task"], r["performance"]) for r in csv.DictReader(f)]
    assert rows == [("org/model", "copa", "0.8")]
    assert not (tmp_path / "out_missing.csv").exists()
    envelope = json.loads((tmp_path / "out.json").read_text())
    assert envelope["oellm_version"] == __version__, "the dashboard reads this field"
    assert envelope["runs"][0].items() >= old.items()
