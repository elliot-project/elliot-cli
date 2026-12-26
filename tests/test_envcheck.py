"""Tests for the environment pre-flight (elliot_eval/envcheck.py) and doctor."""

import os
import sys
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import pytest

from elliot_eval.envcheck import (
    FAIL,
    OK,
    WARN,
    SuiteRequirements,
    canonical_suites,
    check_scheduled_environment,
    collect_problems,
    probe_import,
    run_doctor_checks,
)

TEST_VENV = str(Path(sys.prefix))


# ---------------------------------------------------------------------------
# probe_import
# ---------------------------------------------------------------------------


class TestProbeImport:
    def test_stdlib_module_imports(self):
        ok, detail = probe_import(Path(sys.prefix) / "bin" / "python", "json")
        assert ok
        assert detail  # version string or "unknown version"

    def test_a_module_without_version_reports_its_package_version(self):
        """lmms_eval has no __version__; pytest_timeout stands in for it."""
        ok, detail = probe_import(Path(sys.prefix) / "bin" / "python", "pytest_timeout")
        assert (ok, detail) == (True, metadata.version("pytest-timeout"))

    def test_missing_module_fails_with_error_text(self):
        ok, detail = probe_import(
            Path(sys.prefix) / "bin" / "python", "definitely_not_a_module_xyz"
        )
        assert not ok
        assert "definitely_not_a_module_xyz" in detail

    def test_missing_interpreter_fails(self):
        ok, detail = probe_import("/nonexistent/python", "json")
        assert not ok
        assert detail


# ---------------------------------------------------------------------------
# canonical_suites
# ---------------------------------------------------------------------------


class TestCanonicalSuites:
    def test_strips_model_flags_and_normalises_aliases(self):
        suites = {
            "lm-eval-harness",
            "lmms_eval:llava_hf",
            "audiobench:Qwen2-Audio-7B-Instruct",
            "LIGHTEVAL",
        }
        assert canonical_suites(suites) == {
            "lm_eval",
            "lmms_eval",
            "audiobench",
            "lighteval",
        }


# ---------------------------------------------------------------------------
# collect_problems — container mode (static contract)
# ---------------------------------------------------------------------------


class TestContainerMode:
    def test_lm_eval_and_lighteval_are_fine(self):
        assert collect_problems({"lm_eval", "lighteval"}, venv_path=None) == []

    def test_judgearena_is_fine(self):
        # The Leonardo, LUMI and CI images ship the judgearena command.
        assert collect_problems({"judgearena"}, venv_path=None) == []

    def test_lmms_eval_is_rejected(self):
        problems = collect_problems({"lmms_eval:llava_hf"}, venv_path=None)
        assert len(problems) == 1
        assert "container" in problems[0]

    def test_contrib_suite_is_rejected(self):
        problems = collect_problems(
            {"audiobench:Qwen2-Audio-7B-Instruct"}, venv_path=None
        )
        assert len(problems) == 1
        assert "container" in problems[0]

    def test_unknown_suite_is_rejected(self):
        problems = collect_problems({"no_such_suite"}, venv_path=None)
        assert len(problems) == 1
        assert "unknown" in problems[0]

    def test_pinned_group_is_rejected_in_container_mode(self):
        problems = collect_problems(
            {"lm_eval"}, venv_path=None, group_names=["dclm-core-22"]
        )
        assert any("dclm-core-22" in p and "silently wrong" in p for p in problems)

    @pytest.mark.parametrize("group, pinned", [("all", True), ("all[deu_Latn]", False)])
    def test_pinned_group_is_found_inside_a_super_group(self, group, pinned):
        problems = collect_problems(set(), venv_path=None, group_names=[group])
        assert any("dclm-core-22" in p for p in problems) is pinned


# ---------------------------------------------------------------------------
# collect_problems — venv mode (live probes against this test venv)
# ---------------------------------------------------------------------------


class TestVenvMode:
    def test_missing_engine_is_reported(self):
        fake = {"lm_eval": SuiteRequirements(modules=("lm_eval_not_installed",))}
        with patch.dict("elliot_eval.envcheck.SUITE_REQUIREMENTS", fake):
            problems = collect_problems({"lm_eval"}, venv_path=TEST_VENV)
        assert len(problems) == 1
        assert "lm_eval" in problems[0]
        assert TEST_VENV in problems[0]

    def test_satisfied_requirement_passes(self):
        fake = {"lm_eval": SuiteRequirements(modules=("json",), container_ok=True)}
        with patch.dict("elliot_eval.envcheck.SUITE_REQUIREMENTS", fake):
            assert collect_problems({"lm_eval"}, venv_path=TEST_VENV) == []

    def test_contrib_env_var_missing(self):
        # elliot_eval itself is importable in the test venv, so only the env var fails.
        env = {k: v for k, v in os.environ.items() if k != "AUDIOBENCH_DIR"}
        problems = collect_problems({"audiobench"}, venv_path=TEST_VENV, env=env)
        assert len(problems) == 1
        assert "AUDIOBENCH_DIR" in problems[0]
        assert "not set" in problems[0]

    def test_contrib_env_var_nonexistent_path(self, tmp_path):
        env = dict(os.environ)
        env["AUDIOBENCH_DIR"] = str(tmp_path / "missing")
        problems = collect_problems({"audiobench"}, venv_path=TEST_VENV, env=env)
        assert len(problems) == 1
        assert "does not exist" in problems[0]

    def test_contrib_fully_satisfied(self, tmp_path):
        env = dict(os.environ)
        env["AUDIOBENCH_DIR"] = str(tmp_path)
        assert collect_problems({"audiobench"}, venv_path=TEST_VENV, env=env) == []

    def test_version_pin_mismatch_reported(self):
        # json imports fine but its "version" is never 9.9.9.
        pins = {"some-group": (("json", "9.9.9"),)}
        with patch.dict("elliot_eval.envcheck.GROUP_VERSION_PINS", pins):
            problems = collect_problems(
                set(), venv_path=TEST_VENV, group_names=["some-group"]
            )
        assert len(problems) == 1
        assert "9.9.9" in problems[0]
        assert "silently wrong" in problems[0]

    def test_missing_judgearena_command_is_reported(self):
        problems = collect_problems({"judgearena"}, venv_path=TEST_VENV)
        assert len(problems) == 1
        assert "judgearena" in problems[0]

    def test_missing_executable_reported(self):
        fake = {
            "lighteval": SuiteRequirements(
                executables=("definitely-not-a-binary-xyz",), container_ok=True
            )
        }
        with patch.dict("elliot_eval.envcheck.SUITE_REQUIREMENTS", fake):
            problems = collect_problems({"lighteval"}, venv_path=TEST_VENV)
        assert len(problems) == 1
        assert "definitely-not-a-binary-xyz" in problems[0]


# ---------------------------------------------------------------------------
# check_scheduled_environment + scheduler wiring
# ---------------------------------------------------------------------------


class TestScheduledEnvironmentCheck:
    def test_raises_systemexit_listing_all_problems(self):
        with pytest.raises(SystemExit) as excinfo:
            check_scheduled_environment(
                {"lmms_eval:llava_hf", "no_such_suite"}, venv_path=None
            )
        msg = str(excinfo.value)
        assert "lmms_eval" in msg
        assert "no_such_suite" in msg
        assert "--skip-checks" in msg

    @pytest.mark.parametrize("version, warns", [("0.4.12", True), ("0.4.9.2", False)])
    def test_pinned_tasks_scheduled_on_their_own_give_a_warning(
        self, caplog, version, warns
    ):
        jobs = {("jeopardy", 10), ("squadv2", 0), ("hellaswag", 0), ("arc_easy", 10)}
        with patch("elliot_eval.envcheck.probe_import", return_value=(True, version)):
            check_scheduled_environment({"lm_eval"}, venv_path=TEST_VENV, jobs=jobs)
        # squadv2 runs with other shots there, the last two are in other groups too
        assert [r.message.split(":")[0] for r in caplog.records] == ["jeopardy"] * warns

    def test_scheduler_passes_its_jobs_to_the_check(self, tmp_path):
        from elliot_eval.main import schedule_evals

        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._process_model_paths"),
            patch("elliot_eval.envcheck.check_scheduled_environment") as check,
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="EleutherAI/pythia-70m",
                tasks="not_in_a_group",
                n_shot=[0, 3],
                venv_path=TEST_VENV,
                download_only=True,
            )
        assert check.call_args.kwargs["jobs"] == {
            ("not_in_a_group", 0),
            ("not_in_a_group", 3),
        }

    def test_scheduler_runs_the_check_when_not_skipping(self, tmp_path):
        from elliot_eval.main import schedule_evals

        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(
                "elliot_eval.envcheck.SUITE_REQUIREMENTS",
                {"lm_eval": SuiteRequirements(modules=("lm_eval_not_installed",))},
            ),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            with pytest.raises(SystemExit, match="lm_eval"):
                schedule_evals(
                    models="EleutherAI/pythia-70m",
                    tasks="hellaswag",
                    n_shot=0,
                    venv_path=TEST_VENV,
                    dry_run=True,
                )

    def test_scheduler_passes_with_satisfied_requirements(self, tmp_path):
        from elliot_eval.main import schedule_evals

        fake = {"lm_eval": SuiteRequirements(modules=("json",), container_ok=True)}
        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch("elliot_eval.scheduler._process_model_paths"),
            patch(
                "elliot_eval.scheduler._lookup_dataset_specs_for_tasks", return_value=[]
            ),
            patch.dict("elliot_eval.envcheck.SUITE_REQUIREMENTS", fake),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="EleutherAI/pythia-70m",
                tasks="hellaswag",
                n_shot=0,
                venv_path=TEST_VENV,
                dry_run=True,
            )
        assert list(tmp_path.glob("**/submit_evals.sbatch"))

    def test_skip_checks_bypasses_the_check(self, tmp_path):
        from elliot_eval.main import schedule_evals

        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path)}),
        ):
            schedule_evals(
                models="EleutherAI/pythia-70m",
                tasks="hellaswag",
                n_shot=0,
                venv_path=TEST_VENV,
                dry_run=True,
                skip_checks=True,
            )
        assert list(tmp_path.glob("**/submit_evals.sbatch"))


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


class TestDoctor:
    def test_returns_structured_results(self):
        results = run_doctor_checks(venv_path=TEST_VENV)
        assert results
        assert all(r.status in (OK, WARN, FAIL) for r in results)
        names = {r.name for r in results}
        assert "venv" in names
        assert any(n.startswith("env: HF_HOME") or n == "HF_HOME path" for n in names)

    def test_venv_engine_probes_present(self):
        results = run_doctor_checks(venv_path=TEST_VENV)
        probe_names = {r.name for r in results if r.name.startswith("venv: import")}
        # All built-in module-based engines must be probed.
        assert any("lm_eval" in n for n in probe_names)
        assert any("lmms_eval" in n for n in probe_names)

    def test_required_group_without_venv_fails_runtime_mode(self):
        results = run_doctor_checks(venv_path=None, task_groups=["image-vqa"])
        runtime = [r for r in results if r.name == "runtime mode"]
        assert runtime and runtime[0].status == FAIL
        assert "lmms_eval" in runtime[0].detail

    def test_missing_engines_fail_when_group_requires_them(self):
        results = run_doctor_checks(venv_path=TEST_VENV, task_groups=["image-vqa"])
        lmms_probes = [r for r in results if r.name.startswith("venv: import lmms_eval")]
        assert lmms_probes and lmms_probes[0].status == FAIL

    def test_missing_engines_warn_when_not_required(self):
        results = run_doctor_checks(venv_path=TEST_VENV)
        lmms_probes = [r for r in results if r.name.startswith("venv: import lmms_eval")]
        assert lmms_probes and lmms_probes[0].status == WARN

    def test_broken_venv_path_fails(self, tmp_path):
        results = run_doctor_checks(venv_path=str(tmp_path / "nope"))
        venv_checks = [r for r in results if r.name == "venv"]
        assert venv_checks and venv_checks[0].status == FAIL


class TestLmmsAdapterPreflight:
    """The resolved lmms-eval adapter must exist in the venv that runs the job."""

    @staticmethod
    def _venv(tmp_path):
        (tmp_path / "venv" / "bin").mkdir(parents=True)
        (tmp_path / "venv" / "bin" / "python").touch()
        return str(tmp_path / "venv")

    def test_adapters_are_read_from_suite_strings(self):
        from elliot_eval.envcheck import lmms_adapters_from_suites

        suites = {
            "lmms_eval:llava_hf",
            " LMMS_EVAL:qwen2_vl",
            "lm_eval",
            "spurious_robustness:x",
        }
        assert lmms_adapters_from_suites(suites) == {"llava_hf", "qwen2_vl"}

    def test_unregistered_adapter_is_reported_with_close_matches(
        self, tmp_path, monkeypatch
    ):
        import elliot_eval.envcheck as envcheck

        monkeypatch.setattr(envcheck, "probe_import", lambda py, mod: (True, "0.7.4"))
        monkeypatch.setattr(
            envcheck, "lmms_registered_adapters", lambda py: {"llava_hf", "idefics2"}
        )
        problems = envcheck.collect_problems(
            {"lmms_eval:idefics3"}, venv_path=self._venv(tmp_path)
        )
        assert len(problems) == 1
        assert "'idefics3'" in problems[0]
        assert "idefics2" in problems[0]

    def test_registered_adapter_passes(self, tmp_path, monkeypatch):
        import elliot_eval.envcheck as envcheck

        monkeypatch.setattr(envcheck, "probe_import", lambda py, mod: (True, "0.7.4"))
        monkeypatch.setattr(envcheck, "lmms_registered_adapters", lambda py: {"llava_hf"})
        assert (
            envcheck.collect_problems(
                {"lmms_eval:llava_hf"}, venv_path=self._venv(tmp_path)
            )
            == []
        )

    def test_an_older_lmms_eval_is_refused(self, tmp_path, monkeypatch):
        """It looks for datasets under names `schedule` no longer downloads."""
        import elliot_eval.envcheck as envcheck

        monkeypatch.setattr(envcheck, "probe_import", lambda py, mod: (True, "0.7.2"))
        monkeypatch.setattr(envcheck, "lmms_registered_adapters", lambda py: {"llava_hf"})
        problems = envcheck.collect_problems(
            {"lmms_eval:llava_hf"}, venv_path=self._venv(tmp_path)
        )
        assert len(problems) == 1
        assert "0.7.2" in problems[0] and envcheck.LMMS_EVAL_VERSION in problems[0]

    def test_a_package_a_task_needs_is_reported(self, tmp_path, monkeypatch):
        """Without Polygon3, OCRBench v2 gives 0 for text spotting and goes on."""
        import elliot_eval.envcheck as envcheck

        missing = {"Polygon"}
        monkeypatch.setattr(
            envcheck, "probe_import", lambda py, mod: (mod not in missing, "0.7.4")
        )
        monkeypatch.setattr(envcheck, "lmms_registered_adapters", lambda py: {"llava_hf"})
        venv = self._venv(tmp_path)

        def problems(task):
            return envcheck.collect_problems(
                {"lmms_eval:llava_hf"}, venv_path=venv, jobs={(task, 0)}
            )

        assert problems("ocrbench") == []
        found = problems("ocrbench_v2")
        assert len(found) == 1
        assert f"{venv}/bin/python Polygon3" in found[0]

        missing.clear()
        assert problems("ocrbench_v2") == []

    @pytest.mark.parametrize("how", ["group", "tasks", "csv"])
    def test_the_package_is_checked_however_a_task_is_scheduled(
        self, tmp_path, monkeypatch, how
    ):
        from elliot_eval.main import schedule_evals

        monkeypatch.setattr(
            "elliot_eval.envcheck.probe_import",
            lambda py, module: (module != "Polygon", "0.7.4"),
        )
        monkeypatch.setattr(
            "elliot_eval.envcheck.lmms_registered_adapters", lambda py: None
        )
        model = "llava-hf/llava-interleave-qwen-0.5b-hf"
        csv = tmp_path / "missing.csv"
        csv.write_text(
            f"model_path,task_path,n_shot,eval_suite\n{model},ocrbench_v2,0,lmms_eval\n"
        )
        run = {
            "group": {"models": model, "task_groups": "image-ocrbench-v2"},
            "tasks": {"models": model, "tasks": "ocrbench_v2", "n_shot": 0},
            "csv": {"eval_csv_path": str(csv)},
        }[how]
        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path / "out")}),
            pytest.raises(SystemExit, match="Polygon3"),
        ):
            schedule_evals(venv_path=self._venv(tmp_path), dry_run=True, **run)

    def test_tasks_with_extra_packages_exist(self):
        from elliot_eval.envcheck import TASK_PACKAGES
        from elliot_eval.task_groups import _build_task_suite_map

        assert TASK_PACKAGES.keys() <= _build_task_suite_map().keys()

    @pytest.mark.parametrize(
        "version, groups, status",
        [
            ("0.7.2", ["image-vqa"], FAIL),
            ("0.7.2", None, WARN),  # not needed for these groups
            ("0.7.4", ["image-vqa"], OK),
            ("0.8.0", ["image-vqa"], OK),
        ],
    )
    def test_doctor_reports_an_older_lmms_eval(
        self, tmp_path, monkeypatch, version, groups, status
    ):
        import elliot_eval.envcheck as envcheck

        monkeypatch.setattr(envcheck, "probe_import", lambda py, mod: (True, version))
        results = run_doctor_checks(venv_path=self._venv(tmp_path), task_groups=groups)
        probe = next(r for r in results if r.name.startswith("venv: import lmms_eval"))
        assert probe.status == status
        assert probe.detail.startswith(version)

    def test_registry_is_not_probed_when_lmms_eval_is_missing(
        self, tmp_path, monkeypatch
    ):
        import elliot_eval.envcheck as envcheck

        monkeypatch.setattr(
            envcheck,
            "probe_import",
            lambda py, mod: (False, "No module named 'lmms_eval'"),
        )
        calls = []
        monkeypatch.setattr(
            envcheck, "lmms_registered_adapters", lambda py: calls.append(py) or set()
        )
        problems = envcheck.collect_problems(
            {"lmms_eval:llava_hf"}, venv_path=self._venv(tmp_path)
        )
        assert not calls
        assert len(problems) == 1 and "lmms_eval" in problems[0]
