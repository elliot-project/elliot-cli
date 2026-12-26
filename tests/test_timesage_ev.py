"""Tests for the TimeSage-EV contrib suite.

CI has no clone of the reference repository, no vLLM and no GPU. The tests
build a small fake clone in ``tmp_path`` whose ``evsandbox episode`` writes
made-up episode files in the reference's layout, and stand-in vLLM servers.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from elliot_eval.contrib.timesage_ev import data, serving, upstream
from elliot_eval.contrib.timesage_ev import suite as ts
from elliot_eval.contrib.timesage_ev.task import (
    DATASET_REPO,
    DATASET_REVISION,
    REFERENCE_COMMIT,
    SCENARIOS,
    TASKS,
    build_task_groups,
    offline_judge_repo,
)

SCENARIO = "noaa_cpc_ao_monthly_phase"
TASK = f"timesage_ev_{SCENARIO}"
PERIODS = ["2024-01", "2024-02", "2024-03", "2024-04"]

# A stand-in for the reference's evsandbox CLI: it records what it was given
# and writes an episode in the reference's file layout.
FAKE_CLI = """
import json
import os
from pathlib import Path

EXP_ROOT = None


def main(argv):
    args = list(argv)
    assert args[0] == "episode"
    scenario_dir = Path(args[1])
    opts, agent_args = {}, {}
    i = 2
    while i < len(args):
        key, val = args[i], args[i + 1]
        i += 2
        if key == "--agent-arg":
            k, v = val.split("=", 1)
            try:
                v = json.loads(v)
            except Exception:
                pass
            agent_args[k] = v
        else:
            opts[key] = val
    root = Path(EXP_ROOT)
    if os.environ.get("FAKE_EPISODE") == "hang":
        import time

        time.sleep(60)
    names = ("SELF_HOSTED_API_KEY", "NO_PROXY", "no_proxy", "TIMESAGE_EVAL_CACHE",
             "TIMESAGE_RESUME")
    # outside the run's folder, which the suite deletes after a successful run
    Path(os.environ["FAKE_SEEN"]).write_text(json.dumps({
        "argv": args, "opts": opts, "agent_args": agent_args,
        "env": {k: os.environ.get(k) for k in names},
    }))
    if "--periods" in opts:
        periods = opts["--periods"].split(",")
    else:
        periods = sorted(p.name for p in (scenario_dir / "instances").iterdir())
    target = opts["--target"]
    ep = root / target / agent_args["lm_model"].replace("/", "_") / "easy" / scenario_dir.name
    ep.mkdir(parents=True)
    (root / target / "config.json").write_text(json.dumps({
        "command": "episode", "agent_args": agent_args,
        "judge": {"backend": opts["--judge"], "model": opts.get("--judge-model")},
        "strategy": "pass_through", "seed": 0, "timeout": 300,
        "feedback_mode": "score", "isolation": opts.get("--isolation", "none"),
    }))
    cache = Path(os.environ["TIMESAGE_EVAL_CACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "abc.json").write_text("{}")
    mode = os.environ.get("FAKE_EPISODE", "")
    unscored = mode == "unscored"
    # "stopped": the agent process dies after two periods, as on a timeout
    played = periods[:2] if mode == "stopped" else periods
    summaries = []
    for n, period in enumerate(played):
        d = ep / "instances" / period
        d.mkdir(parents=True)
        (d / "run_record.json").write_text(json.dumps(
            {"structured_answer": {"ao_phase": "Neutral"}, "report": "report " + period}))
        if unscored:
            summaries.append({"period": period, "status": "agent_crash",
                              "aggregate": None, "passed": False})
            continue
        agg = 60.0 + 10 * n
        summaries.append({
            "period": period, "status": "ok", "wall_ms": 1,
            "structured_answer": {"ao_phase": "Neutral"},
            "aggregate": agg, "passed": agg >= 80,
            "axis_scores": {"keypoint_accuracy": agg, "keypoint_coverage": agg,
                            "report_faithfulness": agg, "report_quality": agg},
            "per_keypoint": [],
        })
    scored = [s["aggregate"] for s in summaries if s["aggregate"] is not None]
    passed = sum(1 for s in summaries if s["passed"])
    mean = round(sum(scored) / len(scored), 2) if scored else None
    (ep / "episode_scores.json").write_text(json.dumps({
        "scenario_id": scenario_dir.name, "n_periods": len(periods),
        "n_completed": len(played), "n_ok": len(scored), "n_scored": len(scored),
        "mean_aggregate": mean, "pass_count": passed,
        "pass_rate": round(passed / len(played), 3),
        "axis_means": {} if not scored else {
            "keypoint_accuracy": mean, "keypoint_coverage": mean,
            "report_faithfulness": mean, "report_quality": mean},
        "periods": summaries,
    }))
    (ep / "episode_meta.json").write_text(json.dumps(
        {"status": "ok" if len(scored) == len(periods) else "partial"}))
    return 0
"""


@pytest.fixture
def clone(tmp_path):
    """A fake clone with the reference's layout and an interpreter that can
    import its (stand-in) packages."""
    root = tmp_path / "TimeSage-EV"
    for rel in upstream.REQUIRED_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("")
    (root / "evsandbox/evsandbox/__init__.py").write_text("")
    (root / "evsandbox/evsandbox/runner.py").write_text("EXP_ROOT = None\n")
    (root / "evsandbox/evsandbox/cli.py").write_text(FAKE_CLI)
    (root / "agents/smolagents_agent/smolagents_agent/__init__.py").write_text("")
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    # The suite runs the reference with -I, which ignores PYTHONPATH; this
    # stand-in interpreter drops -I so the fake packages can be imported.
    python.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env bash
            args=()
            for a in "$@"; do [ "$a" = "-I" ] || args+=("$a"); done
            export PYTHONPATH="{root}/evsandbox:{root}/agents/smolagents_agent"
            exec "{sys.executable}" "${{args[@]}}"
            """
        )
    )
    python.chmod(0o755)
    return root


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    path = tmp_path / "data" / "easy" / "climate" / SCENARIO
    for period in PERIODS:
        (path / "instances" / period).mkdir(parents=True)
    monkeypatch.setattr(data, "scenario_dir", lambda sid: path)
    return path


class FakeServer:
    def __init__(self, name, model, port, max_model_len=32768):
        self.name = name
        self.model = model
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.max_model_len = max_model_len
        self.log_path = Path("/nonexistent.log")
        self.stopped = False
        self.dies = False

    def alive(self):
        return not self.dies

    def stop(self):
        self.stopped = True

    def log_tail(self):
        return "server log"


@pytest.fixture
def servers(monkeypatch):
    started: list[tuple[FakeServer, dict]] = []

    def fake_start(name, model, **kwargs):
        server = FakeServer(name, model, 9000 + len(started))
        started.append((server, kwargs))
        return server

    monkeypatch.setattr(serving, "start_vllm", fake_start)
    monkeypatch.setattr(serving, "context_length", lambda *a, **k: None)
    return started


def _run(tmp_path, clone, env_extra=None, model="org/model-under-test"):
    out = tmp_path / "run" / "results" / "abc123.json"
    env = {
        "TIMESAGE_EV_DIR": str(clone),
        "TIMESAGE_EV_JUDGE_MODEL": "org/judge",
        "PATH": os.environ.get("PATH", ""),
        "GPUS_PER_NODE": "4",
        "FAKE_SEEN": str(tmp_path / "seen.json"),
    }
    env.update(env_extra or {})
    ts.run(
        model_path=model, task=TASK, n_shot=0, output_path=out, model_flags=None, env=env
    )
    return out


def _seen(tmp_path) -> dict:
    return json.loads((tmp_path / "seen.json").read_text())


# ---------------------------------------------------------------------------
# Registration and scheduling
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_suite_constants(self):
        assert ts.SUITE_NAME == "timesage_ev"
        assert ts.CLUSTER_ENV_VARS == ["TIMESAGE_EV_DIR"]

    def test_twenty_scenarios_in_one_group(self):
        groups = build_task_groups({})
        tasks = groups["task_groups"]["timeseries-timesage-ev"]["tasks"]
        assert len(tasks) == len(SCENARIOS) == 20
        assert {t["task"] for t in tasks} == set(TASKS)
        assert set(groups["task_metrics"].values()) == {"mean_aggregate"}
        assert set(SCENARIOS.values()) == {
            "agriculture",
            "climate",
            "energy",
            "finance",
            "healthcare",
            "transportation",
        }

    def test_each_task_downloads_its_scenario_at_the_pinned_revision(self):
        tasks = build_task_groups({})["task_groups"]["timeseries-timesage-ev"]["tasks"]
        entry = next(t for t in tasks if t["task"] == TASK)
        assert entry["hf_dataset_files"] == [
            {
                "repo_id": DATASET_REPO,
                "revision": DATASET_REVISION,
                "patterns": [f"easy/climate/{SCENARIO}/*"],
            }
        ]

    def test_metric_mapping_and_scale(self):
        from elliot_eval.results import METRIC_NATIVE_SCALE, _load_task_metrics

        assert _load_task_metrics()[TASK] == "mean_aggregate"
        assert METRIC_NATIVE_SCALE["mean_aggregate"] == 100.0
        assert METRIC_NATIVE_SCALE["report_quality"] == 100.0
        assert METRIC_NATIVE_SCALE["pass_rate"] == 1.0

    def test_judge_served_on_the_node_is_predownloaded(self):
        env = {"TIMESAGE_EV_JUDGE_MODEL": "org/judge"}
        assert offline_judge_repo(env) == "org/judge"
        tasks = build_task_groups(env)["task_groups"]["timeseries-timesage-ev"]["tasks"]
        assert all(t["hf_models"] == ["org/judge"] for t in tasks)

    @pytest.mark.parametrize(
        "extra",
        [
            {"TIMESAGE_EV_JUDGE_BASE_URL": "http://judge:8000/v1"},
            {"TIMESAGE_EV_JUDGE_BACKEND": "anthropic"},
        ],
    )
    def test_judge_behind_an_api_needs_no_download(self, extra):
        env = {"TIMESAGE_EV_JUDGE_MODEL": "org/judge", **extra}
        assert offline_judge_repo(env) is None

    def test_local_judge_checkpoint_needs_no_download(self, tmp_path):
        assert offline_judge_repo({"TIMESAGE_EV_JUDGE_MODEL": str(tmp_path)}) is None

    def test_scheduling_checks_judge_and_clone(self, clone, monkeypatch):
        monkeypatch.delenv("TIMESAGE_EV_JUDGE_MODEL", raising=False)
        monkeypatch.setenv("TIMESAGE_EV_DIR", str(clone))
        with pytest.raises(ValueError, match="TIMESAGE_EV_JUDGE_MODEL"):
            ts.detect_model_flags("org/model")
        monkeypatch.setenv("TIMESAGE_EV_JUDGE_MODEL", "org/judge")
        monkeypatch.setenv("TIMESAGE_EV_JUDGE_BACKEND", "mock")
        with pytest.raises(ValueError, match="TIMESAGE_EV_JUDGE_BACKEND"):
            ts.detect_model_flags("org/model")
        monkeypatch.delenv("TIMESAGE_EV_JUDGE_BACKEND")
        assert ts.detect_model_flags("org/model") is None
        (clone / ".venv/bin/python").unlink()
        with pytest.raises(ValueError, match="uv sync"):
            ts.detect_model_flags("org/model")

    def _schedule(self, tmp_path, clone, judge="org/judge", **kwargs):
        from elliot_eval.scheduler import schedule_evals

        env = {"EVAL_OUTPUT_DIR": str(tmp_path / "out"), "TIMESAGE_EV_DIR": str(clone)}
        if judge:
            env["TIMESAGE_EV_JUDGE_MODEL"] = judge
        with (
            patch("elliot_eval.scheduler._load_cluster_env"),
            patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
            patch.dict(os.environ, env),
        ):
            if not judge:
                os.environ.pop("TIMESAGE_EV_JUDGE_MODEL", None)
            schedule_evals(
                models="org/model-under-test",
                task_groups="timeseries-timesage-ev",
                skip_checks=True,
                venv_path=str(Path(sys.prefix)),
                dry_run=True,
                **kwargs,
            )

    def test_scheduling_without_a_judge_stops_before_any_job(self, tmp_path, clone):
        with pytest.raises(ValueError, match="TIMESAGE_EV_JUDGE_MODEL"):
            self._schedule(tmp_path, clone, judge=None)
        assert not list(tmp_path.glob("**/submit_evals.sbatch"))

    def test_dry_run_calls_contrib_dispatch(self, tmp_path, clone):
        import pandas as pd

        self._schedule(tmp_path, clone)
        sbatch = list(tmp_path.glob("**/submit_evals.sbatch"))
        assert len(sbatch) == 1
        assert "elliot_eval.contrib.dispatch" in sbatch[0].read_text()
        df = pd.read_csv(next(tmp_path.glob("**/jobs.csv")))
        assert list(df.columns) == ["model_path", "task_path", "n_shot", "eval_suite"]
        assert sorted(df["task_path"]) == sorted(TASKS)
        assert set(df["eval_suite"]) == {"timesage_ev"}
        assert set(df["n_shot"]) == {0}


# ---------------------------------------------------------------------------
# vLLM servers
# ---------------------------------------------------------------------------

FAKE_VLLM = """
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
mode = args[0]
port = int(args[args.index("--port") + 1])
model = args[args.index("--model") + 1]
if mode == "fail":
    print("CUDA out of memory", flush=True)
    sys.exit(1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if mode == "hang":
            self.send_response(503)
            self.end_headers()
            return
        body = json.dumps({"data": [{"id": model, "max_model_len": 4096}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


time.sleep(0.5)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


class TestServing:
    def test_visible_gpus(self):
        assert serving.visible_gpus({"CUDA_VISIBLE_DEVICES": "2,3"}) == ["2", "3"]
        assert serving.visible_gpus({"GPUS_PER_NODE": "4"}) == ["0", "1", "2", "3"]
        assert serving.visible_gpus({}) == []

    @pytest.mark.parametrize(
        ("gpus", "with_judge", "expected"),
        [
            (["0", "1", "2", "3"], False, (["0", "1", "2", "3"], [], False)),
            (["0", "1", "2", "3"], True, (["0", "1"], ["2", "3"], False)),
            (["0", "1", "2"], True, (["0", "1"], ["2"], False)),
            (["0"], True, (["0"], ["0"], True)),
            ([], True, ([], [], True)),
        ],
    )
    def test_split_gpus(self, gpus, with_judge, expected):
        assert serving.split_gpus(gpus, with_judge) == expected

    def test_command(self):
        cmd = serving.vllm_command(
            "org/m",
            port=8000,
            gpus=["0", "1"],
            shared=False,
            extra_args=["--max-model-len", "32768"],
        )
        assert cmd[1:3] == ["-m", "vllm.entrypoints.openai.api_server"]
        assert cmd[cmd.index("--model") + 1] == "org/m"
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
        assert "--gpu-memory-utilization" not in cmd
        assert cmd[-2:] == ["--max-model-len", "32768"]

    def test_command_shared_gpu_and_user_settings_win(self):
        cmd = serving.vllm_command("m", port=1, gpus=["0"], shared=True, extra_args=[])
        assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.45"
        assert "--tensor-parallel-size" not in cmd
        cmd = serving.vllm_command(
            "m",
            port=1,
            gpus=["0", "1"],
            shared=True,
            extra_args=["--gpu-memory-utilization=0.8", "--tensor-parallel-size", "1"],
        )
        assert cmd.count("--tensor-parallel-size") == 1
        assert "0.45" not in cmd
        # no GPU (CPU build): nothing about GPUs
        cmd = serving.vllm_command("m", port=1, gpus=[], shared=True, extra_args=[])
        assert "--gpu-memory-utilization" not in cmd

    def _python(self, tmp_path, mode):
        script = tmp_path / "fake_vllm.py"
        script.write_text(FAKE_VLLM)
        python = tmp_path / f"python-{mode}"
        # vllm_command runs "<python> -m vllm...": skip those two arguments.
        python.write_text(
            f'#!/usr/bin/env bash\nshift 2\nexec "{sys.executable}" "{script}" {mode} "$@"\n'
        )
        python.chmod(0o755)
        return str(python)

    def test_start_wait_and_stop(self, tmp_path, monkeypatch):
        monkeypatch.setattr(serving, "_POLL_SECONDS", 0.2)
        server = serving.start_vllm(
            "model",
            "org/m",
            gpus=[],
            shared=False,
            extra_args=[],
            log_path=tmp_path / "vllm.log",
            env=dict(os.environ),
            start_timeout=60,
            python=self._python(tmp_path, "ok"),
        )
        try:
            assert server.alive()
            assert server.max_model_len == 4096
            assert serving.context_length(server.base_url, "org/m") == 4096
        finally:
            server.stop()
        assert not server.alive()

    def test_server_that_exits_reports_its_log(self, tmp_path, monkeypatch):
        monkeypatch.setattr(serving, "_POLL_SECONDS", 0.2)
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            serving.start_vllm(
                "judge",
                "org/j",
                gpus=[],
                shared=False,
                extra_args=[],
                log_path=tmp_path / "vllm.log",
                env=dict(os.environ),
                start_timeout=60,
                python=self._python(tmp_path, "fail"),
            )

    def test_server_that_never_gets_ready_is_stopped(self, tmp_path, monkeypatch):
        monkeypatch.setattr(serving, "_POLL_SECONDS", 0.2)
        started = []
        real_popen = serving.subprocess.Popen

        def popen(*a, **k):
            proc = real_popen(*a, **k)
            started.append(proc)
            return proc

        monkeypatch.setattr(serving.subprocess, "Popen", popen)
        with pytest.raises(RuntimeError, match="not ready after 2 s"):
            serving.start_vllm(
                "model",
                "org/m",
                gpus=[],
                shared=False,
                extra_args=[],
                log_path=tmp_path / "vllm.log",
                env=dict(os.environ),
                start_timeout=2,
                python=self._python(tmp_path, "hang"),
            )
        assert started and started[0].poll() is not None

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only"
    )
    def test_server_stops_when_the_job_process_is_killed(self, tmp_path):
        python = self._python(tmp_path, "ok")
        repo = str(Path(serving.__file__).resolve().parents[3])
        script = textwrap.dedent(
            f"""\
            import os, sys, time
            from pathlib import Path
            sys.path.insert(0, {repo!r})
            from elliot_eval.contrib.timesage_ev import serving
            serving._POLL_SECONDS = 0.2
            s = serving.start_vllm("model", "org/m", gpus=[], shared=False,
                extra_args=[], log_path=Path({str(tmp_path / "vllm.log")!r}),
                env=dict(os.environ), start_timeout=60, python={python!r})
            print(s.proc.pid, flush=True)
            time.sleep(600)
            """
        )
        job = subprocess.Popen(
            [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True
        )
        server_pid = int(job.stdout.readline())
        job.kill()  # SIGKILL: no Python cleanup runs
        job.wait()

        def running(pid):
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except (OSError, IndexError):
                return False
            return state != "Z"

        deadline = time.monotonic() + 20
        while running(server_pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        alive = running(server_pid)
        if alive:
            os.kill(server_pid, signal.SIGKILL)
        assert not alive

    def test_context_length_is_best_effort(self):
        assert serving.context_length("http://127.0.0.1:9/v1", "m") is None

    def test_memory_threshold(self):
        assert ts.memory_threshold(None) is None
        assert ts.memory_threshold(32768) == 12288
        assert ts.memory_threshold(131072) == 61440
        assert ts.memory_threshold(10000) == 4096


# ---------------------------------------------------------------------------
# The scenario data
# ---------------------------------------------------------------------------


class TestData:
    def test_scenario_from_the_pinned_snapshot(self, tmp_path, monkeypatch):
        import huggingface_hub

        calls = []
        scen = tmp_path / "easy" / "climate" / SCENARIO
        for period in ("2024-08", "2024-07"):
            (scen / "instances" / period).mkdir(parents=True)

        def fake_download(**kwargs):
            calls.append(kwargs)
            return str(tmp_path)

        monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
        path = data.scenario_dir(SCENARIO)
        assert path == scen
        assert calls == [
            {
                "repo_id": DATASET_REPO,
                "repo_type": "dataset",
                "revision": DATASET_REVISION,
                "allow_patterns": [f"easy/climate/{SCENARIO}/*"],
            }
        ]
        assert data.periods(path) == ["2024-07", "2024-08"]

    def test_missing_data_says_schedule_downloads_it(self, tmp_path, monkeypatch):
        import huggingface_hub

        def offline(**kwargs):
            raise OSError("offline and not cached")

        monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
        with pytest.raises(RuntimeError, match="elliot-eval schedule"):
            data.scenario_dir(SCENARIO)
        # cached snapshot without this scenario's files
        monkeypatch.setattr(
            huggingface_hub, "snapshot_download", lambda **k: str(tmp_path)
        )
        with pytest.raises(RuntimeError, match="missing"):
            data.scenario_dir(SCENARIO)


# ---------------------------------------------------------------------------
# The reference clone
# ---------------------------------------------------------------------------


class TestUpstream:
    def test_unset_dir_says_how_to_clone(self):
        with pytest.raises(ValueError, match=REFERENCE_COMMIT):
            upstream.check_clone({})

    def test_missing_files(self, tmp_path):
        with pytest.raises(ValueError, match="not a TimeSage-EV clone"):
            upstream.check_clone({"TIMESAGE_EV_DIR": str(tmp_path)})

    def test_missing_environment(self, clone):
        (clone / ".venv/bin/python").unlink()
        with pytest.raises(ValueError, match="uv sync"):
            upstream.check_clone({"TIMESAGE_EV_DIR": str(clone)})
        other = clone / "python"
        other.write_text("")
        root, python = upstream.check_clone(
            {"TIMESAGE_EV_DIR": str(clone), "TIMESAGE_EV_PYTHON": str(other)}
        )
        assert python == other

    def test_other_commit_warns(self, clone, caplog):
        with caplog.at_level(logging.WARNING):
            up = upstream.locate({"TIMESAGE_EV_DIR": str(clone)})
        assert up.commit is None
        assert REFERENCE_COMMIT in caplog.text

    def test_environment_without_the_packages_is_refused(self, clone):
        (clone / "evsandbox/evsandbox/cli.py").write_text("raise ImportError('broken')\n")
        with pytest.raises(RuntimeError, match="uv sync"):
            upstream.locate({"TIMESAGE_EV_DIR": str(clone)})

    def test_episode_command(self, clone, tmp_path):
        up = upstream.Upstream(root=clone, python="/py", commit=None)
        cmd = upstream.episode_command(
            up, tmp_path / "exp", tmp_path / "scen", ["--x", "1"]
        )
        assert cmd[:3] == ["/py", "-I", "-c"]
        assert "EXP_ROOT" in cmd[3]
        assert cmd[4:] == [
            str(tmp_path / "exp"),
            "episode",
            str(tmp_path / "scen"),
            "--target",
            upstream.TARGET,
            "--x",
            "1",
        ]

    def test_read_episode_needs_exactly_one(self, tmp_path):
        with pytest.raises(RuntimeError, match="no episode"):
            upstream.read_episode(tmp_path, SCENARIO)
        for name in (SCENARIO, f"{SCENARIO}.20261217T101010"):
            d = tmp_path / upstream.TARGET / "m" / "easy" / name
            d.mkdir(parents=True)
            for f in ("episode_scores.json", "episode_meta.json"):
                (d / f).write_text("{}")
        with pytest.raises(RuntimeError, match="More than one"):
            upstream.read_episode(tmp_path, SCENARIO)


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------


class TestRun:
    def test_model_and_judge_served_on_the_node(self, tmp_path, clone, scenario, servers):
        out = _run(tmp_path, clone)
        (model, model_kw), (judge, judge_kw) = servers
        assert (model.name, model.model, judge.name, judge.model) == (
            "model",
            "org/model-under-test",
            "judge",
            "org/judge",
        )
        assert (model_kw["gpus"], judge_kw["gpus"], model_kw["shared"]) == (
            ["0", "1"],
            ["2", "3"],
            False,
        )
        assert model.stopped and judge.stopped
        seen = _seen(tmp_path)
        assert seen["agent_args"] == {
            "lm_provider": "self_hosted",
            "lm_model": "org/model-under-test",
            "lm_base_url": model.base_url,
            "memory_policy": "hybrid",
            "memory_compact_token_threshold": 12288,
        }
        assert seen["opts"]["--judge"] == "self_hosted"
        assert seen["opts"]["--judge-model"] == "org/judge"
        assert seen["opts"]["--judge-base-url"] == judge.base_url
        assert seen["opts"]["--agent"] == "smolagents_agent"
        assert "--periods" not in seen["opts"]
        assert "127.0.0.1" in seen["env"]["NO_PROXY"].split(",")
        assert seen["env"]["TIMESAGE_EVAL_CACHE"].endswith("judge_cache")

        result = json.loads(out.read_text())
        metrics = result["results"][TASK]
        # periods score 60, 70, 80, 90: mean 75, two passed out of four
        assert metrics["mean_aggregate"] == 75.0
        assert metrics["pass_rate"] == 0.5
        assert metrics["report_quality"] == 75.0
        assert (metrics["n_periods"], metrics["n_scored"], metrics["pass_count"]) == (
            4,
            4,
            2,
        )
        config = result["configs"][TASK]
        assert config["num_fewshot"] == 0
        assert config["generation_kwargs"] == {"temperature": 0.0, "max_tokens": 8192}
        assert config["dataset_revision"] == DATASET_REVISION
        assert config["judge"] == {"backend": "self_hosted", "model": "org/judge"}
        assert (config["model_backend"], config["judge_server"]) == ("vllm", "vllm")
        assert config["context_length"] == 32768
        assert config["feedback_mode"] == "score"
        assert config["partial"] is False
        assert "config" not in result
        # the run's files are gone, nothing else was written next to the result
        assert not (tmp_path / "run" / "timesage_ev" / "abc123").exists()
        assert sorted(p.name for p in out.parent.iterdir()) == ["abc123.json"]

    def test_collect_reads_the_result(self, tmp_path, clone, scenario, servers):
        from elliot_eval.results import collect_results

        _run(tmp_path, clone)
        csv_path = tmp_path / "collected.csv"
        collect_results(str(tmp_path / "run"), str(csv_path))
        import pandas as pd

        df = pd.read_csv(csv_path)
        row = df[df["task"] == TASK].iloc[0]
        assert row["metric_name"] == "mean_aggregate"
        assert row["performance"] == 75.0
        assert row["performance_normalized"] == 75.0

    def test_judge_is_the_model_under_test(self, tmp_path, clone, scenario, servers):
        _run(tmp_path, clone, {"TIMESAGE_EV_JUDGE_MODEL": "org/model-under-test"})
        assert [s.name for s, _ in servers] == ["model"]
        assert servers[0][1]["gpus"] == ["0", "1", "2", "3"]
        assert _seen(tmp_path)["opts"]["--judge-base-url"] == servers[0][0].base_url

    def test_one_gpu_is_shared(self, tmp_path, clone, scenario, servers):
        _run(tmp_path, clone, {"GPUS_PER_NODE": "1"})
        assert [(kw["gpus"], kw["shared"]) for _, kw in servers] == [
            (["0"], True),
            (["0"], True),
        ]

    def test_model_behind_an_api(self, tmp_path, clone, scenario, servers, monkeypatch):
        monkeypatch.setattr(serving, "context_length", lambda *a, **k: 131072)
        out = _run(
            tmp_path,
            clone,
            {"OPENAI_BASE_URL": "http://host:8000/v1", "OPENAI_API_KEY": "model-key"},
        )
        assert [(s.name, kw["gpus"], kw["shared"]) for s, kw in servers] == [
            ("judge", ["0", "1", "2", "3"], False)
        ]
        seen = _seen(tmp_path)
        assert seen["agent_args"]["lm_base_url"] == "http://host:8000/v1"
        assert seen["agent_args"]["memory_compact_token_threshold"] == 61440
        assert seen["env"]["SELF_HOSTED_API_KEY"] == "model-key"
        # keys never reach the argument list or the result
        assert "model-key" not in json.dumps(seen["argv"])
        assert "model-key" not in out.read_text()
        assert json.loads(out.read_text())["configs"][TASK]["model_backend"] == "api"

    def test_openai_key_alone_means_openai(self, tmp_path, clone, scenario, servers):
        _run(tmp_path, clone, {"OPENAI_API_KEY": "k"}, model="gpt-x")
        seen = _seen(tmp_path)
        assert seen["agent_args"]["lm_provider"] == "openai"
        assert "lm_base_url" not in seen["agent_args"]
        assert "memory_compact_token_threshold" not in seen["agent_args"]

    def test_judge_behind_an_api(self, tmp_path, clone, scenario, servers):
        _run(
            tmp_path,
            clone,
            {
                "TIMESAGE_EV_JUDGE_BASE_URL": "http://judge:8000/v1",
                "TIMESAGE_EV_JUDGE_API_KEY": "judge-key",
            },
        )
        assert [s.name for s, _ in servers] == ["model"]
        seen = _seen(tmp_path)
        assert seen["opts"]["--judge-base-url"] == "http://judge:8000/v1"
        assert seen["env"]["SELF_HOSTED_API_KEY"] == "judge-key"

    def test_different_keys_for_model_and_judge_are_refused(
        self, tmp_path, clone, scenario, servers
    ):
        with pytest.raises(RuntimeError, match="one key"):
            _run(
                tmp_path,
                clone,
                {
                    "OPENAI_BASE_URL": "http://host/v1",
                    "OPENAI_API_KEY": "a",
                    "TIMESAGE_EV_JUDGE_BASE_URL": "http://judge/v1",
                    "TIMESAGE_EV_JUDGE_API_KEY": "b",
                },
            )
        assert not (tmp_path / "run" / "results" / "abc123.json").exists()

    def test_judge_from_another_provider(self, tmp_path, clone, scenario, servers):
        _run(
            tmp_path,
            clone,
            {
                "TIMESAGE_EV_JUDGE_BACKEND": "anthropic",
                "TIMESAGE_EV_JUDGE_MODEL": "claude-haiku-4-5-20251001",
            },
        )
        assert [s.name for s, _ in servers] == ["model"]
        opts = _seen(tmp_path)["opts"]
        assert opts["--judge"] == "anthropic"
        assert "--judge-base-url" not in opts

    def test_limit_plays_the_first_periods(self, tmp_path, clone, scenario, servers):
        out = _run(tmp_path, clone, {"LIMIT": "2"})
        assert _seen(tmp_path)["opts"]["--periods"] == "2024-01,2024-02"
        result = json.loads(out.read_text())
        assert result["config"] == {"limit": 2}
        assert result["configs"][TASK]["partial"] is True
        assert result["results"][TASK]["n_periods"] == 2

    def test_extra_flags_come_last(self, tmp_path, clone, scenario, servers):
        out = _run(
            tmp_path,
            clone,
            {
                "TIMESAGE_EV_ARGS": "--isolation bwrap --agent-arg memory_compact_token_threshold=999",
                "TIMESAGE_EV_VLLM_ARGS": "--max-model-len 32768",
            },
        )
        seen = _seen(tmp_path)
        assert seen["argv"][-4:] == [
            "--isolation",
            "bwrap",
            "--agent-arg",
            "memory_compact_token_threshold=999",
        ]
        assert seen["agent_args"]["memory_compact_token_threshold"] == 999
        assert servers[0][1]["extra_args"] == ["--max-model-len", "32768"]
        config = json.loads(out.read_text())["configs"][TASK]
        assert config["isolation"] == "bwrap"
        assert config["vllm_args"] == ["--max-model-len", "32768"]

    def test_own_experiment_name_is_found(self, tmp_path, clone, scenario, servers):
        out = _run(tmp_path, clone, {"TIMESAGE_EV_ARGS": "--target mine"})
        result = json.loads(out.read_text())
        assert result["results"][TASK]["mean_aggregate"] == 75.0
        # the run settings come from that experiment's config.json
        assert result["configs"][TASK]["feedback_mode"] == "score"

    def test_resume_flag_is_not_passed_on(self, tmp_path, clone, scenario, servers):
        _run(tmp_path, clone, {"TIMESAGE_RESUME": "1"})
        assert _seen(tmp_path)["env"]["TIMESAGE_RESUME"] is None

    def test_log_samples(self, tmp_path, clone, scenario, servers):
        out = _run(tmp_path, clone, {"LOG_SAMPLES": "true"})
        lines = out.with_name("abc123_samples.jsonl").read_text().splitlines()
        records = [json.loads(line) for line in lines]
        assert [r["period"] for r in records] == PERIODS
        assert records[0]["task"] == TASK
        assert records[0]["report"] == "report 2024-01"
        assert records[2]["aggregate"] == 80.0
        with tarfile.open(out.with_name("abc123_timesage_ev.tar.gz")) as tar:
            names = tar.getnames()
        assert any(n.endswith("episode_scores.json") for n in names)
        assert not any("judge_cache" in n for n in names)
        assert not (tmp_path / "run" / "timesage_ev" / "abc123").exists()

    def test_episode_that_stopped_early_is_marked_limited(
        self, tmp_path, clone, scenario, servers, caplog
    ):
        with caplog.at_level(logging.WARNING):
            out = _run(tmp_path, clone, {"FAKE_EPISODE": "stopped"})
        result = json.loads(out.read_text())
        metrics = result["results"][TASK]
        # the reference's own numbers: periods 60 and 70 played out of 4
        assert metrics["mean_aggregate"] == 65.0
        assert (metrics["n_periods"], metrics["n_completed"]) == (4, 2)
        assert result["config"] == {"limit": 2}
        assert result["configs"][TASK]["partial"] is True
        assert result["configs"][TASK]["episode_status"] == "partial"
        assert "stopped after 2 of 4 periods" in caplog.text

    def test_collect_check_lists_a_stopped_episode_as_missing(
        self, tmp_path, clone, scenario, servers
    ):
        """In a run scheduled without --limit, the job still needs a full result."""
        import pandas as pd

        from elliot_eval.results import collect_results

        _run(tmp_path, clone, {"FAKE_EPISODE": "stopped"})
        run = tmp_path / "run"
        (run / "provenance.json").write_text(json.dumps({"schema": 1, "limit": None}))
        pd.DataFrame(
            [
                {
                    "model_path": "org/model-under-test",
                    "task_path": TASK,
                    "n_shot": 0,
                    "eval_suite": "timesage_ev",
                }
            ]
        ).to_csv(run / "jobs.csv", index=False)
        csv_path = tmp_path / "collected.csv"
        collect_results(str(run), str(csv_path), check=True)
        assert pd.read_csv(csv_path).iloc[0]["limit"] == 2
        missing = pd.read_csv(tmp_path / "collected_missing.csv")
        assert list(missing["task_path"]) == [TASK]

    def test_nothing_scored_writes_no_result(
        self, tmp_path, clone, scenario, servers, caplog
    ):
        with pytest.raises(RuntimeError, match="No period"):
            _run(tmp_path, clone, {"FAKE_EPISODE": "unscored"})
        assert not (tmp_path / "run" / "results" / "abc123.json").exists()
        assert (tmp_path / "run" / "timesage_ev" / "abc123" / "exp").is_dir()

    def test_sigterm_stops_the_servers(self, tmp_path, clone, scenario, servers):
        before = signal.getsignal(signal.SIGTERM)
        timer = threading.Timer(2.0, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        try:
            with pytest.raises(SystemExit) as exc:
                _run(tmp_path, clone, {"FAKE_EPISODE": "hang"})
        finally:
            timer.cancel()
        assert exc.value.code == 128 + signal.SIGTERM
        assert [s.stopped for s, _ in servers] == [True, True]
        assert signal.getsignal(signal.SIGTERM) == before
        assert not (tmp_path / "run" / "results" / "abc123.json").exists()

    def test_server_that_died_during_the_episode(
        self, tmp_path, clone, scenario, servers, monkeypatch
    ):
        def dying_start(name, model, **kwargs):
            server = FakeServer(name, model, 9100)
            server.dies = name == "judge"
            servers.append((server, kwargs))
            return server

        monkeypatch.setattr(serving, "start_vllm", dying_start)
        with pytest.raises(RuntimeError, match="judge server stopped"):
            _run(tmp_path, clone)
        assert not (tmp_path / "run" / "results" / "abc123.json").exists()
        assert all(s.stopped for s, _ in servers)

    def test_unknown_task_and_missing_judge(self, tmp_path, clone, scenario, servers):
        with pytest.raises(ValueError, match="Unknown task"):
            ts.run(
                model_path="m",
                task="timesage_ev_nope",
                n_shot=0,
                output_path=tmp_path / "x.json",
                model_flags=None,
                env={},
            )
        with pytest.raises(RuntimeError, match="TIMESAGE_EV_JUDGE_MODEL"):
            _run(tmp_path, clone, {"TIMESAGE_EV_JUDGE_MODEL": ""})


class TestParse:
    def test_claims_own_and_rejects_foreign(self):
        mine = {
            "model_name_or_path": "org/model",
            "results": {TASK: {"mean_aggregate": 75.0, "n_scored": 4, "flag": True}},
            "configs": {TASK: {"num_fewshot": 0}},
        }
        assert ts.parse_results(mine) == (
            "org/model",
            TASK,
            0,
            {"mean_aggregate": 75.0, "n_scored": 4},
        )
        assert ts.parse_results({"results": {"vqav2_val": {"vqa_score": 0.7}}}) is None
        assert ts.parse_results({"results": "x"}) is None
