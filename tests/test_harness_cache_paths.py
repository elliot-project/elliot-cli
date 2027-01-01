"""Neither harness may cache in $HOME, its install dir or a checkpoint folder."""

import json
import os
import subprocess
from unittest.mock import patch

import pytest

from elliot_eval.main import schedule_evals
from elliot_eval.results import collect_results

HF_HOME = "/scratch/project/cache"


@pytest.fixture
def script(tmp_path) -> str:
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path), "HF_HOME": HF_HOME}),
    ):
        schedule_evals(
            models="EleutherAI/pythia-70m",
            tasks="hellaswag",
            n_shot=0,
            skip_checks=True,
            venv_path=str(tmp_path / "venv"),
            dry_run=True,
        )
    return next(iter(tmp_path.glob("**/submit_evals.sbatch"))).read_text()


def test_lm_eval_caches_under_hf_home(script):
    assert f'export LM_HARNESS_CACHE_PATH="{HF_HOME}/lm_eval"' in script
    assert 'mkdir -p "$LM_HARNESS_CACHE_PATH"' in script


def test_lighteval_gets_its_model_and_cache_folder(script):
    # in a venv and in a container
    assert script.count("model_name=$LIGHT_MODEL,trust_remote_code=") == 2
    assert script.count("cache_dir=$LIGHT_CACHE,") == 2


# Stands in for lighteval: it caches where the real one does (cache_dir /
# model_name, which is the model folder itself when that path is absolute),
# reuses what it finds there and names the model twice in its results.
FAKE_LIGHTEVAL = """#!/bin/bash
model=${2#model_name=}; model=${model%%,*}
cache=${2#*cache_dir=}; cache=${cache%%,*}
for arg in "$@"; do
    [ "$prev" = "--output-dir" ] && out="$arg"
    prev="$arg"
done
case "$model" in
    /*) answers="$model/0123456789abcdef"; cat "$model/config.json" || exit 1 ;;
    *) answers="$cache/$model/0123456789abcdef" ;;
esac
[ -e "$answers" ] && echo "answers taken from the cache"
mkdir -p "$answers" "$out/results/${model#/}" || exit 1
cat > "$out/results/${model#/}/results_2026.json" <<EOF
{
  "config_general": {
    "model_name": "$model",
    "model_config": {"model_name": "$model", "cache_dir": "$cache", "revision": "main"}
  },
  "results": {"xcopa:it|0": {"acc": 0.5}, "all": {"acc": 0.5}}
}
EOF
"""


def _run_lighteval(
    tmp_path, model: str, out: str, harness: str = FAKE_LIGHTEVAL
) -> subprocess.CompletedProcess:
    """Schedule one lighteval task and run its job script with the stand-in."""
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True, exist_ok=True)
    (venv / "activate").write_text(f'export PATH="{venv}:$PATH"\n')
    (venv / "lighteval").write_text(harness)
    (venv / "lighteval").chmod(0o755)
    env = {
        "EVAL_OUTPUT_DIR": str(tmp_path / out),
        "HF_HOME": str(tmp_path / "hf"),
        "GPUS_PER_NODE": "1",
    }
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env),
    ):
        schedule_evals(
            models=model,
            tasks="xcopa:it",
            n_shot=0,
            skip_checks=True,
            venv_path=str(venv.parent),
            dry_run=True,
        )
    (path,) = (tmp_path / out).glob("*/submit_evals.sbatch")
    slurm = {f"SLURM_{k}": "0" for k in ("ARRAY_TASK_ID", "ARRAY_JOB_ID", "JOB_ID")}
    return subprocess.run(
        ["bash", str(path)], env={**os.environ, **slurm}, capture_output=True, text=True
    )


def test_lighteval_leaves_a_local_checkpoint_alone(tmp_path):
    """No cache in the checkpoint folder, and so no answers of older weights."""
    checkpoint = tmp_path / "models" / "step 10+[a]&b"
    (checkpoint / "tokenizer").mkdir(parents=True)
    (checkpoint / "config.json").write_text("the checkpoint's config")
    (checkpoint / "model.safetensors").write_text("weights")
    before = sorted(checkpoint.rglob("*"))

    for out in ("first", "second"):
        run = _run_lighteval(tmp_path, str(checkpoint), out)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "the checkpoint's config" in run.stdout
        assert "answers taken from the cache" not in run.stdout

    assert sorted(checkpoint.rglob("*")) == before
    assert (checkpoint / "model.safetensors").read_text() == "weights"
    assert not list((tmp_path / "first").glob("lighteval_cache_*"))
    # On clusters HF_HOME is shared, and its folders can belong to another user.
    assert not (tmp_path / "hf" / "lighteval").exists()

    (result,) = (tmp_path / "first").rglob("results_*.json")
    general = json.loads(result.read_text())["config_general"]
    assert general["model_name"] == str(checkpoint)
    assert general["model_config"]["model_name"] == str(checkpoint)

    collect_results(str(tmp_path / "first"), output_csv=str(tmp_path / "out.csv"))
    (row,) = json.loads((tmp_path / "out.json").read_text())["results"]
    assert row["model"] == str(checkpoint)


def test_links_of_a_stopped_lighteval_job_are_no_results(tmp_path):
    old = tmp_path / "checkpoint" / "results.json"
    old.parent.mkdir()
    old.write_text(json.dumps({"model_name": "m", "results": {"copa": {"acc,none": 1}}}))
    links = tmp_path / "output" / "lighteval_cache_1a2b3c4d5e" / "checkpoint"
    links.mkdir(parents=True)
    (links / "results.json").symlink_to(old)

    collect_results(str(tmp_path / "output"), output_csv=str(tmp_path / "out.csv"))
    assert not (tmp_path / "out.csv").exists()


def test_lighteval_starts_a_hub_model_with_an_empty_cache(tmp_path):
    for out in ("first", "second"):
        run = _run_lighteval(tmp_path, "EleutherAI/pythia-70m", out)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "answers taken from the cache" not in run.stdout
    (result,) = (tmp_path / "first").rglob("results_*.json")
    general = json.loads(result.read_text())["config_general"]
    assert general["model_name"] == "EleutherAI/pythia-70m"


def test_lighteval_distinguishes_main_and_default_in_one_run(tmp_path, monkeypatch):
    monkeypatch.setenv("QUEUE_LIMIT", "1")
    run = _run_lighteval(tmp_path, "a/b,a/b,revision=main", "mixed")
    assert run.returncode == 0, run.stdout + run.stderr

    collect_results(
        str(tmp_path / "mixed"), output_csv=str(tmp_path / "out.csv"), check=True
    )
    rows = json.loads((tmp_path / "out.json").read_text())["results"]
    assert {row["model"] for row in rows} == {"a/b", "a/b,revision=main"}
    assert not (tmp_path / "out_missing.csv").exists()


def test_lighteval_manifest_alone_is_not_a_result(tmp_path):
    run = _run_lighteval(tmp_path, "a/b,revision=main", "empty", "#!/bin/bash\nexit 0\n")
    assert run.returncode != 0
    assert "wrote no result" in run.stdout


def test_lm_harness_cache_reaches_contained_containers(script):
    """--contain clusters forward only the variables named here."""
    env_args = next(
        line
        for line in script.splitlines()
        if "SINGULARITY_ENV_ARGS=" in line and "--env" in line
    )
    assert "--env LM_HARNESS_CACHE_PATH=$LM_HARNESS_CACHE_PATH" in env_args


def test_lm_eval_request_cache_is_opt_in(script):
    """--cache_requests makes lm-eval ignore --limit while building contexts, so
    it stays off unless CACHE_REQUESTS is set."""
    assert "${CACHE_REQUESTS:+--cache_requests $CACHE_REQUESTS}" in script
    assert "--cache_requests true" not in script


def test_lm_eval_writes_out_the_first_sample(script):
    """--write_out logs the first prompt of each task. It is always passed."""
    assert "--write_out" in script


def test_lm_eval_can_run_code_tasks(script):
    """mbpp and humaneval run the generated code, which lm-eval and HF's
    code_eval metric refuse without these, also in --contain containers."""
    assert "--confirm_run_unsafe_code" in script
    assert "export HF_ALLOW_CODE_EVAL=1" in script
    assert "--env HF_ALLOW_CODE_EVAL=1" in script


def test_full_sample_logging_is_opt_in(script):
    """Saving every sample fills disk, so the flags stay off unless requested."""
    assert 'LOG_SAMPLES=""' in script
    assert script.count("--log_samples") == script.count("${LOG_SAMPLES:+--log_samples}")
    assert script.count("--save-details") == script.count(
        "${LOG_SAMPLES:+--save-details}"
    )
    # lm-eval (3 branches: packed venv, packed container, plain) + lmms-eval (4 branches)
    assert script.count("${LOG_SAMPLES:+--log_samples}") == 7
    assert script.count("${LOG_SAMPLES:+--save-details}") == 2  # venv and container


def test_log_samples_enables_harness_sample_dumps(tmp_path):
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, {"EVAL_OUTPUT_DIR": str(tmp_path), "HF_HOME": HF_HOME}),
    ):
        schedule_evals(
            models="EleutherAI/pythia-70m",
            tasks="hellaswag",
            n_shot=0,
            skip_checks=True,
            venv_path=str(tmp_path / "venv"),
            dry_run=True,
            log_samples=True,
        )
    script = next(iter(tmp_path.glob("**/submit_evals.sbatch"))).read_text()
    assert 'LOG_SAMPLES="true"' in script
