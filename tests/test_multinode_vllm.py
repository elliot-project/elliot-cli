"""Multi-node vLLM (srun + torch.distributed.run across nodes in template.sbatch), gated by NODES>1 on vllm-routed runs."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from elliot_eval.main import schedule_evals


def _schedule_vllm(
    tmp_path,
    *,
    nodes=None,
    tp=None,
    gpus_per_node=None,
    max_new_tokens=None,
    task_groups="image-realworldqa",
    tasks=None,
    n_shot=None,
):
    env = {k: v for k, v in os.environ.items() if k not in ("NODES", "NODELIST")}
    env["EVAL_OUTPUT_DIR"] = str(tmp_path)
    env["LMMS_BACKEND"] = "vllm"
    if nodes is not None:
        env["NODES"] = str(nodes)
    if tp is not None:
        env["VLLM_TENSOR_PARALLEL_SIZE"] = str(tp)
    if gpus_per_node is not None:
        env["GPUS_PER_NODE"] = str(gpus_per_node)
    if max_new_tokens is not None:
        env["VLLM_MAX_NEW_TOKENS"] = str(max_new_tokens)
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env, clear=True),
    ):
        schedule_evals(
            models="Qwen/Qwen3.5-2B",
            task_groups=task_groups,
            tasks=tasks,
            n_shot=n_shot,
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )
    script_path = next(tmp_path.glob("**/submit_evals.sbatch"))
    return script_path.read_text(), script_path


def test_single_node_vllm_renders_multinode_disabled(tmp_path):
    """VLLM_MULTINODE="" at runtime means the accelerate-launch branch (present
    in the script as a runtime conditional, not templated away) never executes."""
    sbatch, script_path = _schedule_vllm(tmp_path, tp=1)
    assert 'VLLM_MULTINODE=""' in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_multinode_vllm_uses_torchrun_across_nodes(tmp_path):
    sbatch, script_path = _schedule_vllm(tmp_path, nodes=2, tp=8, gpus_per_node=4)
    assert 'VLLM_MULTINODE="1"' in sbatch
    assert "#SBATCH --nodes=2" in sbatch
    assert "#SBATCH --ntasks-per-node=1" in sbatch
    assert "MASTER_ADDR=" in sbatch
    assert "python -m torch.distributed.run" in sbatch
    assert "--rdzv_backend=c10d" in sbatch
    assert "NCCL_BLOCKING_WAIT" in sbatch
    assert "ray start" not in sbatch
    assert "distributed_executor_backend=ray" not in sbatch
    assert "accelerate launch --multi-gpu" not in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_multinode_vllm_requires_venv_path_at_run_time(tmp_path):
    """Container mode isn't wired for the multinode launch; the job script
    itself refuses at run time rather than silently running single-process."""
    sbatch, _ = _schedule_vllm(tmp_path, nodes=2, tp=8, gpus_per_node=4)
    assert '[ "$VLLM_MULTINODE" = "1" ] && [ -z "$VENV_PATH" ]' in sbatch


def test_mismatched_tensor_parallel_size_warns(tmp_path, capsys):
    _schedule_vllm(tmp_path, nodes=2, tp=1, gpus_per_node=4)
    assert "does not match" in capsys.readouterr().out


def test_single_node_vllm_packs_rows_across_idle_gpus(tmp_path):
    """TP=1 on a 4-GPU node: GPUS_PER_NODE/TP=4 rows should run concurrently,
    each pinned to its own CUDA_VISIBLE_DEVICES slice, instead of one row at
    a time with 3 GPUs idle (the exclusive-partition billing waste)."""
    sbatch, script_path = _schedule_vllm(tmp_path, tp=1, gpus_per_node=4)
    assert "VLLM_PACK_SIZE=$((4 / _vllm_tp))" in sbatch
    assert "_VLLM_PIDS+=($!)" in sbatch
    assert "_vllm_flush_batch" in sbatch
    assert "CUDA_VISIBLE_DEVICES=$_vllm_gpu_devices" in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_single_node_vllm_no_pack_when_tp_does_not_divide_evenly(tmp_path):
    """TP=3 on a 4-GPU node doesn't divide evenly: falls back to the
    sequential path (VLLM_PACK_SIZE stays 1) rather than mis-slicing GPUs."""
    sbatch, script_path = _schedule_vllm(tmp_path, tp=3, gpus_per_node=4)
    assert "tensor_parallel_size=3" in sbatch
    out = subprocess.run(
        ["bash", "-c", _pack_size_snippet(sbatch) + 'echo "$VLLM_PACK_SIZE"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "1"


def _pack_size_snippet(sbatch):
    start = sbatch.index("_vllm_tp=")
    end = sbatch.index("fi\n", start) + 3
    return sbatch[start:end]


def test_pack_size_evaluates_to_four_for_tp1_on_four_gpus(tmp_path):
    sbatch, _ = _schedule_vllm(tmp_path, tp=1, gpus_per_node=4)
    out = subprocess.run(
        ["bash", "-c", _pack_size_snippet(sbatch) + 'echo "$VLLM_PACK_SIZE"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "4"


def test_multinode_vllm_does_not_pack(tmp_path):
    """Packing is a single-node-only optimization; the multinode torchrun
    branch already spans every GPU on every node via one srun call."""
    sbatch, script_path = _schedule_vllm(tmp_path, nodes=2, tp=8, gpus_per_node=4)
    assert '[[ "$_lmms_adapter" == "vllm" && "$VLLM_PACK_SIZE" -gt 1 ]]' in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_mixed_vllm_and_text_tasks_keep_lm_eval_model_args(tmp_path):
    """Scheduling a vLLM-routed image task together with a text lm_eval task
    must preserve DefaultHFAdapter's --model_args for lm_eval."""
    sbatch, script_path = _schedule_vllm(
        tmp_path,
        tp=1,
        task_groups="image-realworldqa",
        tasks="hellaswag",
        n_shot=0,
    )
    assert 'LM_EVAL_MODEL_ARGS=pretrained="$model_path",trust_remote_code=True' in sbatch
    assert "model=$model_path,tensor_parallel_size=1" in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_vllm_max_new_tokens_default_and_override(tmp_path):
    """VLLMAdapter passes a small default max_new_tokens (16) so lmms-eval's
    max(task_limit, model_limit) respects per-task limits, overridable via
    VLLM_MAX_NEW_TOKENS."""
    sbatch_default, _ = _schedule_vllm(tmp_path / "default", tp=1)
    assert "max_new_tokens=16" in sbatch_default

    sbatch_custom, _ = _schedule_vllm(tmp_path / "custom", tp=1, max_new_tokens=256)
    assert "max_new_tokens=256" in sbatch_custom


def test_vllm_opt_in_does_not_hijack_default_routing(monkeypatch):
    from elliot_eval.constants import detect_lmms_model_type

    monkeypatch.delenv("LMMS_BACKEND", raising=False)
    assert detect_lmms_model_type("Qwen/Qwen3.5-2B") != "vllm"
    monkeypatch.setenv("LMMS_BACKEND", "vllm")
    assert detect_lmms_model_type("Qwen/Qwen3.5-2B") == "vllm"


def test_lm_eval_vllm_backend_and_gpu_packing(tmp_path):
    """LM_EVAL_BACKEND=vllm switches lm_eval to --model vllm with VLLMAdapter
    args and enables single-node GPU packing when TP divides GPUS_PER_NODE."""
    env = {
        "EVAL_OUTPUT_DIR": str(tmp_path),
        "LM_EVAL_BACKEND": "vllm",
        "GPUS_PER_NODE": "4",
        "VLLM_TENSOR_PARALLEL_SIZE": "1",
        "VLLM_ENFORCE_EAGER": "1",
    }
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env, clear=True),
    ):
        schedule_evals(
            models="Qwen/Qwen2.5-3B-Instruct",
            tasks="gsm8k",
            n_shot=0,
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )
    script_path = next(tmp_path.glob("**/submit_evals.sbatch"))
    sbatch = script_path.read_text()
    assert 'LM_EVAL_MODEL="vllm"' in sbatch
    assert (
        'LM_EVAL_MODEL_ARGS=pretrained="$model_path",tensor_parallel_size=1,gpu_memory_utilization=0.9,trust_remote_code=True,enforce_eager=True'
        in sbatch
    )
    assert "VLLM_PACK_SIZE=$((4 / _vllm_tp))" in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_lm_eval_vllm_with_chat_template_args_preserves_vllm_settings(tmp_path):
    """Combining LM_EVAL_BACKEND=vllm with --chat-template-args must keep
    tensor_parallel_size, gpu_memory_utilization, and enforce_eager in JSON model_args."""
    env = {
        "EVAL_OUTPUT_DIR": str(tmp_path),
        "LM_EVAL_BACKEND": "vllm",
        "VLLM_TENSOR_PARALLEL_SIZE": "2",
        "VLLM_ENFORCE_EAGER": "1",
    }
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env, clear=True),
    ):
        schedule_evals(
            models="Qwen/Qwen3-8B",
            tasks="gsm8k",
            n_shot=0,
            chat_template_args="enable_thinking=true",
            gen_kwargs="max_gen_toks=2048",
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )
    script_path = next(tmp_path.glob("**/submit_evals.sbatch"))
    sbatch = script_path.read_text()
    assert 'LM_EVAL_MODEL="vllm"' in sbatch
    assert r"\"tensor_parallel_size\": 2" in sbatch
    assert r"\"enforce_eager\": true" in sbatch
    assert r"\"enable_thinking\": true" in sbatch
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_vllm_qwen3_thinking_models_get_nothink_chat_template(tmp_path):
    """Under LMMS_BACKEND=vllm, Qwen3/3.5+ thinking models get the bundled
    no-think Jinja template per row (never leaking to non-Qwen models scheduled
    in the same run), unless VLLM_CHAT_TEMPLATE or enable_thinking=True overrides it."""
    env_mixed = {
        "EVAL_OUTPUT_DIR": str(tmp_path / "mixed"),
        "LMMS_BACKEND": "vllm",
    }
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env_mixed, clear=True),
    ):
        schedule_evals(
            models="Qwen/Qwen3.5-2B,llava-hf/llava-1.5-7b-hf",
            task_groups="image-realworldqa",
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )
    script_mixed = next((tmp_path / "mixed").glob("**/submit_evals.sbatch"))
    sbatch_mixed = script_mixed.read_text()
    # Must NOT be baked into the run-wide model_args (would leak to llava).
    assert "chat_template=" not in sbatch_mixed.split("VLLM_NOTHINK_CHAT_TEMPLATE=")[0]
    assert "vllm_nothink_qwen3.jinja" in sbatch_mixed
    # Extract the per-row bash logic and verify Qwen3.5 gets the template while LLaVA does not.
    var_line = next(
        line
        for line in sbatch_mixed.splitlines()
        if line.startswith("VLLM_NOTHINK_CHAT_TEMPLATE=")
    )
    start = sbatch_mixed.index('_lmms_row_args=""')
    end = sbatch_mixed.index("# lmms-eval's WenetSpeech", start)
    row_logic = sbatch_mixed[start:end]
    for model, expect_template in [
        ("Qwen/Qwen3.5-2B", True),
        ("llava-hf/llava-1.5-7b-hf", False),
        ("Qwen/Qwen2.5-VL-3B-Instruct", False),
    ]:
        out = subprocess.run(
            [
                "bash",
                "-c",
                f'{var_line}\n_lmms_adapter="vllm"\nmodel_path="{model}"\n{row_logic}\necho "$_lmms_row_args"',
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if expect_template:
            assert "vllm_nothink_qwen3.jinja" in out, model
        else:
            assert out == "", (model, out)
    subprocess.run(["bash", "-n", str(script_mixed)], check=True)

    env = {
        "EVAL_OUTPUT_DIR": str(tmp_path / "q35_think"),
        "LMMS_BACKEND": "vllm",
        "LMMS_MODEL_ARGS": "enable_thinking=True",
    }
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env, clear=True),
    ):
        schedule_evals(
            models="Qwen/Qwen3.5-2B",
            task_groups="image-realworldqa",
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )
    sbatch_think = next(
        (tmp_path / "q35_think").glob("**/submit_evals.sbatch")
    ).read_text()
    assert 'VLLM_NOTHINK_CHAT_TEMPLATE=""' in sbatch_think


def test_evalchemy_vllm_passes_debug_with_limit(tmp_path):
    sbatch, script_path = _schedule_vllm(tmp_path, tp=1)
    assert sbatch.count("${LIMIT:+--limit $LIMIT --debug}") == 2
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_relative_venv_path_is_resolved_before_cd(tmp_path):
    rel_venv = tmp_path / "my-venv"
    (rel_venv / "bin").mkdir(parents=True)
    sbatch, script_path = _schedule_vllm(tmp_path / "run", tp=1)
    assert 'VENV_PATH="$(cd "$VENV_PATH" && pwd)"' in sbatch
    out = subprocess.run(
        [
            "bash",
            "-c",
            f'cd "{tmp_path}" && VENV_PATH="my-venv" && '
            'if [ -n "$VENV_PATH" ] && [ -d "$VENV_PATH" ]; then VENV_PATH="$(cd "$VENV_PATH" && pwd)"; fi && '
            'cd / && echo "$VENV_PATH"',
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == str(rel_venv.resolve())
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_multinode_srun_captures_exit_code(tmp_path):
    """Multi-node srun branch must capture rc=$? so failed srun jobs don't report success."""
    sbatch, script_path = _schedule_vllm(tmp_path, nodes=2, tp=8)
    srun_idx = sbatch.index("_maybe_timeout srun")
    elif_idx = sbatch.index('elif [[ "$_lmms_adapter" == "vllm"', srun_idx)
    multinode_block = sbatch[srun_idx:elif_idx]
    assert "rc=$?" in multinode_block
    subprocess.run(["bash", "-n", str(script_path)], check=True)


def test_gpu_packing_with_chat_template_args_parses_tp(tmp_path):
    """GPU packing must extract tensor_parallel_size cleanly when --chat-template-args JSON-encodes lm_eval_model_args."""
    env = {
        "EVAL_BASE_DIR": str(tmp_path / "chat_pack"),
        "EVAL_OUTPUT_DIR": str(tmp_path / "chat_pack"),
        "HF_HOME": str(tmp_path / "hf"),
        "GPUS_PER_NODE": "4",
        "PARTITION": "booster",
        "ACCOUNT": "test",
        "TIME": "01:00:00",
        "LM_EVAL_BACKEND": "vllm",
        "VLLM_TENSOR_PARALLEL_SIZE": "2",
    }
    with (
        patch("elliot_eval.scheduler._load_cluster_env"),
        patch("elliot_eval.scheduler._num_jobs_in_queue", return_value=0),
        patch.dict(os.environ, env, clear=True),
    ):
        schedule_evals(
            models="Qwen/Qwen3-8B",
            tasks="gsm8k",
            n_shot=0,
            chat_template_args='{"enable_thinking": false}',
            skip_checks=True,
            venv_path=str(Path(sys.prefix)),
            dry_run=True,
        )
    script_path = next((tmp_path / "chat_pack").glob("**/submit_evals.sbatch"))
    sbatch = script_path.read_text()
    assert "_vllm_tp=2\n" in sbatch
    out = subprocess.run(
        ["bash", "-c", _pack_size_snippet(sbatch) + 'echo "$VLLM_PACK_SIZE"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "2"
    subprocess.run(["bash", "-n", str(script_path)], check=True)
