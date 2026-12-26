"""OpenAI-compatible vLLM servers started inside the job.

The TimeSage-EV agent and its judge talk to models over the OpenAI API, so a
model that runs on the node is served with ``vllm.entrypoints.openai.api_server``
on 127.0.0.1 for the length of one run.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_START_TIMEOUT = (
    1800  # seconds; large checkpoints load slowly from network storage
)
_POLL_SECONDS = 5
_PR_SET_PDEATHSIG = 1

# Requests to 127.0.0.1 must never go through a cluster's HTTP proxy.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def visible_gpus(env: Mapping[str, str]) -> list[str]:
    """GPU ids this job may use: CUDA_VISIBLE_DEVICES, else 0..GPUS_PER_NODE-1."""
    ids = [d.strip() for d in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",")]
    ids = [d for d in ids if d]
    if ids:
        return ids
    raw = (env.get("GPUS_PER_NODE") or "").strip()
    return [str(i) for i in range(int(raw))] if raw.isdigit() else []


def split_gpus(gpus: list[str], with_judge: bool) -> tuple[list[str], list[str], bool]:
    """GPUs for the model server and for a judge server, and whether they share.

    The model gets every GPU when no judge is served; with a judge, the model
    gets the first half (rounded up) and the judge the rest. With one GPU (or
    none) both servers share it.
    """
    if not with_judge:
        return list(gpus), [], False
    if len(gpus) >= 2:
        k = (len(gpus) + 1) // 2
        return gpus[:k], gpus[k:], False
    return list(gpus), list(gpus), True


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def list_models(
    base_url: str, api_key: str | None = None, timeout: float = 10
) -> list[dict]:
    """The ``data`` list of GET {base_url}/models (raises on any failure)."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    opener = _DIRECT if _is_local(base_url) else urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    data = body.get("data") if isinstance(body, dict) else None
    return data if isinstance(data, list) else []


def context_length(base_url: str, model: str, api_key: str | None = None) -> int | None:
    """The served model's context length, when the server reports it (vLLM does)."""
    try:
        models = list_models(base_url, api_key)
    except Exception:  # noqa: BLE001 - best effort; not every server lists models
        return None
    entries = [m for m in models if isinstance(m, dict)]
    picked = [m for m in entries if m.get("id") == model] or (
        entries if len(entries) == 1 else []
    )
    value = picked[0].get("max_model_len") if picked else None
    return int(value) if isinstance(value, int) and value > 0 else None


def _server_process_setup() -> None:
    """Runs in the server process before vLLM starts.

    Its own session, so stop() can signal every vLLM process at once. On
    Linux, also a SIGTERM from the kernel when the job's Python process dies,
    so a job that is killed (ROW_TIMEOUT, scancel) does not leave a server
    holding the GPUs for the next evaluation.
    """
    os.setsid()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
        except Exception:  # noqa: BLE001 - best effort; stop() still runs on exit
            pass


def _is_local(url: str) -> bool:
    return "://127.0.0.1" in url or "://localhost" in url


def _has_flag(args: list[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in args)


@dataclass
class Server:
    """A running vLLM server."""

    name: str
    model: str
    base_url: str
    command: list[str]
    log_path: Path
    proc: subprocess.Popen
    max_model_len: int | None = None

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self, grace: float = 30) -> None:
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=30)

    def log_tail(self, lines: int = 30) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])


def vllm_command(
    model: str,
    *,
    port: int,
    gpus: list[str],
    shared: bool,
    extra_args: list[str],
    python: str | None = None,
) -> list[str]:
    cmd = [
        python or sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
    ]
    if len(gpus) > 1 and not _has_flag(extra_args, "--tensor-parallel-size"):
        cmd += ["--tensor-parallel-size", str(len(gpus))]
    if shared and gpus and not _has_flag(extra_args, "--gpu-memory-utilization"):
        cmd += ["--gpu-memory-utilization", "0.45"]
    return cmd + list(extra_args)


def start_vllm(
    name: str,
    model: str,
    *,
    gpus: list[str],
    shared: bool,
    extra_args: list[str],
    log_path: Path,
    env: Mapping[str, str],
    start_timeout: float = DEFAULT_START_TIMEOUT,
    python: str | None = None,
) -> Server:
    """Start a server and wait until it lists its model; raise if it never does."""
    port = free_port()
    cmd = vllm_command(
        model, port=port, gpus=gpus, shared=shared, extra_args=extra_args, python=python
    )
    proc_env = dict(env)
    if gpus:
        proc_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Starting the %s server on port %d (log: %s)", name, port, log_path)
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=proc_env,
            preexec_fn=_server_process_setup,
        )
    server = Server(
        name=name,
        model=model,
        base_url=f"http://127.0.0.1:{port}/v1",
        command=cmd,
        log_path=log_path,
        proc=proc,
    )
    deadline = time.monotonic() + start_timeout
    while True:
        if not server.alive():
            raise RuntimeError(
                f"The {name} server for {model} exited with status "
                f"{proc.returncode} before it was ready. Last lines of "
                f"{log_path}:\n{server.log_tail()}"
            )
        try:
            if list_models(server.base_url, timeout=5):
                break
        except Exception:  # noqa: BLE001 - not up yet
            pass
        if time.monotonic() > deadline:
            server.stop()
            raise RuntimeError(
                f"The {name} server for {model} was not ready after "
                f"{int(start_timeout)} s. Last lines of {log_path}:\n{server.log_tail()}"
            )
        time.sleep(_POLL_SECONDS)
    server.max_model_len = context_length(server.base_url, model)
    logger.info(
        "The %s server is ready: %s (context %s tokens)",
        name,
        server.base_url,
        server.max_model_len or "unknown",
    )
    return server
