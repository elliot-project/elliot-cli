"""Score NotSoTiny completions with each record's embedded CVDP harness."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from elliot_eval.contrib.notsotiny.data import Problem

SYNTAX_OK = "✓ Syntax check passed"
SCORE_TIMEOUT_S = 1800  # harness's own Yosys timeout is 900s


def extract_code(text: str) -> str:
    """Strip reasoning/fences and outer module/endmodule lines for generated.v."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    fenced = re.search(r"```(?:\w+)?\s*\n([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1)
    lines = [
        line
        for line in text.splitlines()
        if not line.strip().startswith(("module ", "endmodule"))
    ]
    return "\n".join(lines).strip() + "\n"


def score(problem: Problem, code: str, sif: str) -> tuple[bool, bool]:
    """Run the problem's harness inside *sif*; return (syntax_ok, equiv_ok)."""
    runtime = shutil.which("singularity") or shutil.which("apptainer") or "singularity"
    with tempfile.TemporaryDirectory(
        prefix="notsotiny-", ignore_cleanup_errors=True
    ) as td:
        run = Path(td)
        for rel, content in problem.harness_files.items():
            dest = run / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        (run / "code/rtl").mkdir(parents=True)
        (run / "code/rtl/generated.v").write_text(code)
        (run / "tmp").mkdir()  # harness writes fixed paths under /tmp
        binds = (
            f"{run}/src:/src:ro,{run}/scripts:/scripts:ro,{run}/code:/code,{run}/tmp:/tmp"
        )
        try:
            proc = subprocess.run(
                [
                    runtime,
                    "exec",
                    "--cleanenv",
                    "--bind",
                    binds,
                    sif,
                    "bash",
                    "/scripts/run_equiv_check.sh",
                ],
                capture_output=True,
                text=True,
                timeout=SCORE_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return False, False
        out = proc.stdout + proc.stderr
        return SYNTAX_OK in out, proc.returncode == 0
