"""Scoring with the harness embedded in each CVDP record.

Every record ships ``scripts/run_equiv_check.sh`` plus ``src/input_project.v``
and ``src/golden_solution.v``. The script inserts ``/code/rtl/generated.v``
between the project's markers, runs an Icarus Verilog syntax check, then a
Yosys equivalence check against the golden module; it exits 0 only if both
pass. We run it verbatim in the eval image (NOTSOTINY_EVAL_SIF), one private
directory per sample.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from math import comb
from pathlib import Path

from oellm.contrib.notsotiny.data import Problem

SYNTAX_OK = "✓ Syntax check passed"
# The script's own Yosys timeout is 900 s; this only guards against a hang.
SCORE_TIMEOUT_S = 1800


def extract_code(text: str) -> str:
    """Model answer -> module body for ``generated.v``.

    Drops reasoning before ``</think>``, keeps the first fenced code block if
    any, and removes ``module``/``endmodule`` lines (the project template
    already has them), as TuRTLe's NotSoTiny task does.
    """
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


def score(problem: Problem, code: str, sif: str) -> dict:
    """Run the record's harness on ``code``; returns syntax/equiv pass flags."""
    run = Path(tempfile.mkdtemp(prefix="notsotiny-"))
    try:
        for rel, content in problem.harness_files.items():
            (run / rel).parent.mkdir(parents=True, exist_ok=True)
            (run / rel).write_text(content)
        (run / "code/rtl").mkdir(parents=True)
        (run / "code/rtl/generated.v").write_text(code)
        # The script writes fixed file names into /tmp: give each run its own.
        (run / "tmp").mkdir()
        binds = (
            f"{run}/src:/src:ro,{run}/scripts:/scripts:ro,{run}/code:/code,{run}/tmp:/tmp"
        )
        try:
            proc = subprocess.run(
                [
                    "singularity",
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
            return {"syntax": False, "equiv": False, "log": "scoring timed out"}
        out = proc.stdout + proc.stderr
        return {
            "syntax": SYNTAX_OK in out,
            "equiv": proc.returncode == 0,
            "log": out[-2000:],
        }
    finally:
        shutil.rmtree(run, ignore_errors=True)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
