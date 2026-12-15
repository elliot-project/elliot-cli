"""The job-script tests must not run the host's shell start-up files."""

import os
import subprocess
import sys
from pathlib import Path

ROUTING_TEST = (
    "tests/test_lmms_eval_routing.py::test_model_class_named_in_the_suite_is_used_as_is"
)


def test_a_bash_env_from_the_host_does_not_run_in_the_job_script_tests(tmp_path):
    """Lmod sets BASH_ENV to a script that calls uname. The job-script tests
    put a fake uname, itself a bash script, first on PATH, so a BASH_ENV that
    reached their bash would start shells without end. Run one such test with
    a BASH_ENV like that: it passes, and the script is never read."""
    read_log = tmp_path / "read.log"
    startup = tmp_path / "bash_env.sh"
    # stops by itself after 20 nested shells: if the host's BASH_ENV ever gets
    # through again, this test fails instead of filling the process table
    startup.write_text(
        "export _NESTED=$(( ${_NESTED:-0} + 1 ))\n"
        f'echo "$_NESTED" >> "{read_log}"\n'
        'if [ "$_NESTED" -lt 20 ]; then uname -s > /dev/null; fi\n'
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", ROUTING_TEST],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "BASH_ENV": str(startup)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:]
    assert not read_log.exists(), "a test's bash read the host's BASH_ENV"
