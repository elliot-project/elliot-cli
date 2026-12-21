"""Every recipe that installs lighteval must keep out the releases that break it."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
RECIPES = [
    path
    for path in (
        ROOT / "docs" / "VENV.md",
        ROOT / ".github" / "sky" / "slurm-integration.yaml",
        *sorted((ROOT / "containers").glob("*.def")),
    )
    if "lighteval.git" in path.read_text()
]


@pytest.mark.parametrize("path", RECIPES, ids=lambda path: path.name)
def test_lighteval_install_pins(path):
    installs = re.findall(r"uv tool install.*?lighteval\.git", path.read_text(), re.S)
    assert installs
    for install in installs:
        # lighteval calls both in ways that their next major version dropped.
        assert '"xxhash<4"' in install
        assert '"huggingface-hub<2"' in install
