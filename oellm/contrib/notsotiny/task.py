"""NotSoTiny task definitions: one task per dataset release.

@inproceedings{10.1145/3770743.3804379,
    author = {Ghorab, Razine Moundir and Parisi, Emanuele and Gutierrez, Cristian. and Alberti-Binimelis, Miquel and Moreto, Miquel and Garcia-Gasulla, Dario and Kestor, Gokcen},
    title = {NotSoTiny: A Large, Living Benchmark for RTL Code Generation},
    year = {2026},
    isbn = {9798400722547},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    url = {https://doi.org/10.1145/3770743.3804379},
    doi = {10.1145/3770743.3804379},
    booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference},
    articleno = {176},
    numpages = {7},
    location = {Long Beach, CA, USA},
    series = {DAC '26}
}
"""

from __future__ import annotations

from oellm.core.base_task import BaseTask
from oellm.task_groups import DatasetSpec

SUITE_NAME = "notsotiny"


class _NotSoTinyTask(BaseTask):
    """Shared definition; subclasses only name the release."""

    release: str  # e.g. "25-12"

    @property
    def name(self) -> str:
        return f"notsotiny_{self.release.replace('-', '_')}"

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def primary_metric(self) -> str:
        return "equiv_pass@1"

    @property
    def description(self) -> str:
        return (
            f"NotSoTiny {self.release}: complete a missing Verilog module inside a "
            "full Tiny Tapeout project; scored by Icarus Verilog syntax check and "
            "Yosys formal equivalence against the golden module. Inference goes "
            "through an OpenAI-compatible endpoint."
        )

    @property
    def dataset_specs(self) -> list[DatasetSpec]:
        # Not loaded through `datasets`: the 25-12 release does not even load
        # that way (empty `context` struct). The JSONL is read directly.
        return []

    @property
    def hf_dataset_files(self) -> list[dict]:
        # Downloaded into HF_HOME on the login node before submission.
        return [
            {
                "repo_id": f"HPAI-BSC/NotSoTiny-{self.release}-CVDP",
                "patterns": [f"NotSoTiny-{self.release}-cvdp.jsonl"],
            }
        ]


class NotSoTiny2512Task(_NotSoTinyTask):
    release = "25-12"


class NotSoTiny2607Task(_NotSoTinyTask):
    release = "26-07"


TASKS: dict[str, _NotSoTinyTask] = {
    t.name: t for t in (NotSoTiny2512Task(), NotSoTiny2607Task())
}
