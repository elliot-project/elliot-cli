"""NotSoTiny task definitions (one per CVDP dataset release)."""

from __future__ import annotations

from elliot_eval.core.base_task import BaseTask

SUITE_NAME = "notsotiny"


class _NotSoTinyTask(BaseTask):
    release: str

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
            f"NotSoTiny {self.release}: Verilog module completion on Tiny Tapeout "
            "projects, scored with Icarus Verilog and Yosys formal equivalence."
        )

    @property
    def repo_name(self) -> str:
        return f"NotSoTiny-{self.release}-CVDP"

    @property
    def repo_id(self) -> str:
        return f"HPAI-BSC/{self.repo_name}"

    @property
    def jsonl_filename(self) -> str:
        return f"NotSoTiny-{self.release}-cvdp.jsonl"

    @property
    def hf_dataset_files(self) -> list[dict]:
        return [{"repo_id": self.repo_id, "patterns": [self.jsonl_filename]}]


class NotSoTiny2512Task(_NotSoTinyTask):
    release = "25-12"


class NotSoTiny2607Task(_NotSoTinyTask):
    release = "26-07"


TASKS: dict[str, _NotSoTinyTask] = {
    t.name: t for t in (NotSoTiny2512Task(), NotSoTiny2607Task())
}
