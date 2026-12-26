"""TerraScope-Bench task definition.

TerraScope-Bench (Shu et al., CVPR 2026) evaluates pixel-grounded geospatial
reasoning with multiple-choice questions about land cover in Sentinel-2 RGB
patches. The released dataset holds five of the paper's six sub-tasks
(3,549 questions); Building Change Estimation (288 questions in the paper)
has not been released.
"""

from elliot_eval.core.base_task import BaseTask

SUITE_NAME = "terrascope_bench"

HF_DATASET_REPO = "sy1998/TerraScope-Bench"
# Pinned so that every platform run scores the same 3,549 questions.
HF_DATASET_REVISION = "c00191b737bc01044e3de93fb4f18c5f33b83564"
HF_DATASET_FILE = "data/TerraScope_bench.parquet"


class TerraScopeBenchTask(BaseTask):
    """TerraScope-Bench: the five released sub-tasks, scored as one task."""

    @property
    def name(self) -> str:
        return "terrascope_bench"

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        # The benchmark ships a test split only.
        return [0]

    @property
    def task_group_name(self) -> str:
        # The image- prefix files the benchmark under the image modality on the
        # dashboard, which reads the modality from the group name.
        return "image-terrascope-bench"

    @property
    def description(self) -> str:
        return (
            "TerraScope-Bench (CVPR 2026): pixel-grounded geospatial reasoning, "
            "3,549 multiple-choice questions over the five released sub-tasks. "
            "TerraScope checkpoints run with TerraScope's own inference script "
            "(requires TERRASCOPE_DIR); other VLMs with the paper's baseline "
            "protocol through transformers."
        )

    @property
    def primary_metric(self) -> str:
        return "avg_accuracy"

    @property
    def hf_dataset_files(self) -> list[dict]:
        return [
            {
                "repo_id": HF_DATASET_REPO,
                "patterns": [HF_DATASET_FILE],
                "revision": HF_DATASET_REVISION,
            }
        ]
