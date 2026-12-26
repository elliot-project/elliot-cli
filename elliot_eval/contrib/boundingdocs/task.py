"""Task definition for the BoundingDocs v2.0 benchmark."""

from __future__ import annotations

from elliot_eval.contrib.boundingdocs.subset import load_manifest
from elliot_eval.core.base_task import BaseTask

SUITE_NAME = "boundingdocs"


class BoundingDocsTask(BaseTask):
    """940 test questions, balanced across the 11 sources of BoundingDocs v2.0."""

    @property
    def name(self) -> str:
        return "boundingdocs_v2_test"

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def task_group_name(self) -> str:
        return "image-boundingdocs"

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def primary_metric(self) -> str:
        return "anls"

    @property
    def description(self) -> str:
        return (
            "BoundingDocs v2.0 (ELLIOT): document question answering with the "
            "answer's location. A source-balanced test subset, scored with ANLS* "
            "on the answer and IoU on its bounding box."
        )

    @property
    def hf_dataset_files(self) -> list[dict]:
        manifest = load_manifest()
        return [
            {
                "repo_id": manifest.repo_id,
                "revision": manifest.revision,
                "patterns": [f"data/{shard}" for shard in manifest.shards],
            }
        ]
