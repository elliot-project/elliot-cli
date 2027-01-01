"""Loading the subset's questions with the page that holds each answer."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field

from elliot_eval.contrib.boundingdocs.metrics import Box, union_box
from elliot_eval.contrib.boundingdocs.subset import Manifest, QuestionRef

logger = logging.getLogger(__name__)


@dataclass
class Sample:
    """One question asked on the page of its first answer (the oracle page)."""

    question_key: str
    source: str
    doc_id: str
    question: str
    answer: str
    page: int
    gt_box: Box
    encoded_page: dict = field(repr=False, default_factory=dict)


def build_sample(ref: QuestionRef, qa: dict, doc_images: list[dict]) -> Sample:
    """The sample for *ref* from its document's ``Q&A`` dict and page images.

    Like the reference implementation it asks the rephrased question (identical
    to the original one for human-written questions) and scores the first
    answer, on that answer's page, against the union of its word boxes.
    """
    item = qa[ref.question_key]
    first = item["answers"][0]
    page = int(first["page"])
    if not 1 <= page <= len(doc_images):
        raise ValueError(
            f"{ref.question_key}: answer on page {page} of a {len(doc_images)}-page document"
        )
    return Sample(
        question_key=ref.question_key,
        source=ref.source,
        doc_id=ref.doc_id,
        question=item.get("rephrased_question") or item["question"],
        answer=str(first["value"]),
        page=page,
        gt_box=union_box(first["location"]),
        encoded_page=doc_images[page - 1],
    )


def decode_page(sample: Sample):
    import io

    from PIL import Image

    entry = sample.encoded_page
    if entry.get("bytes") is not None:
        return Image.open(io.BytesIO(entry["bytes"])).convert("RGB")
    return Image.open(entry["path"]).convert("RGB")


def load_samples(manifest: Manifest, limit: int | None = None) -> list[Sample]:
    """The first *limit* questions of the subset (all if None), in manifest order."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    refs = list(manifest.questions[:limit] if limit else manifest.questions)
    by_shard: dict[str, list[QuestionRef]] = defaultdict(list)
    for ref in refs:
        by_shard[ref.shard].append(ref)

    samples: dict[QuestionRef, Sample] = {}
    for shard, shard_refs in sorted(by_shard.items()):
        path = hf_hub_download(
            manifest.repo_id,
            f"data/{shard}",
            repo_type="dataset",
            revision=manifest.revision,
        )
        doc_ids = sorted({ref.doc_id for ref in shard_refs})
        table = pq.read_table(
            path,
            columns=["source", "doc_id", "doc_images", "Q&A"],
            filters=[("doc_id", "in", doc_ids)],
        )
        docs: dict[tuple[str, str], dict] = {}
        for row in table.to_pylist():
            key = (row["source"], row["doc_id"])
            if key in docs:
                raise ValueError(f"{shard}: document {key} appears twice")
            docs[key] = row
        for ref in shard_refs:
            row = docs.get((ref.source, ref.doc_id))
            if row is None:
                raise ValueError(f"{shard}: document {ref.source}/{ref.doc_id} not found")
            samples[ref] = build_sample(ref, json.loads(row["Q&A"]), row["doc_images"])
        logger.info("%s: %d questions", shard, len(shard_refs))
    return [samples[ref] for ref in refs]
