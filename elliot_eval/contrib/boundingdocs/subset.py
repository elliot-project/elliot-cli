"""The fixed, source-balanced question subset of the BoundingDocs v2.0 test split.

The test split holds 25,463 questions in 49 parquet shards (19 GB). FATURA alone
is 40 % of the questions, so a full-split average mostly measures one invoice
generator. The subset takes up to ``QUOTA`` questions per source, and
``RARE_QUOTA`` from a source with fewer than ``QUOTA`` test questions, from the
fewest bytes of shards that can supply them. The result is shipped as
``subset.json``; rebuild it with::

    python -m elliot_eval.contrib.boundingdocs.subset

Rebuilding from the same revision, quotas and seed reproduces the file exactly.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

HF_REPO = "letxbe/BoundingDocs"
REVISION = "dd2c05ae4d516bff617409ceb942d49f22452852"  # tag v2.0
SPLIT = "test"
QUOTA = 100
RARE_QUOTA = 20
SEED = 0
MANIFEST_PATH = Path(__file__).with_name("subset.json")


@dataclass(frozen=True, order=True)
class QuestionRef:
    """Where one question of the subset lives in the dataset."""

    shard: str
    source: str
    doc_id: str
    question_key: str


@dataclass(frozen=True)
class Manifest:
    """The subset as shipped: the pinned dataset and its questions in run order."""

    repo_id: str
    revision: str
    split: str
    quota: int
    rare_quota: int
    seed: int
    questions: tuple[QuestionRef, ...]

    @property
    def shards(self) -> list[str]:
        return sorted({q.shard for q in self.questions})


def source_quotas(totals: Mapping[str, int]) -> dict[str, int]:
    """Questions to draw from each source, given its number of test questions."""
    return {
        source: QUOTA if total >= QUOTA else min(RARE_QUOTA, total)
        for source, total in totals.items()
    }


def choose_shards(
    counts: Mapping[str, Mapping[str, int]],
    sizes: Mapping[str, int],
    quotas: Mapping[str, int],
) -> list[str]:
    """Greedily pick shards that cover every source quota with the fewest bytes.

    Each step takes the shard that adds the most still-missing questions per
    byte, ties broken by shard name, so the choice is deterministic.
    """
    have: Counter[str] = Counter()
    chosen: list[str] = []

    def missing() -> int:
        return sum(max(0, quota - have[source]) for source, quota in quotas.items())

    while missing():
        remaining = [shard for shard in sorted(counts) if shard not in chosen]

        def gain(shard: str) -> int:
            return sum(
                min(counts[shard].get(source, 0), max(0, quota - have[source]))
                for source, quota in quotas.items()
            )

        useful = [shard for shard in remaining if gain(shard) > 0]
        if not useful:
            raise ValueError(f"the shards cannot cover the quotas: {missing()} missing")
        best = max(useful, key=lambda shard: (gain(shard) / sizes[shard], shard))
        chosen.append(best)
        have.update(counts[best])
    return sorted(chosen)


def sample_questions(
    candidates: Iterable[QuestionRef], quotas: Mapping[str, int], seed: int
) -> list[QuestionRef]:
    """Draw each source's quota, then interleave sources round-robin.

    Interleaving makes ``--limit N`` runs cover every source instead of the
    first one only.
    """
    by_source: dict[str, list[QuestionRef]] = defaultdict(list)
    for ref in sorted(candidates):
        by_source[ref.source].append(ref)

    drawn: dict[str, list[QuestionRef]] = {}
    for source in sorted(quotas):
        pool = by_source.get(source, [])
        if len(pool) < quotas[source]:
            raise ValueError(
                f"{source}: {len(pool)} candidates for a quota of {quotas[source]}"
            )
        drawn[source] = random.Random(f"{seed}:{source}").sample(pool, quotas[source])

    ordered: list[QuestionRef] = []
    for rank in range(max(quotas.values(), default=0)):
        for source in sorted(drawn):
            if rank < len(drawn[source]):
                ordered.append(drawn[source][rank])
    return ordered


def select_subset(
    refs: list[QuestionRef], sizes: Mapping[str, int], seed: int = SEED
) -> list[QuestionRef]:
    """The subset of *refs* (every test question) given shard sizes in bytes."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for ref in refs:
        counts[ref.shard][ref.source] += 1
    quotas = source_quotas(Counter(ref.source for ref in refs))
    shards = set(choose_shards(counts, sizes, quotas))
    return sample_questions([r for r in refs if r.shard in shards], quotas, seed)


def manifest_to_dict(manifest: Manifest) -> dict:
    return {
        "repo_id": manifest.repo_id,
        "revision": manifest.revision,
        "split": manifest.split,
        "quota": manifest.quota,
        "rare_quota": manifest.rare_quota,
        "seed": manifest.seed,
        "questions": [asdict(q) for q in manifest.questions],
    }


def manifest_from_dict(data: Mapping) -> Manifest:
    return Manifest(
        repo_id=data["repo_id"],
        revision=data["revision"],
        split=data["split"],
        quota=data["quota"],
        rare_quota=data["rare_quota"],
        seed=data["seed"],
        questions=tuple(QuestionRef(**q) for q in data["questions"]),
    )


def dump_manifest(manifest: Manifest) -> str:
    """The manifest as JSON text, one question per line so diffs stay readable."""
    data = manifest_to_dict(manifest)
    questions = data.pop("questions")
    header = json.dumps(data, indent=1)[:-2]
    lines = ",\n  ".join(json.dumps(q, ensure_ascii=False) for q in questions)
    return f'{header},\n "questions": [\n  {lines}\n ]\n}}\n'


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    with open(path) as f:
        return manifest_from_dict(json.load(f))


def _list_test_questions() -> tuple[list[QuestionRef], dict[str, int]]:
    """Read every test question's location over HTTP, without the images."""
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    files = HfApi().list_repo_tree(
        HF_REPO, path_in_repo="data", revision=REVISION, repo_type="dataset"
    )
    sizes = {
        f.path.rsplit("/", 1)[-1]: f.size
        for f in files
        if f.path.rsplit("/", 1)[-1].startswith(f"{SPLIT}-")
    }
    fs = HfFileSystem()

    def read(shard: str) -> list[QuestionRef]:
        path = f"datasets/{HF_REPO}@{REVISION}/data/{shard}"
        with fs.open(path) as f:
            table = pq.read_table(f, columns=["source", "doc_id", "Q&A"])
        return [
            QuestionRef(shard=shard, source=source, doc_id=doc_id, question_key=key)
            for source, doc_id, qa in zip(
                table["source"].to_pylist(),
                table["doc_id"].to_pylist(),
                table["Q&A"].to_pylist(),
                strict=True,
            )
            for key in json.loads(qa)
        ]

    with ThreadPoolExecutor(8) as pool:
        refs = [ref for refs in pool.map(read, sorted(sizes)) for ref in refs]
    return refs, sizes


def build_manifest() -> Manifest:
    refs, sizes = _list_test_questions()
    return Manifest(
        repo_id=HF_REPO,
        revision=REVISION,
        split=SPLIT,
        quota=QUOTA,
        rare_quota=RARE_QUOTA,
        seed=SEED,
        questions=tuple(select_subset(refs, sizes)),
    )


if __name__ == "__main__":
    manifest = build_manifest()
    MANIFEST_PATH.write_text(dump_manifest(manifest))
    print(f"{len(manifest.questions)} questions from {len(manifest.shards)} shards")
