"""CLIP_benchmark audio task registry (MAEB, MSEB, HEAR).

Covers all 104 audio embedding tasks shipped with LAION-AI/CLIP_benchmark:
- 30 MAEB tasks (28 splits in ``laion/clap-benchmark``)
- 57 MSEB tasks (12 splits in ``laion/clap-benchmark``)
- 17 HEAR tasks (17 splits in ``laion/clap-benchmark``)

Every task declares ``hf_dataset_files`` for only its own
``<subset>/<split>/*.tar`` files in ``laion/clap-benchmark`` so scheduling a
single task or sub-group never stages the entire repository.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from oellm.core.base_task import BaseTask

SUITE_NAME = "clip_benchmark_audio"
TASK_NAME_PREFIX = "clip_benchmark_audio_"

DEFAULT_CLAP_BENCHMARK_REPO = "laion/clap-benchmark"
# Updated to the pinned layout-2 commit once LAION-AI/CLIP_benchmark#161 lands.
DEFAULT_CLAP_BENCHMARK_REVISION: str | None = None


def resolve_clap_benchmark_source() -> tuple[str, str | None]:
    """Return ``(repo_id, revision)`` from installed ``clip_benchmark.cli`` if available."""
    try:
        from clip_benchmark import cli as cb_cli

        repo = getattr(cb_cli, "CLAP_BENCHMARK", DEFAULT_CLAP_BENCHMARK_REPO)
        rev = getattr(cb_cli, "CLAP_BENCHMARK_REVISION", DEFAULT_CLAP_BENCHMARK_REVISION)
        return repo, rev
    except Exception:  # noqa: BLE001
        return DEFAULT_CLAP_BENCHMARK_REPO, DEFAULT_CLAP_BENCHMARK_REVISION


# (upstream_task_name, laion/clap-benchmark split)
_MAEB_SPECS: tuple[tuple[str, str], ...] = (
    ("BeijingOpera", "beijing_opera"),
    ("BirdCLEF", "birdclef25_mini"),
    ("CREMA_D", "crema_d"),
    ("CREMA_DClustering", "crema_d"),
    ("CREMADPairClassification", "CREMADPairClassification"),
    ("ClothoT2ARetrieval", "Clotho"),
    ("CommonLanguageAgeDetection", "commonlanguage_age_mini"),
    ("CommonVoiceMini21T2ARetrieval", "common_voice_21_0_mini"),
    ("FSD2019Kaggle", "fsdkaggle2019_parquet"),
    ("FleursT2ARetrieval", "fleurs"),
    ("GTZANAudioReranking", "GTZANAudioReranking"),
    ("GTZANGenre", "gtzan_genre"),
    ("GigaSpeechT2ARetrieval", "gigaspeech_t2a"),
    ("IEMOCAPGender", "iemocap"),
    ("JamAltArtistA2ARetrieval", "jam_alt_lines"),
    ("JamAltLyricA2TRetrieval", "jam_alt_lines"),
    ("MACST2ARetrieval", "MACS_t2a"),
    ("MInDS14", "minds14_multilingual"),
    ("MridinghamTonic", "mridingham_tonic"),
    ("NMSQAPairClassification", "NMSQAPairClassification"),
    ("RavdessZeroshot", "RavdessZeroshot"),
    ("SIBFLEURS", "sib_fleurs_multilingual_mini"),
    ("SpeechCommandsZeroshotv0.02", "SpeechCommandsZeroshotv0_02"),
    ("SpokenSQuADT2ARetrieval", "spoken_squad_t2a"),
    ("UrbanSound8KT2ARetrieval", "Urbansound8K_t2a"),
    ("VehicleSoundClustering", "Vehicle_sounds_classification_dataset"),
    ("VoxCelebSA", "voxceleb_sentiment"),
    ("VoxPopuliAccentPairClassification", "VoxPopuliAccentPairClassificationFiltered"),
    ("VoxPopuliGenderClustering", "mini_voxpopuli"),
    ("VoxPopuliLanguageID", "voxpopuli_mini"),
)

_BIRDSET_CONFIGS: tuple[str, ...] = (
    "HSN",
    "NBP",
    "NES",
    "PER",
    "POW",
    "SNE",
    "SSW",
    "UHH",
    "XCL",
    "XCM",
)

_SVQ_LOCALES: tuple[str, ...] = ("EnAu", "EnGb", "EnIn", "EnPh", "EnUs")

_SVQ_TASK_METRICS: tuple[tuple[str, str], ...] = (
    ("ContinuousStability", "Corpus_Mean_CED"),
    ("DocumentInLangRetrievalSmallIndex", "MRR"),
    ("PassageInLangRetrieval", "MRR"),
    ("QueryReranking", "MAP"),
    ("SpanInLangReasoning", "GmeanF1"),
    ("SpeakerGenderClassification", "Accuracy"),
)

# (upstream_task_name, laion/clap-benchmark split, primary_metric)
_MSEB_SPECS: tuple[tuple[str, str, str], ...] = (
    ("FSD50KTestClassification", "fsd50k", "mAP"),
    ("FSD50KTestClustering", "fsd50k", "VMeasure"),
    *tuple(
        (f"Birdset{c}Classification", f"birdset_{c}", "mAP") for c in _BIRDSET_CONFIGS
    ),
    *tuple(
        (f"BirdsetClustering{c}", f"birdset_{c}", "VMeasure") for c in _BIRDSET_CONFIGS
    ),
    *tuple((f"SVQClustering{loc}", "svq", "VMeasure") for loc in _SVQ_LOCALES),
    *tuple(
        (f"SVQ{loc}{suffix}", "svq", metric)
        for loc in _SVQ_LOCALES
        for suffix, metric in _SVQ_TASK_METRICS
    ),
)

_HEAR_TASKS: tuple[str, ...] = (
    "beijing_opera-v1.0-hear2021-full",
    "dcase2016_task2-hear2021-full",
    "esc50-v2.0.0-full",
    "fsd50k-v1.0-full",
    "gunshot_triangulation-v1.0-full",
    "libricount-v1.0.0-hear2021-full",
    "mridangam_stroke-v1.5-full",
    "mridangam_tonic-v1.5-full",
    "nsynth_pitch-v2.2.3-50h",
    "nsynth_pitch-v2.2.3-5h",
    "speech_commands-v0.0.2-5h",
    "speech_commands-v0.0.2-full",
    "tfds_crema_d-1.0.0-full",
    "tfds_gtzan-1.0.0-full",
    "tfds_gtzan_music_speech-1.0.0-full",
    "vox_lingua_top10-hear2021-full",
    "vocal_imitation-v1.1.3-full",
)


@dataclass(frozen=True)
class ClipBenchmarkAudioTaskSpec:
    """Metadata for one CLIP_benchmark audio task (MAEB, MSEB, or HEAR)."""

    name: str
    subset: str  # "maeb" | "mseb" | "hear"
    upstream_name: str  # e.g. "BeijingOpera", "BirdsetNBPClassification"
    split: str  # split folder inside laion/clap-benchmark
    primary_metric: str

    @property
    def upstream_dataset(self) -> str:
        return f"{self.subset}/{self.upstream_name}"

    @property
    def hf_dataset_files(self) -> list[dict]:
        repo, revision = resolve_clap_benchmark_source()
        entry: dict = {
            "repo_id": repo,
            "patterns": [f"{self.subset}/{self.split}/*.tar"],
        }
        if revision:
            entry["revision"] = revision
        return [entry]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _canonical_name(subset: str, upstream_name: str) -> str:
    return f"{TASK_NAME_PREFIX}{subset}_{_slug(upstream_name)}"


CLIP_BENCHMARK_AUDIO_TASKS: tuple[ClipBenchmarkAudioTaskSpec, ...] = (
    tuple(
        ClipBenchmarkAudioTaskSpec(
            name=_canonical_name("maeb", upstream),
            subset="maeb",
            upstream_name=upstream,
            split=split,
            primary_metric="main_score",
        )
        for upstream, split in _MAEB_SPECS
    )
    + tuple(
        ClipBenchmarkAudioTaskSpec(
            name=_canonical_name("mseb", upstream),
            subset="mseb",
            upstream_name=upstream,
            split=split,
            primary_metric=metric,
        )
        for upstream, split, metric in _MSEB_SPECS
    )
    + tuple(
        ClipBenchmarkAudioTaskSpec(
            name=_canonical_name("hear", upstream),
            subset="hear",
            upstream_name=upstream,
            split=upstream.replace("-", "_"),
            primary_metric="test_score",
        )
        for upstream in _HEAR_TASKS
    )
)

_BY_NAME: dict[str, ClipBenchmarkAudioTaskSpec] = {
    t.name: t for t in CLIP_BENCHMARK_AUDIO_TASKS
}

SMOKE_TASK_NAMES: tuple[str, ...] = (
    _canonical_name("maeb", "BeijingOpera"),
    _canonical_name("mseb", "BirdsetNBPClassification"),
    _canonical_name("hear", "beijing_opera-v1.0-hear2021-full"),
)


def get_task_spec(task_name: str) -> ClipBenchmarkAudioTaskSpec:
    """Return the :class:`ClipBenchmarkAudioTaskSpec` for *task_name*."""
    try:
        return _BY_NAME[task_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown clip_benchmark_audio task {task_name!r}. "
            f"Expected one of {len(_BY_NAME)} registered tasks "
            f"(e.g. 'clip_benchmark_audio_maeb_beijingopera')."
        ) from exc


class ClipBenchmarkAudioTask(BaseTask):
    """BaseTask wrapper around a :class:`ClipBenchmarkAudioTaskSpec`."""

    def __init__(self, spec: ClipBenchmarkAudioTaskSpec) -> None:
        self._spec = spec

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def suite(self) -> str:
        return SUITE_NAME

    @property
    def n_shots(self) -> list[int]:
        return [0]

    @property
    def primary_metric(self) -> str:
        return self._spec.primary_metric

    @property
    def description(self) -> str:
        return (
            f"CLIP_benchmark audio ({self._spec.subset.upper()}) task "
            f"{self._spec.upstream_dataset}."
        )

    @property
    def hf_dataset_files(self) -> list[dict]:
        return self._spec.hf_dataset_files
