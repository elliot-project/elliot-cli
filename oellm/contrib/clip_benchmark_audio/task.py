"""CLIP_benchmark audio task registry (104 MAEB/MSEB/HEAR tasks on laion/clap-benchmark)."""

from __future__ import annotations

import re
from dataclasses import dataclass

SUITE_NAME = "clip_benchmark_audio"
TASK_NAME_PREFIX = "clip_benchmark_audio_"
CLAP_BENCHMARK_REPO = "laion/clap-benchmark"
# The revision CLIP_benchmark 1.7.1 reads (clip_benchmark.datasets.audio_data.REVISION;
# the README pins that version). Jobs run offline, so the plugin must pre-download this
# exact revision (the HF cache keeps one snapshot per revision).
CLAP_BENCHMARK_REVISION = "c3a9ff049e79521e23ec3917432f707011ed0962"
# HF models CLIP_benchmark loads besides the evaluated one: roberta-base, the text model
# of LAION-CLAP (OpenCLIP config CLAP-HTSAT-tiny-Roberta-base), for laion/clap-htsat-*.
# OpenCLIP reads only its config and tokenizer (weights come from the CLAP checkpoint),
# and snapshot_download of the whole renamed repo fails (Xet token 404).
AUX_HF_MODELS: tuple[dict, ...] = (
    {
        "repo_id": "roberta-base",
        "patterns": [
            "config.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    },
)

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

_BIRDSET = ("HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH", "XCL", "XCM")
_SVQ_LOCALES = ("EnAu", "EnGb", "EnIn", "EnPh", "EnUs")
_SVQ_TASKS = (
    ("ContinuousStability", "Corpus_Mean_CED"),
    ("DocumentInLangRetrievalSmallIndex", "MRR"),
    ("PassageInLangRetrieval", "MRR"),
    ("QueryReranking", "MAP"),
    ("SpanInLangReasoning", "GmeanF1"),
    ("SpeakerGenderClassification", "Accuracy"),
)

_MSEB_SPECS: tuple[tuple[str, str, str], ...] = (
    ("FSD50KTestClassification", "fsd50k", "mAP"),
    ("FSD50KTestClustering", "fsd50k", "VMeasure"),
    *((f"Birdset{c}Classification", f"birdset_{c}", "mAP") for c in _BIRDSET),
    *((f"BirdsetClustering{c}", f"birdset_{c}", "VMeasure") for c in _BIRDSET),
    *((f"SVQClustering{loc}", "svq", "VMeasure") for loc in _SVQ_LOCALES),
    *((f"SVQ{loc}{sfx}", "svq", m) for loc in _SVQ_LOCALES for sfx, m in _SVQ_TASKS),
)

_HEAR_TASKS = (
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
class AudioTaskSpec:
    name: str
    subset: str
    upstream_name: str
    split: str
    primary_metric: str

    @property
    def upstream_dataset(self) -> str:
        return f"{self.subset}/{self.upstream_name}"

    @property
    def hf_dataset_files(self) -> list[dict]:
        # the whole split directory (tars, files/, schemas/), as CLIP_benchmark reads it
        return [
            {
                "repo_id": CLAP_BENCHMARK_REPO,
                "revision": CLAP_BENCHMARK_REVISION,
                "patterns": [f"{self.subset}/{self.split}/*"],
            }
        ]


def _canonical(subset: str, upstream: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", upstream.lower()).strip("_")
    return f"{TASK_NAME_PREFIX}{subset}_{slug}"


CLIP_BENCHMARK_AUDIO_TASKS: tuple[AudioTaskSpec, ...] = (
    *(
        AudioTaskSpec(_canonical("maeb", u), "maeb", u, s, "main_score")
        for u, s in _MAEB_SPECS
    ),
    *(AudioTaskSpec(_canonical("mseb", u), "mseb", u, s, m) for u, s, m in _MSEB_SPECS),
    *(
        AudioTaskSpec(_canonical("hear", u), "hear", u, u.replace("-", "_"), "test_score")
        for u in _HEAR_TASKS
    ),
)
_BY_NAME = {t.name: t for t in CLIP_BENCHMARK_AUDIO_TASKS}
SMOKE_TASK_NAMES: tuple[str, ...] = (
    _canonical("maeb", "BeijingOpera"),
    _canonical("mseb", "BirdsetNBPClassification"),
    _canonical("hear", "beijing_opera-v1.0-hear2021-full"),
)


def get_task_spec(task_name: str) -> AudioTaskSpec:
    assert task_name in _BY_NAME, f"Unknown clip_benchmark_audio task: {task_name!r}"
    return _BY_NAME[task_name]
