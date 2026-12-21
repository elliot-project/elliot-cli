# Changelog

Notable changes to oellm-eval, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/) as described in
[docs/RELEASING.md](docs/RELEASING.md). Changes before 0.3.0b1 are recorded only in the
git history.

"Changed results" lists everything that can make a task's numbers differ from the
previous version: tasks, languages, shots, metrics, prompts, datasets and scoring. Check
it before comparing runs made with different versions.

## [Unreleased]

<!-- One line per change, under the matching heading. Empty headings are removed at release. -->

### Changed results

- SIB-200 (`sib200-eu`) runs 10-shot instead of 0-shot, with few-shot examples taken from the start of the train split. Few-shot runs previously drew them from the label-sorted test split, so every example was science/technology and scores sat at 0.25, that label's share (#137).
- XCSQA (`xcsqa-eu`) uses CommonsenseQA's prompt with lettered choices (A to E), runs 10-shot instead of 0-shot with examples drawn at random from the validation split, and scores `acc` instead of `acc_norm` (#142).
- LUMI container: `lm-eval[api,tasks]` 0.4.13 with `datasets>=4` and `transformers<5.20`, PolyMath's scoring dependencies, and patches so `dclm-core-22`'s `agieval_lsat_ar`, `squadv2` and `coqa` run at n_shot>0. Applies once the image is rebuilt (#130).
- `belebele-eu-cf` no longer runs Latvian, Lithuanian, Maltese and Slovenian, whose cf tasks lighteval can't build (huggingface/lighteval#1471). `belebele-eu-5-shot` still covers them.
- lighteval's corpus chrF, chrF++ and TER score every translation, as its BLEU does, instead of the first one alone. This changes every `flores-200-eu-to-eng` and `flores-200-eng-to-eu` chrF++ score; earlier ones are not comparable (#169, huggingface/lighteval#1112).
- lighteval starts every evaluation with an empty cache. It kept its answers inside the checkpoint folder and reused them by path, so a checkpoint replaced by new weights in the same folder got the scores of the old ones.
- `collect` keeps the 4-bit, 8-bit and full-precision scores of a task as separate rows. The newest one used to replace the others.

### Added

- `timeseries-timesage-ev` task group: TimeSage-EV, agentic analysis of 20 public time series over 24 data releases each. One agent episode per scenario with the reference's own runner, agent and four-axis evaluator, read from a local clone (`TIMESAGE_EV_DIR`); a judge model is required.
- `image-boundingdocs` task group: BoundingDocs v2.0 (ELLIOT), document question answering with the answer's bounding box, on a fixed 940-question test subset balanced over its 11 sources. Scored with ANLS* on the answer and IoU on its box (`boundingdocs` extra).
- `bpb-corpus` task group: bits-per-byte on WikiText-2 for comparing small models.
- `bpb-flores-eu` task group: bits-per-byte on FLORES-200 devtest in the 36 OpenEuroLLM target languages.
- `bpb-mc-en` task group: gold-answer bits-per-byte on seven English multiple-choice tasks.
- Template and docs for bits-per-byte on your own text (`custom_lm_eval_tasks/corpus_bpb`).
- lm-eval runs pass `--write_out` by default, and `--log_samples` saves every sample when requested.
- Add MareNostrum 5 cluster (`marenostrum5`). Users need to export their own `ACCOUNT`, `EVAL_BASE_DIR` and `HF_HOME`. New optional cluster settings `QOS` and `CPUS_PER_TASK` required for MN5 to accept jobs and `SLURM_MEM: "none"` drops `--mem`.
- NotSoTiny RTL benchmark contrib plugin (`notsotiny-26-07`, `notsotiny-25-12`) (#64).
- CLIP_benchmark image and audio contrib plugins (`image-clip-benchmark*`, `audio-clip-benchmark*`, `audio-clip-benchmark-{maeb,mseb,hear}`) (#70).

### Changed

### Fixed

- lm-eval's code tasks (`mbpp`, `humaneval`) run: the job passes `--confirm_run_unsafe_code` and sets `HF_ALLOW_CODE_EVAL=1`.
- `xcsqa-eu` names `acc` as its primary metric. It still named `acc_norm`, which #142 stopped computing, so `collect` kept every metric for XCSQA.
- `collect` no longer reports lm-eval's `sample_len` document count as a metric for tasks outside the task groups or with `--fetch_all_metrics`.
- `--limit` now shortens evalchemy's benchmarks (`reasoning`: MATH500, GPQADiamond, AIME24, ...). They ignored it and ran in full; they now get `--debug`, which runs the first 2 questions (10 for LiveCodeBench) whatever the limit, and `schedule` warns about it (#154).
- lighteval no longer writes into checkpoint folders, so read-only checkpoints work. Its old cache folders, in the checkpoints and in `$HF_HOME/lighteval`, are not used any more and can be deleted.
- `compare` and the Markdown table of `collect` mark scores from quantized models, and `compare` also those from `--limit` runs. `collect --check` no longer takes a quantized result for a full-precision job.
- `--config` files can set `chat_template_args`, `gen_kwargs`, `nodelist` and `allow_missing_judge`. They were ignored with a warning.
- The lm-eval version check for `dclm-core-22` also covers `--task-groups all`, and its tasks scheduled with `--tasks` or a CSV give a warning.
- A new lighteval install starts again: huggingface-hub 2 broke it, so docs/VENV.md and the JUPITER, JURECA and Snellius recipes now ask for `huggingface-hub<2`. Applies to the images once they are rebuilt.
- The contributing guide names `metric:` as the key for a task's main metric. `task_metrics:`, which it named before, is not read.

### Removed

## [0.3.0] - 2026-10-20

### Added

- `oellm-eval --version` prints the version, the git commit a `git+` install came from,
  and the versions of the evaluation harnesses and the libraries they depend on.
- Versioned releases: `main` carries the next release as a beta (starting at 0.3.0b1),
  releases are git tags, and the `stable` branch follows the latest release. See
  [docs/RELEASING.md](docs/RELEASING.md).
- Issue forms. A bug report asks for the output of `oellm-eval --version`, the cluster,
  the runtime, the command and the logs. Blank issues are disabled.
- This changelog, and a pull request template that asks for an entry in it.
