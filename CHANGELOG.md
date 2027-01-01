# Changelog

Notable changes to ELLIOT Eval (called oellm-eval before), newest first. The format follows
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
- Image, video and audio groups run on lmms-eval 0.7.4 instead of 0.7.2. Not comparable with earlier scores: MMStar (every question counts the same, as in the official scorer; before, every sub-category did), MMMU (reading of open answers, transparent images get a white background), MathVista (transparent images), MMMU-Pro (reading of answers), EgoSchema (answers of at most 16 tokens), VoiceBench (judge prompt), and video groups with Qwen3-VL (larger frames) or LLaVA-Video (reading of videos).
- With lmms-eval 0.7.4, RealWorldQA, MMBench, MMStar, VideoMMMU and Video-MME find the answer letter in a new way, and MathVision and OCRBench accept more spellings of a right answer. Short answers score as before.
- PolyMath (`polymath-eu-*`) accepts answers such as `2^8` for `256` or `n(n+1)/2` in every environment, as the original scorer does. Before, that needed antlr 4.11, which most containers don't have.

### Added

- vLLM backend for `lmms-eval` (`LMMS_BACKEND=vllm`) and `lm-eval-harness` (`LM_EVAL_BACKEND=vllm`) via `VLLMAdapter`, single-node GPU packing on full-node partitions (e.g. JUPITER), and multi-node vLLM launch (`NODES>1`) via `srun` + `torch.distributed.run` (#58).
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
- Seven task groups that run on lmms-eval: `image-countbench`, `image-pixmo-count`, `video-worldsense`, `audio-mmar`, `audio-mmau` (test-mini), `audio-open-asr` (Earnings-22, GigaSpeech, SPGISpeech and Common Voice) and `audio-voicebench-no-judge` (OpenBookQA, MMSU and AdvBench).

### Changed

- The README now starts with a local evaluation. Find all core groups in the [benchmark catalogue](docs/BENCHMARKS.md) and advanced options in the [running](docs/RUNNING.md) and [results](docs/RESULTS.md) guides.
- The project is now called ELLIOT Eval. The command is `elliot-eval`, the Python package `elliot_eval`, its environment variables start with `ELLIOT_`, the dashboard token belongs in `~/.config/elliot-eval/dash_token`, and `--local` runs write to `./elliot-output`. The old names still work and say what to use instead. `uv tool upgrade oellm-eval` doesn't work across the rename: run `uv tool uninstall oellm-eval` (in a venv `uv pip uninstall oellm-eval`) and install again. Let queued jobs finish first: their scripts name files of the old version.
- lmms-eval 0.7.4 comes from PyPI, in one command with our extras; the clone is no longer needed. Existing venvs have to be updated, `schedule` refuses an older lmms-eval ([docs/VENV.md](docs/VENV.md#updating-lmms-eval)).
- 32 image, video and audio datasets have new names on the Hub (`lmms-lab/VQAv2` is now `lmms-lab-encoder/VQAv2`), and `schedule` downloads them under the new name. [docs/VENV.md](docs/VENV.md#updating-lmms-eval) shows how to keep using the copies you have.
- The `image` and `video` extras install on ARM (JUPITER, Macs) with `decord2` as the video reader. The venv for newer Qwen models gets `decord2` too; it had no video reader, so video groups failed there.
- lm-eval's `minerva_math` tasks (`--tasks` only) need antlr 4.11 and don't run in the general venv any more, because lmms-eval 0.7.4 needs 4.13. They run in a venv with `lm-eval[math]` and no lmms-eval.

### Fixed

- `image-ocrbench-v2` runs in the general venv. Packages it loads were missing there, and nltk 3.10 refuses its long texts (now `nltk<3.10`). Its text-spotting questions also need `Polygon3`; `schedule` refuses the task without it, however it is scheduled, because they would all score 0.
- Whisper models get a real score on VoxPopuli. The task allows more tokens than Whisper can write, and lmms-eval hid the error and scored empty answers (WER 100); the job script now sets a limit Whisper accepts.
- The venv recipe for newer Qwen models (docs/VENV.md) takes transformers 5.14.1 instead of 5.17.0. With 5.15 or newer, lmms-eval 0.7.4 gets no answer from Qwen2.5-Omni and scores empty ones. The packages the omni models and the audio groups need there are listed too.
- Schedule [Hugging Face model revisions](docs/RUNNING.md#model-revisions) with `--models` or a quoted model field in `--eval-csv-path`. `collect` keeps lm-eval scores for different checkpoints separate.
- lm-eval's code tasks (`mbpp`, `humaneval`) run: the job passes `--confirm_run_unsafe_code` and sets `HF_ALLOW_CODE_EVAL=1`.
- `xcsqa-eu` names `acc` as its primary metric. It still named `acc_norm`, which #142 stopped computing, so `collect` kept every metric for XCSQA.
- `collect` no longer reports lm-eval's `sample_len` document count as a metric for tasks outside the task groups or with `--fetch_all_metrics`.
- `--limit` now shortens evalchemy's benchmarks (`reasoning`: MATH500, GPQADiamond, AIME24, ...). They ignored it and ran in full; they now get `--debug`, which runs the first 2 questions (10 for LiveCodeBench) whatever the limit, and `schedule` warns about it (#154).
- lighteval no longer writes into checkpoint folders, so read-only checkpoints work. Its old cache folders, in the checkpoints and in `$HF_HOME/lighteval`, are not used any more and can be deleted.
- `compare` and the Markdown table of `collect` mark scores from quantized models, and `compare` also those from `--limit` runs.
- `collect --check` over several runs tells their settings apart: 4-bit or 8-bit, thinking, and sampling. A finished run without thinking used to hide a failed one with thinking. The command it prints for the missing jobs now has the settings.
- A score of NaN no longer counts as a result, and neither does the mean of a group with a NaN or missing part. `collect` leaves them out with a warning and `--check` lists the job as missing; before, NaN made the JSON file invalid.
- `collect --check` removes the list of missing jobs of an earlier check once nothing is missing.
- `collect` keeps benchmarks whose names start like MMLU's (`mmlu_prox_fr_math`, `mmlu_pro_law`) when a result file also has `mmlu`. In files of lm-eval 0.4.11 and older it lost every single task next to a group such as `mmlu`.
- `schedule` calls in the same second each get their own run folder. They shared one, and all but one of them were lost.
- A job whose `jobs.csv` is gone or cut short fails. It used to end as finished without having run anything.
- Quoted flags in a `--config` file (`dry_run: "false"`) mean what they say. Any text used to count as true.
- `--config` files can set `chat_template_args`, `gen_kwargs`, `nodelist` and `allow_missing_judge`. They were ignored with a warning.
- The lm-eval version check for `dclm-core-22` also covers `--task-groups all`, and tasks only this group has give a warning when scheduled with `--tasks` or a CSV.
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
