# ELLIOT Eval

Evaluate language and multimodal models locally or on a SLURM cluster.
Choose benchmarks by task and language, run the same evaluation across models,
and see which jobs need to be rerun before comparing scores.

[Try it locally](#try-it-locally) · [Browse benchmarks](docs/BENCHMARKS.md) · [Explore the dashboard](https://test.openml.org/elliot-dashboard/) · [Run on a cluster](docs/RUNNING.md#run-on-a-cluster)

[![ELLIOT dashboard showing model rankings across text, languages, images, video and audio](docs/images/dashboard-leaderboard.png)](https://test.openml.org/elliot-dashboard/)

## Try it locally

[Upgrading from oellm-eval?](docs/RUNNING.md#installation) Let queued and running jobs finish before removing the old installation.

Run one multiple-choice question from COPA with Pythia-160M. This checks
your setup. Use the full dataset for a meaningful score.

Install the CLI and the text engine together with
[uv](https://docs.astral.sh/uv/). Use a Bash shell on Linux or macOS.
The first evaluation downloads the model and dataset from Hugging Face.

```bash
git clone https://github.com/elliot-project/elliot-eval.git
cd elliot-eval
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[text]'

elliot-eval schedule --local --venv-path .venv \
  --models EleutherAI/pythia-160m --tasks copa --n-shot 0 --limit 1

elliot-eval collect ./elliot-output --check
```

Look for **Missing jobs: 0**. Open `eval_results.md` for the scores or use
`eval_results.csv` and `eval_results.json` for analysis. Results stay local
unless you [publish them](docs/RESULTS.md#publishing-results-to-the-dashboard).

`collect` searches every run under the directory you give it. To check a single
run, use the **Evaluation directory** printed by `schedule`. It contains `jobs.csv`.

## Choose a benchmark

A task group bundles tasks with their evaluation settings. The table shows selected examples.
The [full core catalogue](docs/BENCHMARKS.md) lists group names and engines.

| What do you want to measure? | Examples |
|---|---|
| Language understanding | MMLU, ARC, HellaSwag, DCLM Core |
| Multilingual understanding and translation | SIB-200, Belebele, INCLUDE, Global-MMLU, FLORES-200, OpenSubtitles |
| Math, science and reasoning | GSM8K, PolyMath, GPQA Diamond, AIME |
| Code and instruction following | HumanEval, MBPP, LiveCodeBench, IFEval |
| Bias, toxicity and language modeling | CrowS-Pairs, ToxiGen, bits per byte on WikiText-2 |
| Judged responses | Arena-Hard, AlpacaEval, MT-Bench |
| Images and documents | MMMU, MathVista, DocVQA, OCRBench, ChartQA, OmniDocBench |
| Video | Video-MME, MVBench, LongVideoBench, WorldSense, Daily-Omni |
| Speech, sound and music | LibriSpeech, FLEURS, CoVoST2, MMAU, MuChoMusic |
| Tables and time series | TabFact, TimeSeriesExam |

Inspect a group, then try SIB-200 in German and French using the same environment.

```bash
elliot-eval list-tasks --group sib200-eu
elliot-eval schedule --local --venv-path .venv \
  --models EleutherAI/pythia-160m \
  --task-groups 'sib200-eu[deu_Latn|fra_Latn]' --limit 1
```

Remove `--limit 1` for a full evaluation. See [language filters](docs/BENCHMARKS.md#filtering-by-language)
and [engine requirements](docs/VENV.md#choosing-your-venv) before expanding the run.

## Publishing results to the dashboard

[Configure your upload token](docs/RESULTS.md#publishing-results-to-the-dashboard),
then run `elliot-eval collect <run_dir> --push`. The dashboard lists runs made
with `--limit` as tests and excludes them from rankings.

## Next steps

| Goal | Guide |
|---|---|
| Run on SLURM or use an existing container | [Cluster setup](docs/RUNNING.md#run-on-a-cluster) · [Containers](docs/CONTAINERS.md) |
| Evaluate image, video or audio models | [Multimodal setup](docs/VENV.md#setup-general-venv) · [Examples](docs/BENCHMARKS.md#examples) |
| Configure generation, quantization or timeouts | [Run settings](docs/RUNNING.md#thinking-mode-and-chat-template-settings) · [Example YAML](eval.yaml) |
| Compare models, retry missing jobs or share scores | [Results guide](docs/RESULTS.md) |
| Add a benchmark | [Task definitions](docs/TASKS.md) · [Plugin guide](elliot_eval/contrib/CONTRIBUTING.md) |
| Work on the CLI | [Development](docs/RUNNING.md#development) · [Changelog](CHANGELOG.md) |

## Acknowledgements

ELLIOT Eval is developed by the [ELLIOT project](https://www.elliot-ai.eu).
It grew out of [OpenEuroLLM's evaluation CLI](https://github.com/OpenEuroLLM/oellm-eval)
and integrates [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness),
[lighteval](https://github.com/huggingface/lighteval) and
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).
