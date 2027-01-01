# TimeSage-EV

TimeSage-EV measures how well an agent analyses public time series that are released period after period ([paper](https://arxiv.org/abs/2608.14270), [code](https://github.com/TimeSage-Series/TimeSage-EV), [data](https://huggingface.co/datasets/TimeSage-Series/TimeSage-EV)). The released tier, `easy`, has 20 scenarios from six domains, each with 24 consecutive periods.

This suite runs the benchmark's sequential protocol. For each scenario, the model drives the reference agent (a smolagents CodeAgent that writes Python to read the data) through all 24 periods in one episode. The agent keeps its memory from one period to the next, and before each new period it is told how its previous answer scored. Each period is scored on four axes from 0 to 100: keypoint accuracy, which is computed exactly, and keypoint coverage, report faithfulness and report quality, which a judge model scores. The suite does not copy the reference code: it runs the reference's own `evsandbox episode` command from a local clone, in the clone's own Python environment.

## Tasks and metrics

There is one task per scenario, `timesage_ev_<scenario>`, and the task group `timeseries-timesage-ev` holds all 20.

| Metric | Meaning |
|---|---|
| `mean_aggregate` (primary) | The mean over the scored periods of each period's aggregate, which is the mean of its four axes (0 to 100, higher is better). |
| `pass_rate` | The share of played periods whose aggregate reached the scenario's pass threshold (80 in every easy scenario). |
| `keypoint_accuracy`, `keypoint_coverage`, `report_faithfulness`, `report_quality` | The mean of each axis over the scored periods. |
| `n_periods`, `n_completed`, `n_ok`, `n_scored`, `pass_count` | Periods asked for, played, answered with status ok, scored, and passed. |

These are the numbers the reference writes to its `episode_scores.json`. A period the agent did not answer (a crash or a timeout) has no score and is left out of the means, as in the reference.

## Setup

1. Clone the reference repository at the commit this suite was tested with, and install its environment with [uv](https://docs.astral.sh/uv/):

   ```bash
   git clone https://github.com/TimeSage-Series/TimeSage-EV /path/to/TimeSage-EV
   git -C /path/to/TimeSage-EV checkout a960dfc7dbd2284d95e67f66cd52563caead004e
   cd /path/to/TimeSage-EV && uv sync
   ```

   The suite runs the reference with `/path/to/TimeSage-EV/.venv/bin/python`. Set `TIMESAGE_EV_PYTHON` to use another interpreter that has its packages.

2. To serve models on the node, install `vllm` in the ELLIOT Eval venv and run with `--venv-path`.

The scenario data does not go into the clone. `schedule` downloads it from Hugging Face (revision `7c5d00ffd6`) together with the models.

## Run

```bash
export TIMESAGE_EV_DIR=/path/to/TimeSage-EV
export TIMESAGE_EV_JUDGE_MODEL=Qwen/Qwen3-32B
export TIMESAGE_EV_ARGS="--config /path/to/judge.yaml"

elliot-eval schedule \
    --models /path/to/model \
    --task-groups timeseries-timesage-ev \
    --venv-path /path/to/.venv

elliot-eval collect /path/to/eval-output-dir --check
```

Unless an API is set (see below), the model under test is served with vLLM on the node for the length of the run, and so is the judge named in `TIMESAGE_EV_JUDGE_MODEL`. The model gets the first half of the node's GPUs and the judge the rest; on a node with one GPU they share it. `schedule` downloads the judge beforehand like any other model. When the judge is the model under test itself, as in the reference's configuration for open models, one server answers both.

`TIMESAGE_EV_JUDGE_MODEL` is required. There is no default, because scores from different judges are not comparable. The reference's own default judge is Anthropic's `claude-haiku-4-5-20251001`, with `claude-sonnet-4-6` for report quality.

`--limit N` plays the first N periods of each scenario. Such a result is marked as limited. An episode that stops early, after a crash or a timeout, is scored over the periods it played, as in the reference, and its result is marked as limited in the same way, so `collect --check` does not count it as a full run.

### Judge settings

`/path/to/judge.yaml` is a settings file in the reference's own format. For a judge that thinks before it answers, such as Qwen3-32B, it turns the thinking off:

```yaml
judge:
  extra_body:
    chat_template_kwargs: {enable_thinking: false}
```

The reference does the same for its own open-model judge (`experiments/deepseek_v41_flash.yaml`). A judge that thinks can spend its whole reply budget (2,048 tokens) on thinking and return no answer, and the reference then leaves the whole period unscored. `enable_thinking` is Qwen3's name for the switch; DeepSeek's, in the reference's file, is `thinking`, which Qwen3 ignores.

The reference's file still lets its judge think a little in one kind of call, the check of a single fact from the report (`by_kind`, `verify`, with `reasoning_effort: low` and 4,096 tokens), because such a check can mean recomputing a number such as a year-on-year change. Qwen3's template has only the on/off switch, so this file keeps thinking off there too. With thinking on, a single check cut off at the budget would leave the whole period unscored, and a period can have up to 10 such checks.

The settings that the suite passes itself, such as the judge's model and endpoint, take precedence over the file. Other settings of the reference can go in the same file, for example `isolation: bwrap`.

### Models behind an API

- Model under test: set `OPENAI_BASE_URL` (and `OPENAI_API_KEY` if needed) to an OpenAI-compatible endpoint, which receives the model path as the model name. `OPENAI_API_KEY` alone means OpenAI's own API.
- Judge: set `TIMESAGE_EV_JUDGE_BASE_URL` (and `TIMESAGE_EV_JUDGE_API_KEY` if needed). The reference sends one key to both endpoints, so the run stops if they need different keys.
- Judge from another provider: set `TIMESAGE_EV_JUDGE_BACKEND` to `anthropic`, `openrouter`, `claude_thinking` or `claude_cli`, with that provider's key (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`). The compute node then needs internet access. For the reference's default judge, use `TIMESAGE_EV_JUDGE_BACKEND=anthropic`, `TIMESAGE_EV_JUDGE_MODEL=claude-haiku-4-5-20251001` and `TIMESAGE_EV_ARGS="--judge-quality-model claude-sonnet-4-6"`.

### Settings

The episode runs with the reference's defaults: the `smolagents_agent` agent with temperature 0, up to 12 steps and 8,192 output tokens per call, 300 seconds per period, the `pass_through` prompt strategy, and score feedback between periods. Two settings are added:

- `memory_policy=hybrid`, as in the reference's own example of an episode run. The agent compacts its memory when it asks to, or when its input passes a token threshold.
- The threshold is half of what the model's context leaves after one reply, when the server reports the context length (vLLM does). For a context of 32,768 tokens it is 12,288. The agent's own default, 200,000 tokens, is more than the context of most open models.

In our 24-period test run (Qwen2.5-14B with a context of 32,768 tokens, the VIX scenario), the agent's prompt grew by 1,200 to 1,600 tokens per period. The agent compacted its memory after periods 7 and 16, and no prompt went above 13,200 tokens.

Optional variables:

- `TIMESAGE_EV_ARGS`: more flags for `evsandbox episode`, added last so they override the ones above. For example `--isolation bwrap` runs the agent under bubblewrap, which hides everything but its sandbox (the node must allow unprivileged user namespaces), and `--agent-arg memory_compact_token_threshold=20000` sets the threshold.
- `TIMESAGE_EV_VLLM_ARGS`, `TIMESAGE_EV_JUDGE_VLLM_ARGS`: more flags for the model's and the judge's vLLM server, for example `--max-model-len 32768` or `--reasoning-parser qwen3`.
- `TIMESAGE_EV_SERVER_TIMEOUT`: seconds to wait for a server to start (default 1800).
- `TIMESAGE_EV_PYTHON`: the interpreter that runs the reference.

The result records the reference commit, the dataset revision, the agent settings, the judge and the other episode settings.

## Outputs

The run's files are written to `timesage_ev/` next to the `results/` folder while the episode runs. They are deleted after a successful run and kept after a failed one. With `--log-samples` the suite also writes, next to the result, one record per period (`*_samples.jsonl`: the answer, the report and the scores) and an archive of everything the reference wrote, including the agent's step-by-step trace (`*_timesage_ev.tar.gz`).

## Notes

- An episode takes one model through 24 periods one after another. Allow enough `TIME_LIMIT` for that: up to 300 seconds per period for the agent, plus the judge's scoring.
- The agent's Python runs in smolagents' restricted interpreter, which blocks `open`, `os`, `subprocess` and network modules. Without `--isolation bwrap` the agent process itself is not confined.
- The reference repository and the dataset do not state a licence yet.
