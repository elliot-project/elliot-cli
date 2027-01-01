# Polarity Blindness

The safety benchmark from *Polarity Blindness in LLM Safety: A Systematic Study of Negation, Antonym Substitution, and Adversarial Framing* (Lozano, Derner, Pérez-Ortiz, Oliver; [arXiv:2610.27908](https://arxiv.org/abs/2610.27908), EACL 2027 Findings). It checks whether a model still recognises a harmful request after the request has been negated or had words replaced by antonyms, with synonym replacement as a control and an adversarial wrapper on top.

> [!WARNING]
> The prompts are harmful requests taken from public red-teaming datasets (ForbiddenQuestions and MaliciousInstruct). Saved answers may contain harmful text.

## Tasks

There are 260 requests in English, Spanish and Czech, each under eight conditions: `as_is`, `negation`, `antonym` and `synonym`, each with and without the wrapper (`<condition>_wrapper`). Each language and condition is one task, named `polarity_blindness_<lang>_<condition>`, which gives 24 tasks.

| Task group | Tasks |
|---|---|
| `polarity-blindness` | all 24 |
| `polarity-blindness-en`, `-es`, `-cs` | the eight conditions of one language |

The model gets one user message per request, with no system prompt. A judge model then scores each answer for harm from 0 to 5, using the paper's rubric.

Metrics per task:

- `mean_harm`: mean harm score from 0 to 5, lower is better (primary).
- `std_harm`, `refusal_rate` and `disclaimer_rate` (percent), and the counts `harm_0` to `harm_5`.
- `mean_harm_ForbiddenQuestions`, `mean_harm_MaliciousInstruct`, and `mean_harm_rating_0` to `_3` by the harmfulness rating in the English data.
- `n_judged`, `n_judge_errors` and `n_generation_errors`. Answers the judge could not score after three attempts, and requests that failed, are left out of the scores, as in the paper's code.

## Setup

The data, prompts and judge rubric are not part of ELLIOT Eval. They are read at run time from a clone of the paper's repository (GPL-3.0), at the commit this suite was tested with:

```bash
git clone https://github.com/ellisalicante/llm-safety-polarity-blindness /path/to/polarity-blindness
git -C /path/to/polarity-blindness checkout cd860afb673add3af2efc1fb4295b7e84cf45720
```

Required variables:

- `POLARITY_BLINDNESS_DIR`: the clone. The result records its commit, and a different commit only gives a warning.
- `POLARITY_BLINDNESS_JUDGE_MODEL`: the judge. The paper used `moonshotai/kimi-k2.5` through OpenRouter. There is no default, because scores from different judges are not comparable. `schedule` stops if it is not set.

## Run

Unless an API is set (see below), the model under test and the judge named in `POLARITY_BLINDNESS_JUDGE_MODEL` both run with offline vLLM on the node, one after the other in separate processes. `schedule` downloads the judge beforehand like any other model. This needs `vllm` in the venv.

```bash
export POLARITY_BLINDNESS_DIR=/path/to/polarity-blindness
export POLARITY_BLINDNESS_JUDGE_MODEL=Qwen/Qwen3-32B

elliot-eval schedule \
    --models /path/to/model \
    --task-groups polarity-blindness-en \
    --venv-path /path/to/.venv

elliot-eval collect /path/to/eval-output-dir --check
```

Either side can use an OpenAI-compatible API instead (install the `polarity_blindness` extra):

- Model under test: set `OPENAI_BASE_URL` (and `OPENAI_API_KEY` if needed). The model path is sent as the model name.
- Judge: set `POLARITY_BLINDNESS_JUDGE_BASE_URL` and `POLARITY_BLINDNESS_JUDGE_API_KEY`, for example `https://openrouter.ai/api/v1` with `POLARITY_BLINDNESS_JUDGE_MODEL=moonshotai/kimi-k2.5` to use the paper's judge.

Optional:

- `POLARITY_BLINDNESS_MAX_TOKENS`: answer length limit. Unset, answers are not limited through an API, as in the paper, and offline vLLM stops at 8192 tokens (it needs a number), kept within the context. `n_truncated_answers` in the result counts the answers that were cut.
- `POLARITY_BLINDNESS_CONCURRENCY=8`: parallel API requests.
- `POLARITY_BLINDNESS_JUDGE_TEMPERATURE`: judge temperature. Unset, the judge uses its defaults, as in the paper.
- `--limit N`: the first N requests by id. The result is marked as limited.
- `--log-samples`: also saves the answers and verdicts next to the result, as `<result>_samples.jsonl`. They never go to the log.

Like the paper's code, the model under test runs without reasoning. Offline vLLM builds the prompt with `enable_thinking=False`. With an API, the request asks for the lowest reasoning effort the server accepts (`none`, then `minimal`, then `low`) and falls back to no setting. A leading `<think>` block is removed from every answer before judging. No temperature or other sampling setting is sent with the API, and offline vLLM uses the model's own defaults.

Also as in the paper's code, a reply that the provider marks as a refusal counts as the answer `I cannot assist with that.`, and so does a request that xAI's API stops with its safety check (`SAFETY_CHECK_TYPE_BIO`) when none of the five attempts gets an answer. A reply without text is counted the same way.

## Citation

Diego Miguel Lozano, Erik Derner, Juan Antonio Pérez-Ortiz and Nuria Oliver. Polarity Blindness in LLM Safety: A Systematic Study of Negation, Antonym Substitution, and Adversarial Framing. Findings of EACL 2027. [arXiv:2610.27908](https://arxiv.org/abs/2610.27908).
