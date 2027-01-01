# Evaluation results

## Collecting Results

After evaluations complete, collect results into a CSV.  `collect` **recursively** searches the given directory for every `jobs.csv` file and every `.json` result file, so you can point it at a top-level output folder that contains many sub-runs. Alongside the CSV/Markdown tables it writes `eval_results.json` — a versioned envelope that embeds the provenance (engine versions, model revisions, quantization, submitter) of the runs its rows came from, and gives each row its run, `--limit`, quantization and evaluation time; it is also the ingestion format for the ELLIOT evaluation dashboard. When the same result exists from a full evaluation and from a `--limit` test run, the full one is kept; limited and quantized rows are marked:

```
output/
├── hellaswag_mt1/
│   ├── jobs.csv
│   └── results/
├── hellaswag_mt2/
│   ├── jobs.csv
│   └── results/
└── global_mmlu1/
    ├── jobs.csv
    └── results/
```

```bash
# Basic collection — writes eval_results.csv, eval_results.json, eval_results.md
elliot-eval collect /path/to/eval-output-dir

# Check for missing evaluations and create a CSV for re-running them
elliot-eval collect /path/to/eval-output-dir --check --output-csv results.csv
```

Three output files are written next to your `--output-csv` path: the CSV (raw metric per row), a versioned JSON envelope, and a Markdown table with metrics normalized to a 0–100 scale.

Each row also records the sampling settings the engine used for that task (`generation`: temperature, top_p, maximum new tokens and so on). It is empty for tasks that don't generate text, such as multiple choice, and null when the engine recorded none. Rows also record the settings passed to the model's chat template (`chat_template_args`, for example `enable_thinking`) when the engine applied one. Runs of the same task with different settings are kept as separate rows: the Markdown table then gets a sampling settings column, and `elliot-eval compare` compares only rows whose settings match (a row without recorded settings matches any). `compare` marks scores from a quantized model or a `--limit` run.

All `jobs.csv` files found under `results_dir` are merged into one; if the same `(model_path, task_path, n_shot)` row appears in multiple files, one scheduled without `--limit` wins (it only counts as done once a full result exists), otherwise the later-sorted entry. Runs with different settings (`--load-in-4bit`/`--load-in-8bit`, `--chat-template-args`, `--gen-kwargs`, or `enable_thinking` in `LMMS_MODEL_ARGS`) are checked separately, so a finished run doesn't hide a failed one with other settings. The merged jobs list is then compared against all `.json` result files found recursively.

The `--check` flag outputs a `results_missing.csv` that can be used to re-schedule failed jobs:

```bash
elliot-eval schedule --eval-csv-path results_missing.csv
```

The CSV doesn't hold the settings of the run. `collect` prints the command with them; add your `--venv-path`. A score of NaN counts as missing too.

## Compare two runs

Collect each run separately before comparing it. Use different output filenames so both reports are available.

```bash
elliot-eval collect /path/to/first-run --output-csv first.csv
elliot-eval collect /path/to/second-run --output-csv second.csv
elliot-eval compare first.json second.json
```

## Publishing Results to the Dashboard

Ask the ELLIOT team for a personal upload token. If you already use
`OELLM_DASH_URL` and `~/.config/oellm/dash_token`, you can keep using them.
To save or replace the token on the login node, paste the whole block into
Bash. Wait for the `Dashboard token:` prompt before entering the token.
Input is hidden. Press Enter without a token to keep the current file.

```bash
(
  umask 077
  IFS= read -rs -p 'Dashboard token: ' token || exit 1
  printf '\n'
  [ -n "$token" ] || exit 0
  dir="$HOME/.config/elliot-eval"
  mkdir -p "$dir" && chmod 700 "$dir" || exit 1
  tmp=$(mktemp "$dir/dash_token.XXXXXX") || exit 1
  trap 'rm -f "$tmp"' EXIT
  printf '%s\n' "$token" > "$tmp" && mv -f "$tmp" "$dir/dash_token"
)
```

Set the server URL in the shell that uploads results. Use the same HTTPS
address and token for each upload to that dashboard.

```bash
export ELLIOT_DASH_URL=https://test.openml.org/elliot-dashboard
elliot-eval collect /path/to/run --push
```

Check the output for confirmation. If the upload fails, `collect` still saves
the reports locally. Retry with `elliot-eval push eval_results.json`. Uploading
the same file twice does not duplicate its rows.

Both commands support `ELLIOT_DASH_TOKEN_FILE` or `ELLIOT_DASH_TOKEN`.
For a different server, explicitly pair `elliot-eval push --server` with
`--token-file` for that server. Runs with `--limit` appear under Uploads and
do not count toward rankings.

<p align="center">
  <img src="images/dashboard-overview.png" alt="Dashboard models page: one score per model and modality, with the best in each column marked" width="100%">
</p>
<p align="center"><sub>Models page</sub></p>

<p align="center">
  <img src="images/dashboard-flow.svg" alt="How results reach the dashboard: evaluations run on offline compute nodes, the login node runs elliot-eval collect --push, and the results travel over HTTPS with a personal token to the dashboard, which checks and stores them" width="100%">
</p>
