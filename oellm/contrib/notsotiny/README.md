# NotSoTiny

Verilog module completion on real Tiny Tapeout projects, from our DAC 2026 paper
[*NotSoTiny: A Large, Living Benchmark for RTL Code Generation*](https://doi.org/10.1145/3770743.3804379).

## Tasks

| Task group | Dataset | Tasks |
|---|---|---|
| `notsotiny-26-07` | [HPAI-BSC/NotSoTiny-26-07-CVDP](https://huggingface.co/datasets/HPAI-BSC/NotSoTiny-26-07-CVDP) | 1,128 |
| `notsotiny-25-12` | [HPAI-BSC/NotSoTiny-25-12-CVDP](https://huggingface.co/datasets/HPAI-BSC/NotSoTiny-25-12-CVDP) | 1,114 |

Metrics (unbiased `pass@1` over `n=5` samples at `temperature=0.2`, `top_p=0.95`):

- `syntax_pass@1`: Icarus Verilog syntax check.
- `equiv_pass@1`: Yosys formal equivalence against the golden module (primary).

### Shuttles

Values for `NOTSOTINY_SHUTTLES`.

**NotSoTiny-26-07**

| Shuttle | Tasks | Launched |
|---|---|---|
| `ttsky25b` | 140 | 2025-09-18 |
| `ttgf0p2` | 46 | 2025-11-06 |
| `ttihp26a` | 191 | 2025-11-25 |
| `ttsky26a` | 233 | 2026-02-27 |
| `ttihp0p4` | 12 | 2026-03-27 |
| `ttgf26a` | 84 | 2026-04-17 |
| `ttsky26b` | 328 | 2026-04-25 |
| `ttgf0p3` | 3 | 2026-06-01 |
| `ttgf26b` | 91 | 2026-06-05 |

**NotSoTiny-25-12**

| Shuttle | Tasks | Launched |
|---|---|---|
| `tt06` | 108 | 2024-01-30 |
| `tt07` | 177 | 2024-04-22 |
| `tt08` | 196 | 2024-06-10 |
| `tt09` | 250 | 2024-09-07 |
| `tt10_ihp_02` | 30 | 2025-03-12 |
| `tt10_ihp_25a` | 184 | 2025-03-12 |
| `ttsky25a` | 169 | 2025-06-27 |

## Run

> [!IMPORTANT]
> Supports both offline vLLM inference (`vllm.LLM`, default) and OpenAI-compatible API inference, where you can serve a model externally (e.g. `vllm serve` or a hosted API) and have `elliot-cli` query it via `OPENAI_BASE_URL` / `OPENAI_API_KEY`.

Requires `vllm` in the eval venv (for offline inference):

```bash
singularity pull ./eval.sif docker://ggcr0/turtle-eval:2.3.4

export NOTSOTINY_EVAL_SIF=./eval.sif              # image with iverilog + yosys
export NOTSOTINY_SHUTTLES=ttsky26a                # only these shuttles, comma-separated (unset: all)

oellm-eval schedule \
    --models /path/to/model \
    --task-groups notsotiny-26-07 \
    --venv-path /path/to/.venv

oellm-eval collect /path/to/eval-output-dir
```

<details>
<summary><b>Online inference (OpenAI-compatible API / multi-node setups)</b></summary>

Serve the model externally (e.g. `vllm serve` on a multi-node setup or a hosted API) and set `OPENAI_BASE_URL` / `OPENAI_API_KEY`:

```bash
uv pip install '.[notsotiny]'
singularity pull ./eval.sif docker://ggcr0/turtle-eval:2.3.4

vllm serve Qwen/Qwen3.8-27B \
  --tensor-parallel-size 1 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --language-model-only

export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=DUMMY                       # vLLM accepts any key; a hosted API needs a real one
export NOTSOTINY_EVAL_SIF=./eval.sif              # image with iverilog + yosys
export NOTSOTINY_SHUTTLES=ttsky26a                # only these shuttles, comma-separated (unset: all)

oellm-eval schedule \
    --models Qwen/Qwen3.8-27B \
    --task-groups notsotiny-26-07 \
    --venv-path /path/to/.venv

oellm-eval collect /path/to/eval-output-dir
```

</details>

Optional:

- `NOTSOTINY_CONCURRENCY=32`: parallel requests (OpenAI endpoint mode).
- `NOTSOTINY_N_SAMPLES=5`, `NOTSOTINY_TEMPERATURE=0.2`, `NOTSOTINY_TOP_P=0.95`: sampling overrides.
- `NOTSOTINY_GENERATIONS_DIR`: where answers are stored
  (default `$EVAL_OUTPUT_DIR/notsotiny`).
- `--limit N`: first N problems.

## Output

Scores go to the usual elliot-cli results (`oellm-eval collect`). Model answers
are saved as they arrive to
`$NOTSOTINY_GENERATIONS_DIR/<dataset>/<model>/<shuttle>/generations.jsonl`, so
re-running the same command resumes where it stopped.

## Citation

```bibtex
@inproceedings{10.1145/3770743.3804379,
    author = {Ghorab, Razine Moundir and Parisi, Emanuele and Gutierrez, Cristian. and Alberti-Binimelis, Miquel and Moreto, Miquel and Garcia-Gasulla, Dario and Kestor, Gokcen},
    title = {NotSoTiny: A Large, Living Benchmark for RTL Code Generation},
    year = {2026},
    isbn = {9798400722547},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    url = {https://doi.org/10.1145/3770743.3804379},
    doi = {10.1145/3770743.3804379},
    booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference},
    articleno = {176},
    numpages = {7},
    location = {Long Beach, CA, USA},
    series = {DAC '26}
}
```

## Contact

cristian.gutierrez@bsc.es

