# NotSoTiny

Verilog module completion on real Tiny Tapeout projects, from our DAC 2026 paper
[*NotSoTiny: A Large, Living Benchmark for RTL Code Generation*](https://doi.org/10.1145/3770743.3804379).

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

## Tasks

| Task group | Dataset |
|---|---|
| `notsotiny-25-12` | [HPAI-BSC/NotSoTiny-25-12-CVDP](https://huggingface.co/datasets/HPAI-BSC/NotSoTiny-25-12-CVDP) |
| `notsotiny-26-07` | [HPAI-BSC/NotSoTiny-26-07-CVDP](https://huggingface.co/datasets/HPAI-BSC/NotSoTiny-26-07-CVDP) |
| `notsotiny` | both |

Metrics: `syntax_pass@1` (Icarus Verilog) and `equiv_pass@1` (Yosys formal
equivalence, primary), overall and per shuttle (e.g. `equiv_pass@1_tt07`).

## Run

> [!IMPORTANT]
> Inference goes through an OpenAI-compatible endpoint: a vLLM server (started
> by you, e.g. `vllm serve`) or a hosted API. `--models` must be the name the
> endpoint serves.

```bash
uv pip install 'oellm-eval[notsotiny] @ git+https://github.com/elliot-project/elliot-cli.git'

git lfs install
git clone https://huggingface.co/datasets/HPAI-BSC/NotSoTiny-25-12-CVDP data/NotSoTiny-25-12-CVDP

export OPENAI_BASE_URL=http://localhost:8000/v1   # OPENAI_API_KEY too, for a hosted API
export NOTSOTINY_DATA_DIR=$PWD/data
export NOTSOTINY_EVAL_SIF=/path/to/eval.sif       # image with iverilog + yosys

oellm-eval schedule --models <served-model-name> --task-groups notsotiny-25-12 --venv-path $VIRTUAL_ENV
```

Optional:

- `NOTSOTINY_SHUTTLES=tt07,tt08`: only these shuttles (default: all).
- `NOTSOTINY_CONCURRENCY=32`: parallel requests.
- `NOTSOTINY_GENERATIONS_DIR`: where answers are stored
  (default `$EVAL_OUTPUT_DIR/notsotiny`).
- `--limit N`: first N problems.

## Output

Answers are saved as they arrive in
`<generations dir>/<dataset>/<model>/<shuttle>/generations.jsonl`.
A relaunch only generates the missing ones, then scores everything. Scores go
to the usual elliot-cli result file (read with `oellm-eval collect`).

## Contact

cristian.gutierrez@bsc.es
