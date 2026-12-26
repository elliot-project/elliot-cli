# Moving from oellm-eval to ELLIOT Eval

ELLIOT Eval used to be called oellm-eval, and its repository elliot-cli. The old names still
work and tell you what to use instead. They will be removed in a later release.

Scores, task groups, the columns of `jobs.csv`, `--config` files and the format of the
results are the same as before.

| | Before | Now |
|---|---|---|
| Command | `oellm-eval` | `elliot-eval` |
| Python package | `oellm` | `elliot_eval` |
| Name for `uv` and `pip` | `oellm-eval` | `elliot-eval` |
| Repository | `elliot-project/elliot-cli` | `elliot-project/elliot-eval` |
| Output folder of `--local` runs | `./oellm-output` | `./elliot-output` |
| Name of the SLURM jobs | `oellm-eval` | `elliot-eval` |
| Dashboard address | `OELLM_DASH_URL` | `ELLIOT_DASH_URL` |
| Dashboard token | `OELLM_DASH_TOKEN` | `ELLIOT_DASH_TOKEN` |
| File with the dashboard token | `OELLM_DASH_TOKEN_FILE` | `ELLIOT_DASH_TOKEN_FILE` |
| Its default place | `~/.config/oellm/dash_token` | `~/.config/elliot-eval/dash_token` |
| Name recorded as the submitter | `OELLM_SUBMITTED_BY` | `ELLIOT_SUBMITTED_BY` |
| Quantization, read by contrib plugins | `OELLM_QUANTIZATION` | `ELLIOT_QUANTIZATION` |

If both the old and the new variable are set, the new one counts.

## Updating an installation

Let queued jobs finish first. Their scripts point to files in the old package folder, which is
gone after the update. For jobs that didn't make it, run `elliot-eval collect <dir> --check`
and schedule the missing ones again.

### Installed with `uv tool`

`uv tool upgrade oellm-eval` stops with an error about the name. Remove the old tool and
install the new one:

```bash
uv tool uninstall oellm-eval
```

```bash
uv tool install -p 3.12 git+https://github.com/elliot-project/elliot-eval.git
```

### Installed in a venv

Remove the old package before you install the new one, with the extras you need:

```bash
uv pip uninstall --python /path/to/.venv/bin/python oellm-eval
```

```bash
uv pip install --python /path/to/.venv/bin/python -e '.[text,image,audio]'
```

In the other order the new package loses its `oellm-eval` command and the `oellm` import. If
that happened, install it again with `--reinstall-package elliot-eval`.

An editable installation (`-e`) keeps working after a `git pull`, but gets the `elliot-eval`
command only with the two steps above. A venv for `--venv-path` that still has the old package
can be used as it is.

### The git remote

GitHub forwards the old address, so existing clones and links keep working. To change it:

```bash
git remote set-url origin https://github.com/elliot-project/elliot-eval.git
```

## Plugins and branches

Code that imports `oellm` gets the modules of `elliot_eval` and a `DeprecationWarning`, so
plugins written for the old name run without changes.

After you merge `main` into a branch from before the rename, git has moved your changes to
existing files into `elliot_eval/`. New files stay in the old folder, without a conflict. A
plugin is still found there, with a warning. Move it, and change its imports:

```bash
git mv oellm/contrib/my_suite elliot_eval/contrib/my_suite
```

For merges from the OpenEuroLLM repository, use `git merge -X find-renames=25%`. Without it
git reports `main.py`, `utils.py` and `template.sbatch` as deleted.

## Names that stay

- The task groups `oellm-multilingual` and `multilingual-oellm-eu`.
- The field `oellm_version` in `provenance.json` and in the collected results. The dashboard
  reads it.
- Shared folders and accounts on the clusters, and the container images in
  [`openeurollm/evaluation_singularity_images`](https://huggingface.co/datasets/openeurollm/evaluation_singularity_images).
