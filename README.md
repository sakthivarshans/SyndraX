# slm: a small decoder-only LM, from scratch, for Kaggle T4 x2

Status: **the pipeline is built and tested locally, but no model has been trained on Kaggle yet.** See [docs/DESIGN.md](docs/DESIGN.md) for what is verified and what is not.

## Run order on Kaggle

Create four Kaggle notebooks, one per file in `notebooks/`. Attach the secrets `HF_TOKEN` (fine-grained, with write access to your private repos) and `SLM_REPO_URL`.

| # | Notebook | Accelerator | What it does | Repeat? |
|---|---|---|---|---|
| 1 | `01_smoke_cpu` | None | Tiny end-to-end check, about 2 min | once |
| 2 | `02_prepare_data` | None | Streams the mix, trains the tokenizer, writes shards, pushes them to your private data repo | yes, until the token target is reached |
| 3 | `03_pretrain_gpu` | GPU T4 x2 | Trains the 125M model with both GPUs. Pulls the newest checkpoint from the Hub first, so it resumes. Stops at 11.25 h | yes, once per weekly quota window |
| 4 | `04_export_eval` | None | Exports the newest checkpoint to Hugging Face format and runs lm-eval | after training |

In notebooks 2–4, edit the `DATA_REPO` and `CKPT_REPO` lines in the second cell to your own Hugging Face username. The repos are created private on first use, and the code refuses to upload into a public repo.

## Local commands
```bash
pip install -e ".[dev]"
CUDA_VISIBLE_DEVICES="" pytest                       # CPU test suite (65 tests)
python -m slm.cli smoke --out runs/smoke             # end to end on a tiny config
```

## Commands
| Command | Status |
|---|---|
| `smoke` | works (tested on CPU and on an RTX 3050) |
| `prepare` | batched, prints progress, pushes shards to the Hub. Hub path tested with a fake API only |
| `train` | resumes from local or Hub checkpoints. Hub path tested with a fake API only |
| `plan` | works, but the GPU measurement has not been run |
| `export` | works, and can pull the checkpoint and tokenizer from the Hub |
| `benchmark` | wrapper around lm-eval, not run |
| `sft` | **not implemented** (exits with an error) |
| `publish` | private only, needs `--yes` |
