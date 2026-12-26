# SyndraX: a small language model trained from scratch

SyndraX-125M is a 126M-parameter decoder-only language model, trained from scratch on 2.49B tokens
with two free Kaggle T4 GPUs. On seven standard zero-shot benchmarks it scores about the same as
GPT-2 (124M): 38.8 vs 38.2 on average, ahead on science and knowledge questions, behind on
everyday narrative text.

![SyndraX vs GPT-2 benchmark table](docs/benchmark_syndrax_vs_gpt2.png)

- **Try it:** [SyndraX demo on Hugging Face Spaces](https://huggingface.co/spaces/sakthivarshans/SyndraX-demo)
- **Model:** [sakthivarshans/SyndraX-125M](https://huggingface.co/sakthivarshans/SyndraX-125M), with the full [model card](MODEL_CARD.md)
- **Chat model:** [sakthivarshans/SyndraX-125M-Instruct](https://huggingface.co/sakthivarshans/SyndraX-125M-Instruct), fine-tuned to answer a question briefly and stop ([card](MODEL_CARD_INSTRUCT.md))
- **How it was built:** [docs/DESIGN.md](docs/DESIGN.md) and [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("sakthivarshans/SyndraX-125M")
model = AutoModelForCausalLM.from_pretrained("sakthivarshans/SyndraX-125M")
inputs = tok("<|eos|>The water cycle begins when", return_tensors="pt", add_special_tokens=False)
out = model.generate(**inputs, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.9,
                     repetition_penalty=1.15, pad_token_id=tok.pad_token_id)
print(tok.decode(out[0], skip_special_tokens=True))
```

The base model continues text. The chat model answers single questions and stops on its own
(19 of 20 test answers), but both are small and often state wrong facts.

## Demos
- **In the browser (Hugging Face Space, free):** [`hf_space/`](hf_space) runs an 8-bit copy of the chat model on the
  visitor's device with Transformers.js. How it was built and measured: [docs/WEB_DEMO.md](docs/WEB_DEMO.md).
- **Streamlit (your machine, or Streamlit Community Cloud):**
  ```bash
  pip install -r space/requirements.txt
  streamlit run space/app.py      # SYNDRAX_MODEL=<folder or Hub id> to use another copy
  ```

## Run order on Kaggle

Create four Kaggle notebooks, one per file in `notebooks/`. Attach the secrets `HF_TOKEN` (fine-grained, with write access to your private repos) and `SLM_REPO_URL`.

| # | Notebook | Accelerator | What it does | Repeat? |
|---|---|---|---|---|
| 1 | `01_smoke_cpu` | None | Tiny end-to-end check, about 2 min | once |
| 2 | `02_prepare_data` | None | Streams the mix, trains the tokenizer, writes shards, pushes them to your private data repo | yes, until the token target is reached |
| 3 | `03_pretrain_gpu` | GPU T4 x2 | Trains the 125M model with both GPUs. Pulls the newest checkpoint from the Hub first, so it resumes. Stops at the time budget | yes, once per weekly quota window |
| 4 | `04_export_eval` | None | Exports the newest checkpoint to Hugging Face format and runs lm-eval against GPT-2 | after training |
| 5 | `05_publish` | None | Uploads the model and the demo Space to your Hugging Face account, both **private** | once |
| 6 | `06_chat_sft_colab` | Colab T4 | Chat fine-tune: teaches SyndraX to answer a question briefly and stop, uploaded **private** | once |

In notebooks 2–4, edit the `DATA_REPO` and `CKPT_REPO` lines in the second cell to your own Hugging Face username. The repos are created private on first use, and the code refuses to upload into a public repo.

## Local commands
```bash
pip install -e ".[dev]"
CUDA_VISIBLE_DEVICES="" pytest                       # CPU test suite (87 tests)
python -m slm.cli smoke --out runs/smoke             # end to end on a tiny config
```

## Commands
| Command | Status |
|---|---|
| `smoke` | works (tested on CPU and on an RTX 3050) |
| `prepare` | batched, prints progress, pushes shards to the Hub; `--mix phase2 --decontaminate` adds books and filters benchmark overlap |
| `train` | resumes from local or Hub checkpoints; `--schedule-start` continues a finished run |
| `plan` | works, but the GPU measurement has not been run |
| `export` | works, and can pull the checkpoint and tokenizer from the Hub |
| `benchmark` | runs lm-eval on the export and GPT-2 and prints a comparison table (run on Kaggle CPU) |
| `sft` | **not implemented** (exits with an error) |
| `publish` | private only, needs `--yes`; `--repo-type space` for a Docker Space (needs HF PRO) |
| `publish-web` | adds the 8-bit ONNX to the public model and publishes the free in-browser Space |
