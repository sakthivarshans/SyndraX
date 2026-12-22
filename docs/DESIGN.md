# Design notes

## Model (`slm/model.py`)
Qwen3-style: pre-RMSNorm, RoPE (rotate-half), GQA, QK-norm in fp32, SwiGLU or ReLU², no biases, tied embeddings.
Parameter names mirror `Qwen3ForCausalLM` with a `model.` prefix added at export. Verified by `tests/test_hf_equivalence.py` (fp32, max abs logit diff < 1e-3). ReLU² cannot export (Qwen3 has no such MLP).

## Sizes (`slm/config.py`)
85m / 125m / 160m presets, closed-form parameter count checked against the instantiated model.

## Training (`slm/train.py`, `slm/optim.py`)
- fp16 autocast + GradScaler on CUDA; fp32 on CPU; no bf16 anywhere.
- Batches are a pure function of `(seed, global_index)`, so resume needs no loader state.
- Checkpoints hold model, optimizer, scaler, step, data offset, tokens, RNG, loss EMA. Keep last 2.
- Non-finite gradients skip the step. Loss > 3× EMA rolls back to a snapshot in host RAM (never on the GPU, where it cost ~1 GiB and caused an out-of-memory crash) and advances the data offset.
- WSD schedule. Decay starts at `(1 - decay_frac) * total_steps`; `total_steps` must be set at the start of a run because the decay point is computed from it.
- Muon: Newton-Schulz in fp32, applied only to 2-D block matrices. Embeddings and norms use AdamW.

## Known gaps (not implemented or not verified)
- **Hub storage for data and checkpoints**: implemented in `slm/hub.py`, `prepare` and `train`. Tested only with a fake API. Not run against the real Hub.
- **SFT training loop**: not implemented. `slm sft` exits with an error. Data converters, loss masking and metrics are implemented and tested.
- **Muon vs AdamW A/B and LR sweep**: not run. The optimizer is tested for shape and step behaviour only.
- **torch.compile fallback**: code path exists but is untested on this machine.
- **Crash restart**: `torchrun --max-restarts=3` is tested with two CPU processes (`tests/test_ddp.py`: crash, restart, resume, weights identical to a clean run). It has not been exercised on 2x T4.
- **Benchmarks**: `slm benchmark` wraps lm-evaluation-harness. Not run.
- **13-gram decontamination**: applied to phase-2 data only (`--decontaminate`). The first 1B tokens were not filtered.
- **Tokenizer sample documents**: tokenizer training consumes documents from the same streams, so those documents are not in the shards.
- **Resume during `prepare`**: restarts from the last closed shard. A straddling document can be duplicated.
- **Throughput**: nothing has been measured on a T4. The token budget for 125M at 20 tokens/param (about 2.5B tokens) probably exceeds the Kaggle weekly quota. The planner has to pick a size and budget once it is measured on GPU.
- **Gradio demo, GGUF speed tests**: not written.

## Hardware caveat
The only GPU available during development was an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB (sm_86). Any throughput from it is not a T4 number. The T4 (sm_75) has no bf16 and this code never requests it, but no T4 run has been done.

## Decisions for "beat GPT-2 (124M)"
- **Keep the 125M size.** Compute-optimal size for ~2.2e18 FLOPs (2.9B tokens x 126M x 6) is about 20 tokens per
  parameter, i.e. ~135M. A larger model would be undertrained in the same GPU hours.
- **Keep the 32,768 vocabulary.** A new tokenizer makes every trained weight and every shard unusable, so the run
  restarts from zero and loses the 786M tokens already trained (~9.5 GPU hours). A 50k vocabulary would also add
  ~13.6M embedding parameters and a slower output layer, for a modest reduction in tokens per word.
- **Continue from step 6000** with a new warmup (`--schedule-start 6000`) to 21000 steps (~2.75B tokens total).
- **More, unseen data (phase 2)**: 2B tokens; books added for LAMBADA, where the first run was weakest.
