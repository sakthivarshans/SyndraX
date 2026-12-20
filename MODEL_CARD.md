# Model card (draft, no trained model yet)

**Status:** the pipeline is built and tested on CPU and a small GPU smoke run. **No pretrained model has been trained, evaluated or published.** The benchmark table below is empty on purpose.

## Intended use
Research and learning: a from-scratch small decoder-only language model. Not for production or for decisions about people.

## Architecture
Qwen3-style decoder: RMSNorm, RoPE, GQA, QK-norm, SwiGLU, tied embeddings, vocab 32,768, context 1024. Sizes 85M / 125M / 160M, selected by the planner.

## Data sources and licenses
See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). Pretrain: FineWeb-Edu (odc-by), DCLM-baseline (cc-by-4.0), CodeParrot-clean for Python (license to be confirmed from its card at run time). SFT: Hermes function-calling v1 (apache-2.0), Glaive function-calling v2 (apache-2.0), SmolTalk (see card). Nemotron-CC-HQ was unavailable; xLAM is gated and not used.

## Training compute
Not yet run. Planned: ~20 GPU-hours on 2× T4 across 2–3 Kaggle sessions, within a ~27 GPU-hour total budget.

## Benchmarks
Not yet run. Results will go here from `python -m slm.cli benchmark`, with GPT-2 small, Pythia-160M and SmolLM-135M evaluated under the same harness.

## Known weaknesses (expected)
- Small models have weak factual recall and weak reasoning.
- MMLU is expected to be near chance.
- Tool-calling is limited to the function-calling mix. Its JSON reliability is unmeasured.
- Only the SwiGLU variant can be exported to Hugging Face format.

## Limitations of this document
Nothing above is measured. Every number will come from a run of the commands in the README.
