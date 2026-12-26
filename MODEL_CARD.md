---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - from-scratch
  - small-language-model
  - qwen3
datasets:
  - HuggingFaceFW/fineweb-edu
  - mlfoundations/dclm-baseline-1.0
  - codeparrot/codeparrot-clean
  - manu/project_gutenberg
---

# SyndraX-125M

SyndraX is a 126M-parameter language model trained from scratch, on 2.49B tokens, on two
NVIDIA T4 GPUs. It is a **base model**: it continues the text you give it. It does not follow
instructions or chat, and it often states wrong facts.

**Try it:** [SyndraX demo Space](https://huggingface.co/spaces/sakthivarshans/SyndraX-demo) ·
**Code:** [github.com/sakthivarshans/SyndraX](https://github.com/sakthivarshans/SyndraX)

## Benchmarks

Zero-shot, full test sets, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness),
same settings for both models (float32, CPU, batch size 8).

![SyndraX vs GPT-2 benchmark table](benchmark_syndrax_vs_gpt2.png)

| Test | What it measures | SyndraX | GPT-2 (124M) |
|---|---|---|---|
| ARC-Easy (acc_norm) | school science | **42.5** | 39.5 |
| ARC-Challenge (acc_norm) | harder science | **24.6** | 22.7 |
| OpenBookQA (acc_norm) | science facts | **29.4** | 27.2 |
| Winogrande (acc) | who "it" refers to | **52.9** | 51.6 |
| HellaSwag (acc_norm) | sensible story ending | 30.1 | **31.1** |
| PIQA (acc_norm) | physical common sense | 61.0 | **62.5** |
| LAMBADA (acc) | last word of a story | 30.9 | **32.6** |
| LAMBADA perplexity (lower is better) | | 48.8 | **40.1** |
| **Average of the 7 accuracies** | | **38.8** | 38.2 |

Each score has a standard error of about 0.5 to 2 points (largest on OpenBookQA and Winogrande),
so most single-test differences are within noise. Overall the two models are about even:
SyndraX is ahead on science and knowledge questions, GPT-2 on everyday narrative text.

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("sakthivarshans/SyndraX-125M")
model = AutoModelForCausalLM.from_pretrained("sakthivarshans/SyndraX-125M")

# Training put <|eos|> between documents, so a prompt should start after one.
inputs = tok("<|eos|>Photosynthesis is the process by which plants", return_tensors="pt",
             add_special_tokens=False)
out = model.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=0.7, top_p=0.9,
                     repetition_penalty=1.15, pad_token_id=tok.pad_token_id)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Model

| | |
|---|---|
| Architecture | Qwen3-style decoder (`Qwen3ForCausalLM`): RMSNorm, RoPE, grouped-query attention (12 query / 4 KV heads), QK-norm, SwiGLU, tied embeddings |
| Size | 125,856,512 parameters; 16 layers, width 768, feed-forward 2048 |
| Vocabulary | 32,768 (byte-level BPE trained on the data mix) |
| Context | 1,024 tokens |

## Training

| | |
|---|---|
| Tokens | 2,490,368,000 (19,000 steps × 131,072 tokens) |
| Hardware | 2× NVIDIA T4 (Kaggle), fp16 mixed precision, PyTorch DDP |
| Optimizer | AdamW, peak LR 6e-4, weight decay 0.1, gradient clip 1.0 |
| Schedule | Warmup–stable–decay. Steps 0–6,000: warmup 500, decay over the last 12%. Steps 6,000–19,000: continued training with a new 500-step warmup, decay from step 17,572 |
| GPU time | about 40 hours of 2× T4 sessions, of which about 36 produced the final model (the rest was lost to crashes and a repeated session) |

Final validation loss (held-out text from each source): FineWeb-Edu 3.111, DCLM 3.294,
Project Gutenberg books 3.094, Python 1.705.

## Data

| Source | Share | License |
|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | ~45% | ODC-By |
| [DCLM-baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | ~35% | CC-BY-4.0 |
| [Project Gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) (English books) | ~17% | public domain |
| [CodeParrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (Python) | ~3% | per-file licenses of the source repositories |

Shares are of the 3B tokens prepared. The model read 2.49B tokens sampled at random from them.

**Decontamination.** The second 2B tokens were filtered: documents sharing any 13-word sequence
with the LAMBADA, HellaSwag, ARC or PIQA test items were dropped. The first 1B tokens were
**not** filtered, and test items shorter than 13 words cannot be matched this way, so some
overlap with the benchmarks cannot be ruled out.

## Limitations

- Small and undertrained by current standards: weak factual recall and weak reasoning.
- Not instruction-tuned. It continues text; it does not answer like an assistant.
- Trained mostly on English web and educational text and on old books; other languages and
  modern conversational text are weak.
- Not for production use or for decisions about people.
