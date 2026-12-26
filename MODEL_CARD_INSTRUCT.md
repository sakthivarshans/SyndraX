---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
base_model: sakthivarshans/SyndraX-125M
datasets:
- HuggingFaceTB/smol-smoltalk
tags:
- small-language-model
- from-scratch
- chat
---

# SyndraX-125M-Instruct

[SyndraX-125M](https://huggingface.co/sakthivarshans/SyndraX-125M), a 126M-parameter model trained
from scratch on 2.5B tokens, fine-tuned to answer a question briefly and then stop.

**Try it:** [SyndraX demo](https://huggingface.co/spaces/sakthivarshans/SyndraX-demo) runs an 8-bit
copy in your browser. **Code:** [github.com/sakthivarshans/SyndraX](https://github.com/sakthivarshans/SyndraX).

> **It is very small and often wrong.** Fine-tuning taught it the shape of an answer: direct,
> short, and ending on its own. It did not add knowledge. On 20 fixed test questions about 6
> answers were roughly right (judged by reading them). Do not rely on its facts or code.

## Use

The model was trained on exactly this prompt format; other formats work worse.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "sakthivarshans/SyndraX-125M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

question = "What is the capital of France?"
prompt = f"<|eos|><|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
out = model.generate(ids, max_new_tokens=224, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
# The capital of France is Paris.
```

Generation stops at `<|im_end|>` (id 3) or `<|eos|>` (id 1); both are set in
`generation_config.json`. Single-turn questions only: it was not trained on conversations.

## Fine-tuning

| | |
|---|---|
| Data | [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (Apache-2.0), first question and answer of each conversation |
| Sources kept | smol-magpie-ultra-short 55%, self-oss-instruct 20%, openhermes-50k 12%, smol-contraints 10% (the dataset's spelling), everyday-conversations 3% (rewrite, summarise and long-document sources dropped) |
| Examples | 40,000 (5.05M answer tokens); answers over 200 tokens dropped, not cut, so it learns to stop |
| Loss | on the answer and its closing `<|im_end|>` only |
| Schedule | 3 epochs, 681 steps of ~32k tokens, AdamW, peak LR 2e-4, warmup then cosine to 10% |
| Hardware | one Colab T4, fp16 mixed precision, 44.7 minutes |
| Kept checkpoint | step 450, the lowest held-out loss (1.352 on 500 smol-smoltalk test answers; 2.432 before fine-tuning) |

Reproduce: `python -m slm.cli chat-sft --epochs 3 --max-answer 200` (notebook `06_chat_sft_colab`).

## Measured behaviour

20 fixed questions (science, Python, general knowledge, small talk), greedy decoding,
repetition penalty 1.1, up to 200 new tokens. Answers are in `samples.json`.

| | Base model | This model | 8-bit browser copy |
|---|---|---|---|
| Answers that stop on their own | 0 / 20 | 19 / 20 | 20 / 20 |
| Median answer length (tokens) | 200 (hit the limit) | 153 | 146 |

Examples of right and wrong answers, from the 8-bit copy:

- *What is the capital of France?* → "The capital of France is Paris." (right)
- *Write a Python function that reverses a string.* → `return s[::-1]` (right), followed by a wrong explanation
- *How many days are in a leap year?* → "365" (wrong)
- *What is the boiling point of water in Celsius?* → "approximately 212.4 degrees Fahrenheit" (wrong)

## Benchmarks

![SyndraX Chat vs SyndraX vs GPT-2](benchmark_chat_vs_base_vs_gpt2.png)

Same 7 zero-shot tests as the base model, all three models in one run (lm-evaluation-harness,
full test sets, fp16 on a Colab T4). Average: **37.8** for this model, 38.7 for the base model,
38.2 for GPT-2. Chat fine-tuning cost about 1 point on average, most of it on LAMBADA
(predicting the last word of a story: 30.9 → 26.7), which makes sense for a model now trained to
answer questions rather than continue stories. It gained slightly on ARC (school science). These
tests score the model's choice between fixed options; they do not measure how well it answers
questions.

## Limitations

English only, 1024-token context, single turn. It states wrong facts confidently and writes code
that looks right but often is not. Not for any use where correctness matters.
