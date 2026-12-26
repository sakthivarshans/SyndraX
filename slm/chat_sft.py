"""Chat fine-tune: teach the base model to answer a question briefly and then stop.

The base model only continues text. This trains it on single-turn question/answer
pairs from HuggingFaceTB/smol-smoltalk (Apache-2.0; built for ~135M models), in
the format

    <|eos|><|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>

Loss is on the answer and its closing <|im_end|> only, so the model learns both
what to say and when to stop. Rows whose answer is longer than `max_answer`
tokens are dropped, never truncated: a cut answer would teach it not to stop,
and the length of the kept answers is what keeps replies short.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

DOC_START = "<|eos|>"  # pretraining put <|eos|> between documents
USER, ASSISTANT, END = "<|im_start|>user\n", "<|im_start|>assistant\n", "<|im_end|>"

CHAT_DATASET = "HuggingFaceTB/smol-smoltalk"
# Kept: short Q&A and explanations, Python with examples, following constraints,
# small talk. Dropped: rewrite, summarise and long-document sources.
CHAT_SOURCES = {
    "smol-magpie-ultra-short": 0.55,
    "self-oss-instruct": 0.20,
    "openhermes-50k": 0.12,
    "smol-contraints": 0.10,
    "everyday-conversations": 0.03,
}


# Fixed questions for the before/after check (none are training rows by design).
EVAL_QUESTIONS = [
    "Explain async programming in Python with an example.",
    "What is the capital of France?",
    "What is photosynthesis?",
    "Write a Python function that reverses a string.",
    "What is the difference between a list and a tuple in Python?",
    "Why is the sky blue?",
    "Give me three tips to sleep better.",
    "What is machine learning?",
    "How do I read a file line by line in Python?",
    "What causes rain?",
    "Who wrote Romeo and Juliet?",
    "What is a prime number?",
    "Explain recursion in simple words.",
    "How many days are in a leap year?",
    "What does HTTP stand for?",
    "Write a SQL query that counts the rows in a table called users.",
    "What is the boiling point of water in Celsius?",
    "Summarize what a CPU does in one sentence.",
    "What is gravity?",
    "Hi! How are you?",
]


def sample_answers(model, tok, questions=EVAL_QUESTIONS, max_new_tokens: int = 200) -> dict:
    """Greedy answers to fixed questions, plus how many stopped by themselves."""
    rows = []
    for q in questions:
        a, stopped = generate_answer(model, tok, q, max_new_tokens)
        rows.append({"question": q, "answer": a, "stopped": stopped,
                     "tokens": len(tok.encode(a, add_special_tokens=False))})
    lens = sorted(r["tokens"] for r in rows)
    return {"stopped_share": sum(r["stopped"] for r in rows) / len(rows),
            "median_tokens": lens[len(lens) // 2], "answers": rows}


def chat_prompt(question: str) -> str:
    """The exact text the model sees before it answers (training and inference)."""
    return DOC_START + USER + question.strip() + END + "\n" + ASSISTANT


def first_turn(messages) -> Optional[Tuple[str, str]]:
    """(question, answer) from the first user/assistant exchange, ignoring system turns."""
    turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    if len(turns) < 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
        return None
    q, a = (turns[0].get("content") or "").strip(), (turns[1].get("content") or "").strip()
    if not q or not a or "<|" in q or "<|" in a:  # no literal special-token text
        return None
    return q, a


def encode_pair(tok, question: str, answer: str, max_question: int,
                max_answer: int) -> Optional[Tuple[List[int], List[int]]]:
    """(input_ids, labels) with labels -100 on the prompt, or None if too long."""
    p = tok.encode(chat_prompt(question), add_special_tokens=False)
    a = tok.encode(answer + END, add_special_tokens=False)
    if len(p) > max_question + 8 or len(a) > max_answer + 1:
        return None
    return p + a, [-100] * len(p) + a


def load_examples(tok, files: Sequence[str], n: int, max_question: int = 256,
                  max_answer: int = 320, sources: Dict[str, float] = CHAT_SOURCES,
                  seed: int = 0) -> List[Tuple[List[int], List[int]]]:
    """Up to `n` encoded examples, drawn from each source in proportion to its weight."""
    import pandas as pd

    df = pd.concat([pd.read_parquet(f) for f in files])
    rng = random.Random(seed)
    out: List[Tuple[List[int], List[int]]] = []
    for src, w in sources.items():
        rows = df[df.source == src].messages.tolist()
        rng.shuffle(rows)
        want, got = int(round(n * w)), 0
        for msgs in rows:
            if got >= want:
                break
            pair = first_turn(msgs)
            enc = encode_pair(tok, *pair, max_question, max_answer) if pair else None
            if enc:
                out.append(enc)
                got += 1
    rng.shuffle(out)
    return out


def dataset_files(split: str) -> List[str]:
    from huggingface_hub import snapshot_download

    root = snapshot_download(CHAT_DATASET, repo_type="dataset",
                             allow_patterns=[f"data/{split}-*.parquet"])
    return sorted(glob.glob(os.path.join(root, "data", f"{split}-*.parquet")))


def batches(examples, max_tokens: int, seed: int, shuffle: bool = True):
    """Length-bucketed micro-batches whose padded size stays under `max_tokens`."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    out, cur, longest = [], [], 0
    for i in order:
        L = len(examples[i][0])
        if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    if shuffle:
        random.Random(seed).shuffle(out)
    return out


def collate(examples, idx, pad_id: int):
    import torch

    L = max(len(examples[i][0]) for i in idx)
    ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        x, y = examples[i]
        ids[r, :len(x)] = torch.tensor(x)
        lab[r, :len(y)] = torch.tensor(y)
        att[r, :len(x)] = 1
    return ids, lab, att


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def evaluate(model, examples, max_tokens: int, pad_id: int, device) -> float:
    """Mean loss per answer token on `examples`."""
    import torch

    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for idx in batches(examples, max_tokens, 0, shuffle=False):
            ids, lab, att = (t.to(device) for t in collate(examples, idx, pad_id))
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=att).logits
            k = (lab[:, 1:] != -100).sum().item()
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                ignore_index=-100, reduction="sum")
            tot += loss.item()
            n += k
    model.train()
    return tot / max(1, n)


def stop_ids(tok) -> List[int]:
    """<|im_end|> ends a turn; <|eos|> ends a document. Either stops generation."""
    return [tok.convert_tokens_to_ids(END), tok.convert_tokens_to_ids(DOC_START)]


def generate_answer(model, tok, question: str, max_new_tokens: int = 200) -> Tuple[str, bool]:
    """Greedy answer and whether it ended with <|im_end|>."""
    import torch

    ids = tok(chat_prompt(question), return_tensors="pt", add_special_tokens=False).input_ids
    ids = ids.to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             repetition_penalty=1.1, eos_token_id=stop_ids(tok),
                             pad_token_id=stop_ids(tok)[1])
    new = out[0, ids.shape[1]:].tolist()
    stopped = bool(new) and new[-1] in stop_ids(tok)
    return tok.decode(new, skip_special_tokens=True).strip(), stopped


def save(model, tok, out_dir: str) -> None:
    """save_pretrained + tokenizer, with <|im_end|> as a stop token for generate()."""
    from .export import compat_tokenizer_config

    model.generation_config.eos_token_id = stop_ids(tok)
    model.generation_config.pad_token_id = stop_ids(tok)[1]
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    compat_tokenizer_config(out_dir)
    with open(os.path.join(out_dir, "chat_format.json"), "w") as f:
        json.dump({"prompt": chat_prompt("{question}"), "stop": [END, DOC_START]}, f, indent=1)


def train_chat(base: str, out_dir: str, n_train: int = 60000, n_val: int = 1000,
               epochs: int = 2, lr: float = 2e-4, micro_tokens: int = 4096,
               step_tokens: int = 32768, eval_every: int = 200, max_steps: Optional[int] = None,
               max_answer: int = 320, seed: int = 0, log=print) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(device)
    model.config.use_cache = False
    if device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 12 * 2**30:
        model.gradient_checkpointing_enable()  # small GPUs only: saves memory, costs ~30% speed
    pad = stop_ids(tok)[1]  # padding is masked out of attention and loss anyway

    train = load_examples(tok, dataset_files("train"), n_train, max_answer=max_answer, seed=seed)
    val = load_examples(tok, dataset_files("test"), n_val, max_answer=max_answer, seed=seed)
    sup = sum(sum(1 for y in lab if y != -100) for _, lab in train)
    log(f"[chat] train {len(train)} examples ({sup:,} answer tokens), val {len(val)}")

    plan = [b for e in range(epochs) for b in batches(train, micro_tokens, seed + e)]
    per_step, steps, acc = [], [], 0
    for b in plan:  # group micro-batches into optimizer steps of ~step_tokens
        per_step.append(b)
        acc += sum(len(train[i][0]) for i in b)
        if acc >= step_tokens:
            steps.append(per_step)
            per_step, acc = [], 0
    if per_step:
        steps.append(per_step)
    total = min(len(steps), max_steps or len(steps))
    warmup = max(1, total // 20)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0,
                            fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best = evaluate(model, val, micro_tokens, pad, device)
    log(f"[chat] step 0/{total} val_loss {best:.3f}")
    history = [{"step": 0, "val_loss": best}]
    t0 = time.time()
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, warmup, lr)
        micro = steps[step]
        n_sup = sum(sum(1 for y in train[i][1] if y != -100) for b in micro for i in b)
        run = 0.0
        for b in micro:
            ids, lab, att = (t.to(device) for t in collate(train, b, pad))
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=att).logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                ignore_index=-100, reduction="sum") / n_sup
            scaler.scale(loss).backward()
            run += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 20 == 0:
            el = time.time() - t0
            log(f"[chat] step {step + 1}/{total} loss {run:.3f} "
                f"{el / (step + 1):.2f}s/step eta {el / (step + 1) * (total - step - 1) / 60:.0f}m")
        if (step + 1) % eval_every == 0 or step + 1 == total:
            v = evaluate(model, val, micro_tokens, pad, device)
            history.append({"step": step + 1, "val_loss": v})
            log(f"[chat] step {step + 1} val_loss {v:.3f}{' (best, saved)' if v < best else ''}")
            if v < best:
                best = v
                save(model, tok, out_dir)
    if not os.path.exists(os.path.join(out_dir, "config.json")):
        save(model, tok, out_dir)
    result = {"base": base, "train_examples": len(train), "answer_tokens": sup, "steps": total,
              "best_val_loss": best, "history": history, "dataset": CHAT_DATASET,
              "sources": CHAT_SOURCES, "max_answer_tokens": max_answer,
              "minutes": (time.time() - t0) / 60}
    with open(os.path.join(out_dir, "chat_sft.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result
