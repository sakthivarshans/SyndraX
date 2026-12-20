"""Decision-agent SFT: given a request and tool schemas, emit one structured decision.

A decision is exactly one of:
  * a tool call:      <tool_call>{"name": ..., "arguments": {...}}</tool_call>
  * a direct answer:  plain text
  * a clarifying question (plain text that ends in "?")

Data: ~70% function-calling (Hermes, Glaive v2) and ~30% SmolTalk for general
ability. Loss is masked to assistant tokens only: prompt and tool-schema tokens
get label -100. Metrics are computed on a held-out split.
"""
from __future__ import annotations

import json
import random
import re
from typing import Dict, Iterable, List, Optional, Tuple

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

# Where each dataset's license is recorded (also written to MODEL_CARD.md by `export`).
SFT_SOURCES = [
    {"name": "hermes-function-calling-v1", "hf_id": "NousResearch/hermes-function-calling-v1",
     "data_files": "func-calling-singleturn.json", "license": "apache-2.0",
     "kind": "hermes", "weight": 0.40},
    {"name": "glaive-function-calling-v2", "hf_id": "glaiveai/glaive-function-calling-v2",
     "data_files": None, "license": "apache-2.0", "kind": "glaive", "weight": 0.30},
    {"name": "smoltalk", "hf_id": "HuggingFaceTB/smoltalk", "config": "all",
     "data_files": None, "license": "see dataset card", "kind": "smoltalk", "weight": 0.30},
    # Salesforce/xlam-function-calling-60k is GATED (auto-approval): it needs an
    # HF token and an accepted licence. Not used unless the user supplies access.
]


# --------------------------------------------------------------------------- #
# Converters -> {"tools": [schema...], "messages": [{role, content, tool_calls?}]}
# --------------------------------------------------------------------------- #
def _tools_list(raw) -> list:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    return raw or []


def convert_hermes(row: dict) -> Optional[dict]:
    tools = _tools_list(row.get("tools"))
    msgs = []
    for turn in row.get("conversations", []):
        role = {"system": "system", "human": "user", "gpt": "assistant"}.get(turn["from"])
        if role is None:
            continue
        if role == "system":
            continue  # tool schemas are rendered by the chat template instead
        msgs.append({"role": role, "content": turn["value"]})
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return {"tools": tools, "messages": msgs}


_GLAIVE_SPLIT = re.compile(r"\n?(USER|ASSISTANT|FUNCTION RESPONSE):\s*")


def convert_glaive(row: dict) -> Optional[dict]:
    tools = _tools_list("[" + _extract_json_objects(row.get("system", "")) + "]")
    chat = row.get("chat", "")
    parts = _GLAIVE_SPLIT.split(chat)
    msgs: List[dict] = []
    i = 1
    while i + 1 < len(parts):
        tag, body = parts[i], parts[i + 1].strip()
        if tag == "USER":
            msgs.append({"role": "user", "content": body})
        elif tag == "ASSISTANT":
            body = body.replace("<|endoftext|>", "").strip()
            m = re.search(r"<functioncall>\s*(\{.*\})", body, re.S)
            if m:
                body = "<tool_call>\n" + m.group(1).strip() + "\n</tool_call>"
            msgs.append({"role": "assistant", "content": body})
        elif tag == "FUNCTION RESPONSE":
            msgs.append({"role": "tool", "content": body})
        i += 2
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return {"tools": tools, "messages": msgs}


def _extract_json_objects(text: str) -> str:
    """Pull the top-level {...} objects out of a system prompt, joined by commas."""
    objs, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                objs.append(text[start:i + 1])
    return ",".join(objs)


def convert_smoltalk(row: dict) -> Optional[dict]:
    msgs = [{"role": m["role"], "content": m["content"]} for m in row.get("messages", [])
            if m.get("role") in ("user", "assistant", "system") and m.get("content")]
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return {"tools": [], "messages": msgs}


CONVERTERS = {"hermes": convert_hermes, "glaive": convert_glaive, "smoltalk": convert_smoltalk}


# --------------------------------------------------------------------------- #
# Rendering with loss masks
# --------------------------------------------------------------------------- #
def render_pieces(tok, example: dict) -> List[Tuple[str, bool]]:
    """Split the first assistant turn into (text, trainable) pieces.

    Everything before the assistant content (system prompt, tool schemas, user
    turns) is prompt and untrained. The assistant content and its <|im_end|>
    footer are trained, so the model learns when to stop. Later turns are
    dropped: one example trains on one decision.
    """
    msgs = example["messages"]
    k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    tools = example["tools"] or None
    prefix = tok.apply_chat_template(msgs[:k], tools=tools, tokenize=False,
                                     add_generation_prompt=True)
    full = tok.apply_chat_template(msgs[:k + 1], tools=tools, tokenize=False,
                                   add_generation_prompt=False)
    if not full.startswith(prefix):
        raise ValueError("chat template is not prefix-stable; cannot mask cleanly")
    return [(prefix, False), (full[len(prefix):], True)]


def encode_example(tok, example: dict, max_len: int) -> Tuple[List[int], List[int]]:
    """Return (input_ids, labels) with labels = -100 outside assistant spans."""
    ids: List[int] = []
    labels: List[int] = []
    for text, trainable in render_pieces(tok, example):
        piece_ids = tok.encode(text)
        ids += piece_ids
        labels += piece_ids if trainable else [-100] * len(piece_ids)
    ids, labels = ids[:max_len], labels[:max_len]
    return ids, labels


# --------------------------------------------------------------------------- #
# Parsing a model output and scoring it
# --------------------------------------------------------------------------- #
def parse_decision(text: str) -> dict:
    """Classify the model output and extract the tool call if there is one."""
    m = TOOL_CALL_RE.search(text)
    if m:
        raw = m.group(1)
        try:
            obj = json.loads(raw)
            return {"type": "tool_call", "valid_json": isinstance(obj, dict)
                    and isinstance(obj.get("name"), str),
                    "name": obj.get("name") if isinstance(obj, dict) else None,
                    "arguments": obj.get("arguments") if isinstance(obj, dict) else None}
        except json.JSONDecodeError:
            return {"type": "tool_call", "valid_json": False, "name": None, "arguments": None}
    t = text.strip()
    if t.endswith("?"):
        return {"type": "clarify", "valid_json": True, "name": None, "arguments": None}
    return {"type": "answer", "valid_json": True, "name": None, "arguments": None}


def _args_dict(args) -> dict:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return {}
    return args if isinstance(args, dict) else {}


def arg_f1(pred: dict, gold: dict) -> float:
    """Micro F1 over (key, value) pairs; values compared as canonical JSON."""
    p = {(k, json.dumps(v, sort_keys=True)) for k, v in pred.items()}
    g = {(k, json.dumps(v, sort_keys=True)) for k, v in gold.items()}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def score(pred_texts: Iterable[str], gold_texts: Iterable[str]) -> Dict[str, float]:
    """Decision-agent metrics over paired (prediction, gold) outputs.

    json_validity:       share of predicted tool calls whose JSON parses and has a name
    tool_name_accuracy:  among gold tool-call examples, share predicted with the same name
    arg_f1:              mean micro-F1 over (key, value) pairs of the arguments
    """
    n = 0
    pred_calls = pred_calls_ok = 0
    gold_calls = name_ok = 0
    f1s: List[float] = []
    for p_txt, g_txt in zip(pred_texts, gold_texts):
        n += 1
        p = parse_decision(p_txt)
        g = parse_decision(g_txt)
        if p["type"] == "tool_call":
            pred_calls += 1
            pred_calls_ok += int(p["valid_json"])
        if g["type"] == "tool_call":
            gold_calls += 1
            if p["type"] == "tool_call" and p["name"] == g["name"]:
                name_ok += 1
            f1s.append(arg_f1(_args_dict(p["arguments"]), _args_dict(g["arguments"]))
                       if p["type"] == "tool_call" else 0.0)
    return {
        "n": n,
        "json_validity": pred_calls_ok / pred_calls if pred_calls else float("nan"),
        "tool_name_accuracy": name_ok / gold_calls if gold_calls else float("nan"),
        "arg_f1": sum(f1s) / len(f1s) if f1s else float("nan"),
        "gold_tool_calls": gold_calls,
        "predicted_tool_calls": pred_calls,
    }


def split_train_test(examples: List[dict], test_frac: float = 0.05, seed: int = 0):
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    cut = max(1, int(len(idx) * test_frac))
    test = [examples[i] for i in idx[:cut]]
    train = [examples[i] for i in idx[cut:]]
    return train, test
