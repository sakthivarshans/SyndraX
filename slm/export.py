"""Export the trained weights to a Hugging Face `Qwen3ForCausalLM` folder.

Because slm/model.py mirrors Qwen3's parameter names, export is a state-dict
copy plus a config. We still verify the result (tests/test_hf_equivalence.py)
rather than trusting the naming.

Only the SwiGLU variant is exportable: Qwen3 has no ReLU^2 MLP. If an
ablation wins with relu2, you must train it with SwiGLU instead.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import torch

from .config import ModelConfig
from .model import SLM

CHAT_TEMPLATE = r"""{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages[0].role == 'system' %}{{- messages[0].content + '\n\n' }}{%- endif %}
{{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
{%- for tool in tools %}{{- '\n' }}{{- tool | tojson }}{%- endfor %}
{{- '\n</tools>\n\nFor each function call, return a JSON object with the function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n' }}
{%- elif messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == 'user' or (message.role == 'system' and not loop.first) %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' + (message.content or '') }}
{%- if message.tool_calls %}
{%- for tc in message.tool_calls %}
{{- '\n<tool_call>\n{"name": "' + tc.function.name + '", "arguments": ' + (tc.function.arguments | tojson if tc.function.arguments is not string else tc.function.arguments) + '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"""


def hf_config(cfg: ModelConfig, bos_id: int, eos_id: int):
    from transformers import Qwen3Config
    return Qwen3Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.n_embd,
        intermediate_size=cfg.d_ff,
        num_hidden_layers=cfg.n_layer,
        num_attention_heads=cfg.n_head,
        num_key_value_heads=cfg.n_kv_head,
        head_dim=cfg.head_dim,
        hidden_act="silu",
        max_position_embeddings=cfg.block_size,
        rms_norm_eps=cfg.rms_eps,
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
        attention_bias=False,
        attention_dropout=0.0,
        use_sliding_window=False,
        tie_word_embeddings=cfg.tie_embeddings,
        initializer_range=cfg.init_std,
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        use_cache=True,
    )


def build_hf_model(model: SLM, bos_id: int, eos_id: int):
    """Return a Qwen3ForCausalLM carrying the same weights as `model`."""
    if model.cfg.activation != "swiglu":
        raise ValueError("export supports only the SwiGLU variant (Qwen3 has no ReLU^2)")
    from transformers import Qwen3ForCausalLM
    hf = Qwen3ForCausalLM(hf_config(model.cfg, bos_id, eos_id))
    # HF nests the decoder under "model." and keeps lm_head at the top level.
    sd = {("lm_head.weight" if k == "lm_head.weight" else f"model.{k}"): v
          for k, v in model.state_dict().items()}
    # strict=False so we can inspect the lists ourselves; we raise on any
    # real mismatch below, so nothing is skipped silently.
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    # Tied weights may legitimately show up as missing for lm_head.
    missing = [k for k in missing if not (k == "lm_head.weight" and model.cfg.tie_embeddings)]
    if missing or unexpected:
        raise RuntimeError(f"weight mapping failed: missing={missing} unexpected={unexpected}")
    hf.eval()
    return hf


def compat_tokenizer_config(out_dir: str, max_len: int = 1024) -> dict:
    """Rewrite tokenizer_config.json so transformers 4.x, 5.x and Transformers.js all load it.

    transformers 5 writes `tokenizer_class: TokenizersBackend` and `extra_special_tokens` as a
    list, which 4.x cannot read. The fields below mean the same thing to every version.
    """
    path = os.path.join(out_dir, "tokenizer_config.json")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    extra = cfg.get("additional_special_tokens") or cfg.get("extra_special_tokens") or []
    if isinstance(extra, dict):
        extra = list(extra.values())
    fixed = {"tokenizer_class": "PreTrainedTokenizerFast",
             "bos_token": cfg.get("bos_token"), "eos_token": cfg.get("eos_token"),
             "pad_token": cfg.get("pad_token"), "additional_special_tokens": list(extra),
             "model_max_length": max_len, "clean_up_tokenization_spaces": False}
    if "chat_template" in cfg:
        fixed["chat_template"] = cfg["chat_template"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fixed, f, indent=2)
    return fixed


def export_folder(model: SLM, tokenizer_dir: str, out_dir: str,
                  bos_id: int, eos_id: int, eos_token: str = "<|im_end|>") -> str:
    """Write config.json, model.safetensors, tokenizer files, chat template and
    generation_config.json to out_dir. Returns out_dir."""
    from transformers import GenerationConfig, PreTrainedTokenizerFast

    os.makedirs(out_dir, exist_ok=True)
    hf = build_hf_model(model, bos_id, eos_id)
    hf.save_pretrained(out_dir, safe_serialization=True)

    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    tok.chat_template = CHAT_TEMPLATE
    tok.eos_token = eos_token  # generation stops at <|im_end|>, the turn end
    tok.bos_token = "<|bos|>"
    tok.pad_token = "<|eos|>"
    tok.save_pretrained(out_dir)
    compat_tokenizer_config(out_dir)

    gc = GenerationConfig(
        bos_token_id=bos_id,
        eos_token_id=[tok.convert_tokens_to_ids(eos_token), eos_id],
        pad_token_id=eos_id,
        do_sample=True, temperature=0.7, top_p=0.9,
    )
    gc.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "slm_export.json"), "w", encoding="utf-8") as f:
        json.dump({"model_config": model.cfg.to_dict()}, f, indent=2)
    return out_dir


def verify_export(out_dir: str, prompt: str = "The capital of France is",
                  max_new_tokens: int = 8) -> dict:
    """Reload with AutoModelForCausalLM and generate, as a user would."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out_dir)
    model = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.float32)
    model.eval()
    enc = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0], skip_special_tokens=True)
    return {"loaded": True, "generated": text, "n_params": sum(p.numel() for p in model.parameters())}
