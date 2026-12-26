"""SyndraX demo: a small base language model that continues the text you give it.

Runs on a free Hugging Face Space (CPU). The model id comes from SYNDRAX_MODEL; a
private model also needs an HF_TOKEN secret in the Space settings.
"""
import os
import threading

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("SYNDRAX_MODEL", "sakthivarshans/SyndraX-125M")
DOC_START = "<|eos|>"   # training put <|eos|> between documents, so a prompt starts after one

EXAMPLES = {
    "Science": "Photosynthesis is the process by which plants",
    "History": "The Industrial Revolution began in Britain because",
    "Story": "The old lighthouse keeper looked out at the storm and",
    "Python": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
}


@st.cache_resource(show_spinner="Loading SyndraX (first start takes a minute)...")
def load(model_id: str):
    token = os.environ.get("HF_TOKEN") or None
    tok = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(model_id, token=token, dtype=torch.float32)
    model.eval()
    return tok, model


def generate(tok, model, prompt: str, max_new_tokens: int, temperature: float,
             top_p: float, repetition_penalty: float):
    """Yield the continuation piece by piece as it is generated."""
    enc = tok(DOC_START + prompt, return_tensors="pt", add_special_tokens=False)
    ctx = model.config.max_position_embeddings          # stay inside the context window
    max_new_tokens = min(max_new_tokens, ctx // 2)
    room = ctx - max_new_tokens
    if enc["input_ids"].shape[1] > room:
        enc = {k: v[:, -room:] for k, v in enc.items()}
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**enc, streamer=streamer, max_new_tokens=max_new_tokens,
                  do_sample=temperature > 0, temperature=max(temperature, 1e-3), top_p=top_p,
                  repetition_penalty=repetition_penalty, pad_token_id=tok.pad_token_id)
    thread = threading.Thread(target=lambda: model.generate(**kwargs), daemon=True)
    thread.start()
    yield from streamer
    thread.join()


st.set_page_config(page_title="SyndraX", page_icon="S", layout="centered")
st.title("SyndraX")
st.caption("A 126M-parameter language model trained from scratch on 2.5B tokens. "
           "It continues the text you write. It is not a chatbot and can state wrong facts.")

if "prompt" not in st.session_state:
    st.session_state.prompt = EXAMPLES["Science"]
cols = st.columns(len(EXAMPLES))
for col, (name, text) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state.prompt = text

prompt = st.text_area("Start of the text", key="prompt", height=140)
with st.expander("Settings"):
    max_new = st.slider("Length (new tokens)", 16, 256, 96, step=16)
    temperature = st.slider("Temperature (0 = always the most likely word)", 0.0, 1.5, 0.7, step=0.1)
    top_p = st.slider("Top-p", 0.5, 1.0, 0.9, step=0.05)
    rep = st.slider("Repetition penalty", 1.0, 1.5, 1.15, step=0.05)

if st.button("Continue the text", type="primary", disabled=not prompt.strip()):
    tok, model = load(MODEL_ID)
    st.markdown("**SyndraX:**")
    with st.container(border=True):
        st.write(prompt)
        st.write_stream(generate(tok, model, prompt, max_new, temperature, top_p, rep))

with st.expander("How good is it?"):
    st.markdown(
        "Zero-shot, full test sets, same settings for both models (lm-evaluation-harness):\n\n"
        "| Test | SyndraX | GPT-2 (124M) |\n|---|---|---|\n"
        "| ARC-Easy | **42.5** | 39.5 |\n| ARC-Challenge | **24.6** | 22.7 |\n"
        "| OpenBookQA | **29.4** | 27.2 |\n| Winogrande | **52.9** | 51.6 |\n"
        "| HellaSwag | 30.1 | **31.1** |\n| PIQA | 61.0 | **62.5** |\n"
        "| LAMBADA | 30.9 | **32.6** |\n| **Average** | **38.8** | 38.2 |\n\n"
        f"Model: [{MODEL_ID}](https://huggingface.co/{MODEL_ID})")
