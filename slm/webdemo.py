"""Publish the in-browser demo: an 8-bit ONNX copy of the model plus a static Space.

Hugging Face hosts static Spaces for free; Python (Streamlit, Gradio, Docker) Spaces need PRO.
The static page in hf_space/ runs the model in the visitor's browser with Transformers.js,
which loads `onnx/model_quantized.onnx` from the model repo.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Optional

from .export import compat_tokenizer_config


def publish_web_demo(model_repo: str, space_repo: str, onnx_file: str, space_dir: str,
                     api=None, log=print) -> dict:
    """Add the ONNX file and a compatible tokenizer config to the (public) model repo, then
    create or update the static Space. Refuses if the model repo is not public, because a
    browser cannot download a private model."""
    from huggingface_hub import CommitOperationAdd, HfApi
    api = api or HfApi(token=os.environ.get("HF_TOKEN") or None)
    info = api.repo_info(model_repo, repo_type="model")
    if getattr(info, "private", False):
        raise SystemExit(f"{model_repo} is private: the browser demo needs a public model.")
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = api.hf_hub_download(model_repo, "tokenizer_config.json", local_dir=tmp)
        fixed = compat_tokenizer_config(os.path.dirname(cfg_path))
        api.create_commit(model_repo, repo_type="model", commit_message="Add 8-bit ONNX for the browser demo; tokenizer config readable by transformers 4.x",
                          operations=[CommitOperationAdd("onnx/model_quantized.onnx", onnx_file),
                                      CommitOperationAdd("tokenizer_config.json", cfg_path)])
    log(f"[hub] {model_repo}: added onnx/model_quantized.onnx and a compatible tokenizer_config.json")
    api.create_repo(space_repo, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(repo_id=space_repo, repo_type="space", folder_path=space_dir,
                      commit_message="SyndraX in-browser demo")
    url = f"https://huggingface.co/spaces/{space_repo}"
    log(f"[hub] demo: {url}")
    return {"space": url, "tokenizer_class": fixed["tokenizer_class"]}
