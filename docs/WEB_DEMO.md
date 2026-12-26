# In-browser demo (free Hugging Face static Space)

Hugging Face hosts **static** Spaces for free. Python Spaces (Streamlit, Gradio, Docker) on the
free CPU tier need a PRO subscription (the Hub answers `402 Payment Required`). So the public demo
in [`hf_space/`](../hf_space) is a static page: it downloads an 8-bit ONNX copy of SyndraX once
(152 MB, then cached) and runs it in the visitor's browser with Transformers.js 4.3.2 (WebAssembly).

The Streamlit app in [`space/`](../space) is the same demo for running on your own machine or on
Streamlit Community Cloud.

## How the ONNX file was made (2026-12-26)

```bash
python -m venv venv && venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/pip install "optimum-onnx[onnxruntime]"          # optimum-onnx 0.1.0, onnxruntime 1.32, transformers 4.57.6
venv/Scripts/optimum-cli export onnx --model sakthivarshans/SyndraX-125M --task text-generation-with-past onnx_out
venv/Scripts/python -c "from onnxruntime.quantization import quantize_dynamic, QuantType; \
  quantize_dynamic('onnx_out/model.onnx', 'onnx_out/model_quantized.onnx', weight_type=QuantType.QInt8, \
  op_types_to_quantize=['MatMul', 'Gather'])"
python -m slm.cli publish-web --model-repo sakthivarshans/SyndraX-125M --space-repo sakthivarshans/SyndraX-demo \
  --onnx onnx_out/model_quantized.onnx --yes
```

## Measured

| Check | Result |
|---|---|
| ONNX (fp32) vs PyTorch, max logit difference | 7.4e-5 |
| File size | 605 MB fp32 -> **152 MB** 8-bit |
| Loss on 4 test passages (science, history, Python, story) | fp32 2.385 -> 8-bit 2.482 (perplexity x1.10) |
| Transformers.js in Node, 48 tokens, greedy | 1.0-1.2 s after a 3 s load |
| Page in headless Edge (WebAssembly), 96 tokens | 13.4 s for the first answer (includes loading), 9.5 s for the next |

Per-channel 8-bit quantization (onnxruntime 1.32) broke the model (loss ~10) and is not used.
Benchmarks in the model card are for the full-precision model, not this 8-bit copy.
