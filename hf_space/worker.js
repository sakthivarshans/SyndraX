// Runs SyndraX off the main thread so the page stays responsive while it generates.
import { env, pipeline, TextStreamer } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "sakthivarshans/SyndraX-125M";
const DOC_START = "<|eos|>"; // training put <|eos|> between documents
let generator = null;

async function load(local) {
  if (generator) return generator;
  if (local) { env.allowLocalModels = true; env.allowRemoteModels = false; env.localModelPath = local; }
  generator = await pipeline("text-generation", MODEL, {
    dtype: "q8",
    device: "wasm",
    progress_callback: (p) => {
      if (p.status === "progress" && p.file.endsWith(".onnx")) {
        self.postMessage({ type: "progress", loaded: p.loaded, total: p.total });
      }
    },
  });
  return generator;
}

self.onmessage = async ({ data }) => {
  try {
    const gen = await load(data.local);
    if (data.type !== "generate") return;
    self.postMessage({ type: "ready" }); // every run, not only the first load
    const streamer = new TextStreamer(gen.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (text) => self.postMessage({ type: "token", text }),
    });
    const t0 = performance.now();
    await gen(DOC_START + data.prompt, { ...data.options, streamer });
    self.postMessage({ type: "done", seconds: (performance.now() - t0) / 1000 });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
  }
};
