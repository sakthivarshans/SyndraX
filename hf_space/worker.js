// Runs SyndraX off the main thread so the page stays responsive while it generates.
import { env, pipeline, TextStreamer } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "sakthivarshans/SyndraX-125M-Instruct";
// The exact format the chat fine-tune was trained on (slm/chat_sft.py, chat_prompt).
const chatPrompt = (q) => `<|eos|><|im_start|>user\n${q.trim()}<|im_end|>\n<|im_start|>assistant\n`;
const STOP_IDS = [3, 1]; // <|im_end|> ends the answer; <|eos|> ends a document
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
    await gen(chatPrompt(data.prompt), { ...data.options, eos_token_id: STOP_IDS, streamer });
    self.postMessage({ type: "done", seconds: (performance.now() - t0) / 1000 });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
  }
};
