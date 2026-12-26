"""Command line: `python -m slm.cli <command>`.

Commands
  smoke            tokenizer -> prepare -> train -> checkpoint -> resume -> eval -> export -> generate
  plan             measure the three candidate sizes and print the plan (before any training)
  prepare          stream the pretraining mix (CPU) and write shards + manifest
  train            resumable pretraining; auto-resumes from the newest checkpoint
  sft              decision-agent fine-tune on the function-calling mix
  chat-sft         chat fine-tune: answer a question briefly, then stop (smol-smoltalk)
  export           write a Hugging Face folder and verify it loads and generates
  benchmark        lm-evaluation-harness on an exported folder (+ baselines) and report
  publish          push the export to a PRIVATE Hub repo (never public without your approval)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

from .config import ModelConfig, PRESETS, TrainConfig, count_params


def _json(obj) -> str:
    return json.dumps(obj, indent=2, default=str)


# --------------------------------------------------------------------------- #
def cmd_smoke(args) -> int:
    """End-to-end check on a tiny config. Offline-safe: uses HF if reachable, else
    real local text (the stdlib). Prints a JSON report of every stage."""
    import numpy as np
    import torch
    from . import data as D
    from . import prepare as P
    from . import tokenizer as T
    from .export import export_folder, verify_export
    from .train import Trainer

    root = args.out
    os.makedirs(root, exist_ok=True)
    report = {"stages": {}}
    mcfg = PRESETS["tiny"]
    tcfg = TrainConfig(seq_len=mcfg.block_size, micro_batch=4, grad_accum=1,
                       peak_lr=3e-3, warmup_steps=5, total_steps=30, eval_every=10,
                       eval_batches=2, ckpt_every_min=1e9, out_dir=os.path.join(root, "run"))
    data_dir, tok_dir = os.path.join(root, "data"), os.path.join(root, "tokenizer")

    t0 = time.time()
    sources = _smoke_sources(args.local_text)
    report["sources"] = [{"name": s.name, "from": s.chosen["hf_id"]} for s in sources]
    # Tokenizer: vocab is capped to the tiny model's size.
    if not os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        T.train_bpe(_corpus_iter(sources), tok_dir, vocab_size=mcfg.vocab_size)
    report["stages"]["tokenizer"] = {"dir": tok_dir, "seconds": round(time.time() - t0, 2)}

    t0 = time.time()
    for s in sources:
        s.tokens = 0
    prep = P.prepare(data_dir, sources, tok_dir, train_tokens=args.train_tokens,
                     val_tokens_per_source=args.val_tokens, shard_tokens=args.shard_tokens)
    n_ok = D.validate_manifest(data_dir)
    report["stages"]["prepare"] = {**prep, "shards_verified": n_ok,
                                   "seconds": round(time.time() - t0, 2)}

    train_store = D.TokenStore(D.shards_for(data_dir, "train"))
    val_stores = {os.path.basename(p)[4:-4]: D.TokenStore([p]) for p in D.shards_for(data_dir, "val")}
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("SLM_FORCE_CPU") != "1" else "cpu")

    # Train 20 steps, stop (simulated session end), then resume to 30.
    t0 = time.time()
    tr = Trainer(mcfg, tcfg, tcfg.out_dir, device=device)
    tr.build()
    first = tr.run(train_store, val_stores, max_steps=20, log_every=5)
    report["stages"]["train_first_session"] = {"step": first["step"], "val": first["val"],
                                               "checkpoint": os.path.basename(first["checkpoint"])}
    tr2 = Trainer(mcfg, tcfg, tcfg.out_dir, device=device)
    tr2.build()
    resumed = tr2.resume_if_any()
    final = tr2.run(train_store, val_stores, max_steps=30, log_every=5)
    report["stages"]["train_resume"] = {"resumed": resumed, "step": final["step"],
                                        "val": final["val"], "skipped_steps": final["skipped_steps"],
                                        "seconds": round(time.time() - t0, 2)}
    if not resumed or final["step"] != 30:
        raise SystemExit("smoke: resume did not continue from the checkpoint")

    # Export and verify with AutoModelForCausalLM.
    tok_bos = T.load(tok_dir).convert_tokens_to_ids("<|bos|>")
    tok_eos = T.load(tok_dir).convert_tokens_to_ids("<|eos|>")
    t0 = time.time()
    export_dir = os.path.join(root, "export")
    export_folder(tr2.raw, tok_dir, export_dir, bos_id=tok_bos, eos_id=tok_eos)
    gen = verify_export(export_dir, prompt="def add(a, b):", max_new_tokens=8)
    report["stages"]["export"] = {"dir": export_dir, "loaded": gen["loaded"],
                                  "generated_text": gen["generated"][:120],
                                  "seconds": round(time.time() - t0, 2)}
    report["ok"] = True
    print(_json(report))
    with open(os.path.join(root, "smoke_report.json"), "w", encoding="utf-8") as f:
        f.write(_json(report))
    return 0


def _smoke_sources(local_text: str):
    """HF fineweb-edu sample if reachable, else real local text. Never synthetic."""
    from . import prepare as P
    if os.environ.get("SLM_OFFLINE") == "1":
        return [P._local_source(local_text)]
    try:
        src = P.resolve_sources(P.PRETRAIN_SOURCES[:1])[0]
        if src.chosen is not None:
            return [src]
    except Exception as e:  # offline
        print(f"[smoke] HF unavailable ({str(e)[:100]}); using local text", file=sys.stderr)
    return [P._local_source(local_text)]


def _corpus_iter(sources):
    for s in sources:
        for _ in range(200):
            yield next(s._iter)


# --------------------------------------------------------------------------- #
def cmd_plan(args) -> int:
    from .planner import choose_plan, format_table, run_measurements
    names = args.models or ["85m", "125m", "160m"]
    cands = run_measurements(names, seconds=args.seconds, micro_batch=args.micro_batch,
                             seq_len=args.seq_len, gpus=args.gpus)
    print(format_table(cands, args.gpu_hours))
    plan = choose_plan(cands, gpu_hours=args.gpu_hours, model_override=args.model,
                       tokens_override=args.tokens)
    print("\nPLAN:", _json(asdict(plan)))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(_json({"candidates": [asdict(c) for c in cands], "plan": asdict(plan)}))
    return 0


def cmd_prepare(args) -> int:
    from . import prepare as P
    sources = P.resolve_sources(P.MIXES[args.mix])
    print(_json({"sources": [{"name": s.name, "weight": round(s.weight, 3),
                              "hf_id": s.chosen["hf_id"]} for s in sources]}))
    out = P.prepare(args.data_dir, sources, args.tokenizer, train_tokens=args.train_tokens,
                    val_tokens_per_source=args.val_tokens, shard_tokens=args.shard_tokens,
                    tokenizer_chars=args.tokenizer_chars, hub_repo=args.hub_repo,
                    batch_docs=args.batch_docs, decontaminate=args.decontaminate)
    print(_json(out))
    return 0


def cmd_train(args) -> int:
    # Must be set before CUDA is initialised: lets the allocator reuse fragmented memory.
    if sys.platform.startswith("linux"):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Upload/download bars bury step lines and tracebacks in Kaggle logs.
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    from .train import train_entry
    mcfg = PRESETS[args.model] if args.model in PRESETS else ModelConfig()
    tcfg = TrainConfig(seq_len=mcfg.block_size, micro_batch=args.micro_batch,
                       grad_accum=args.grad_accum, total_steps=args.total_steps,
                       schedule_start=args.schedule_start,
                       optimizer=args.optimizer, out_dir=args.out, data_dir=args.data_dir)
    if args.smoke:
        raise SystemExit("use `python -m slm.cli smoke` for the smoke run")
    res = train_entry(mcfg, tcfg, args.data_dir, args.data_dir,
                      time_budget_hours=args.time_budget_hours, max_steps=args.max_steps,
                      data_repo=args.data_repo, ckpt_repo=args.ckpt_repo)
    if int(os.environ.get("RANK", "0")) == 0:
        print(_json(res))
    return 0


def cmd_export(args) -> int:
    import torch
    from . import hub
    from . import tokenizer as T
    from .export import export_folder, verify_export
    from .model import SLM
    if args.data_repo and not os.path.exists(os.path.join(args.tokenizer, "tokenizer.json")):
        hub.download_patterns(args.data_repo, hub.DATA_REPO_TYPE, os.path.dirname(args.tokenizer),
                              ["tokenizer/*"])
    if args.ckpt_repo:
        # The Hub pull needs a checkpoint directory; it is used only if that dir has no checkpoint yet.
        ckpt_dir = args.checkpoint
        have_local = os.path.isdir(ckpt_dir) and any(
            f.startswith("ckpt_") and f.endswith(".pt") for f in os.listdir(ckpt_dir))
        if not have_local:
            latest = hub.latest_checkpoint_on_hub(args.ckpt_repo)
            if latest is None:
                raise SystemExit(f"no checkpoint on the Hub repo {args.ckpt_repo}")
            os.makedirs(ckpt_dir, exist_ok=True)
            hub.download_file(args.ckpt_repo, hub.CKPT_REPO_TYPE, latest, os.path.join(ckpt_dir, "_hub"))
            os.replace(os.path.join(ckpt_dir, "_hub", latest), os.path.join(ckpt_dir, os.path.basename(latest)))
    path = args.checkpoint
    if os.path.isdir(path):  # newest ckpt_*.pt in the directory
        import glob
        files = sorted(glob.glob(os.path.join(path, "ckpt_*.pt")))
        if not files:
            raise SystemExit(f"no checkpoints in {path}")
        path = files[-1]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ck["mcfg"])
    model = SLM(mcfg)
    model.load_state_dict(ck["model"])
    tok = T.load(args.tokenizer)
    out = export_folder(model, args.tokenizer, args.out,
                        bos_id=tok.convert_tokens_to_ids("<|bos|>"),
                        eos_id=tok.convert_tokens_to_ids("<|eos|>"))
    print(_json(verify_export(out)))
    return 0


def cmd_sft(args) -> int:
    # NOT IMPLEMENTED YET: the SFT data converters, loss masking and metrics exist
    # (slm/sft.py, tests/test_sft.py), but the GPU training loop does not.
    print("sft training loop is not implemented yet; only data/masking/metrics are tested.",
          file=sys.stderr)
    return 1


def cmd_chat_sft(args) -> int:
    """Fine-tune the published base model to answer questions; optionally push it PRIVATELY."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .chat_sft import sample_answers, train_chat

    os.makedirs(args.out, exist_ok=True)
    r = train_chat(args.base, args.out, n_train=args.examples, n_val=args.val_examples,
                   epochs=args.epochs, lr=args.lr, micro_tokens=args.micro_tokens,
                   step_tokens=args.step_tokens, eval_every=args.eval_every,
                   max_steps=args.max_steps, max_answer=args.max_answer)
    print(_json({k: v for k, v in r.items() if k != "history"}))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    samples = {}
    for name, path in (("base", args.base), ("chat", args.out)):
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(dev).eval()
        samples[name] = sample_answers(m, AutoTokenizer.from_pretrained(path))
        print(f"[chat] {name}: stopped {samples[name]['stopped_share']:.0%}, "
              f"median {samples[name]['median_tokens']} tokens")
        del m
    with open(os.path.join(args.out, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=1, ensure_ascii=False)
    for row in samples["chat"]["answers"][:5]:
        print(f"\nQ: {row['question']}\nA: {row['answer']}")
    if args.push_repo:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(args.push_repo, private=True, exist_ok=True)
        if not api.repo_info(args.push_repo).private:
            raise SystemExit(f"{args.push_repo} is PUBLIC; refusing to upload.")
        api.upload_folder(repo_id=args.push_repo, folder_path=args.out)
        print(f"uploaded to PRIVATE model repo {args.push_repo}")
    return 0


def cmd_benchmark(args) -> int:
    import shutil
    import subprocess
    if shutil.which("lm_eval") is None:
        print("lm-evaluation-harness is not installed. Install with: pip install 'slm[eval]'")
        return 2
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = "float16" if device.startswith("cuda") else "float32"   # fp16 is slow/unsupported on CPU
    rows = {}
    for name in [args.model_dir] + args.baselines:
        out = os.path.join(args.out, name.replace("/", "__").replace(os.sep, "__"))
        cmd = ["lm_eval", "--model", "hf", "--model_args", f"pretrained={name},dtype={dtype}",
               "--tasks", args.tasks, "--device", device, "--batch_size", str(args.batch_size),
               "--output_path", out]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=True)
        rows[name] = lm_eval_scores(out)
    print(compare_table(rows, ours=args.model_dir))
    if args.limit:
        print(f"\nNOTE: --limit {args.limit}: a sample of each test, not the full benchmark.")
    return 0


# Main metric per task: length-normalised accuracy where lm-eval reports it.
_MAIN_METRIC = {"hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm",
                "piqa": "acc_norm", "openbookqa": "acc_norm", "winogrande": "acc",
                "lambada_openai": "acc"}


def lm_eval_scores(out_dir: str) -> dict:
    """{task: {metric: value}} from the newest lm-eval results file under out_dir."""
    import glob
    files = sorted(glob.glob(os.path.join(out_dir, "**", "results_*.json"), recursive=True),
                   key=os.path.getmtime)
    if not files:
        raise SystemExit(f"no lm-eval results under {out_dir}")
    with open(files[-1], encoding="utf-8") as f:
        res = json.load(f)["results"]
    out = {}
    for task, m in res.items():
        # "acc,none" -> "acc"; "acc_stderr,none" -> "acc_stderr"
        out[task] = {k.split(",")[0]: v for k, v in m.items() if isinstance(v, (int, float))}
    return out


def compare_table(rows: dict, ours: str) -> str:
    """Markdown table: one row per task, one column per model, our margin last."""
    names = list(rows)
    tasks = sorted({t for r in rows.values() for t in r})
    head = "| task (metric) | " + " | ".join(names) + " | ours - best other |"
    lines = [head, "|" + "---|" * (len(names) + 2)]
    for t in tasks:
        metric = _MAIN_METRIC.get(t, "acc")
        vals = {n: rows[n].get(t, {}).get(metric) for n in names}
        cells = [f"{100 * v:.1f}" if v is not None else "-" for v in vals.values()]
        others = [v for n, v in vals.items() if n != ours and v is not None]
        margin = (f"{100 * (vals[ours] - max(others)):+.1f}"
                  if vals.get(ours) is not None and others else "-")
        lines.append(f"| {t} ({metric}) | " + " | ".join(cells) + f" | {margin} |")
    if any("lambada_openai" in r for r in rows.values()):
        ppl = [f"{rows[n].get('lambada_openai', {}).get('perplexity', float('nan')):.1f}" for n in names]
        lines.append("| lambada_openai (perplexity, lower is better) | " + " | ".join(ppl) + " | - |")
    return "\n".join(lines)


def cmd_publish(args) -> int:
    """Upload to a PRIVATE repo. Refuses unless the repo is confirmed private."""
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    extra = {"space_sdk": "docker"} if args.repo_type == "space" else {}
    api.create_repo(args.repo, repo_type=args.repo_type, private=True, exist_ok=True, **extra)
    info = api.repo_info(args.repo, repo_type=args.repo_type)
    if not info.private:
        raise SystemExit(f"{args.repo} is PUBLIC; refusing to upload. Make it private first.")
    if not args.yes:
        print(f"Will upload {args.folder} to PRIVATE {args.repo_type} repo {args.repo}. "
              "Re-run with --yes to confirm.")
        return 3
    api.upload_folder(repo_id=args.repo, folder_path=args.folder, repo_type=args.repo_type,
                      ignore_patterns=["*.pt", "__pycache__/*"])
    print(f"uploaded to PRIVATE {args.repo_type} repo {args.repo}. "
          "Making it public is a separate step you take in its Settings on huggingface.co.")
    return 0


def cmd_publish_web(args) -> int:
    from .webdemo import publish_web_demo
    if not args.yes:
        print(f"Will add {args.onnx} to {args.model_repo} and publish {args.space_dir} as the "
              f"PUBLIC static Space {args.space_repo}. Re-run with --yes to confirm.")
        return 3
    print(_json(publish_web_demo(args.model_repo, args.space_repo, args.onnx, args.space_dir)))
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="slm")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("smoke", help="end-to-end check on a tiny config")
    s.add_argument("--out", default=os.path.join("runs", "smoke"))
    s.add_argument("--local-text", default=os.path.dirname(os.__file__),
                   help="real local text used when HF is unreachable")
    s.add_argument("--train-tokens", type=int, default=200_000)
    s.add_argument("--val-tokens", type=int, default=20_000)
    s.add_argument("--shard-tokens", type=int, default=100_000)
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("plan", help="measure candidates and print the plan")
    s.add_argument("--models", nargs="*")
    s.add_argument("--seconds", type=float, default=60.0)
    s.add_argument("--micro-batch", type=int, default=8)
    s.add_argument("--seq-len", type=int, default=1024)
    s.add_argument("--gpus", type=int, default=2)
    s.add_argument("--gpu-hours", type=float, default=20.0)
    s.add_argument("--model")
    s.add_argument("--tokens", type=int)
    s.add_argument("--out", default=os.path.join("runs", "plan.json"))
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("prepare", help="stream the mix and write shards (CPU)")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--tokenizer", default=None, help="default: <data-dir>/tokenizer")
    s.add_argument("--tokenizer-chars", type=int, default=50_000_000)
    s.add_argument("--train-tokens", type=int, default=100_000_000,
                   help="TOTAL train tokens wanted; a later run adds to what exists")
    s.add_argument("--val-tokens", type=int, default=2_000_000)
    s.add_argument("--shard-tokens", type=int, default=50_000_000)
    s.add_argument("--batch-docs", type=int, default=256)
    s.add_argument("--mix", default="base", choices=["base", "phase2"],
                   help="base: the first 1B-token mix; phase2: more web text + public-domain books")
    s.add_argument("--decontaminate", action="store_true",
                   help="drop documents sharing a 13-gram with LAMBADA/HellaSwag/ARC/PIQA test items")
    s.add_argument("--hub-repo", default=None,
                   help="private HF dataset repo for shards (pulled first, pushed as written)")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="resumable pretraining")
    s.add_argument("--model", default="125m")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--out", default="runs/main")
    s.add_argument("--micro-batch", type=int, default=8)
    s.add_argument("--grad-accum", type=int, default=8)
    s.add_argument("--total-steps", type=int, default=20000)
    s.add_argument("--schedule-start", type=int, default=0,
                   help="continue a finished run: LR warms up again from this step")
    s.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    s.add_argument("--time-budget-hours", type=float, default=11.25)
    s.add_argument("--max-steps", type=int)
    s.add_argument("--data-repo", default=None, help="private HF dataset repo with the shards")
    s.add_argument("--ckpt-repo", default=None, help="private HF model repo for checkpoints")
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("export", help="export a checkpoint to a HF folder and verify it")
    s.add_argument("--checkpoint", required=True, help="a .pt file or a ckpt directory")
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--data-repo", default=None, help="pull the tokenizer from this Hub repo")
    s.add_argument("--ckpt-repo", default=None, help="pull the newest checkpoint from this Hub repo")
    s.add_argument("--out", default=os.path.join("runs", "export"))
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("sft", help="decision-agent SFT")
    s.set_defaults(fn=cmd_sft)

    s = sub.add_parser("chat-sft", help="chat fine-tune: short answers that stop")
    s.add_argument("--base", default="sakthivarshans/SyndraX-125M")
    s.add_argument("--out", default=os.path.join("runs", "chat"))
    s.add_argument("--examples", type=int, default=40000)
    s.add_argument("--val-examples", type=int, default=500)
    s.add_argument("--epochs", type=int, default=1)
    s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--micro-tokens", type=int, default=4096, help="padded tokens per micro-batch")
    s.add_argument("--step-tokens", type=int, default=32768, help="tokens per optimizer step")
    s.add_argument("--eval-every", type=int, default=50)
    s.add_argument("--max-steps", type=int, default=None)
    s.add_argument("--max-answer", type=int, default=320, help="drop longer answers")
    s.add_argument("--push-repo", default=None, help="upload the result to this PRIVATE repo")
    s.set_defaults(fn=cmd_chat_sft)

    s = sub.add_parser("benchmark", help="lm-eval on the export and baselines")
    s.add_argument("--model-dir", default=os.path.join("runs", "export"))
    s.add_argument("--baselines", nargs="*", default=["openai-community/gpt2"])
    s.add_argument("--tasks", default="hellaswag,arc_easy,arc_challenge,piqa,winogrande,"
                                      "lambada_openai,openbookqa")
    s.add_argument("--limit", type=int, default=None, help="sample per task (for a quick look only)")
    s.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--out", default=os.path.join("runs", "bench"))
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("publish", help="push to a PRIVATE Hub repo")
    s.add_argument("--repo", required=True)
    s.add_argument("--folder", required=True)
    s.add_argument("--yes", action="store_true", help="confirm the upload (you approve it)")
    s.add_argument("--repo-type", default="model", choices=["model", "space"])
    s.set_defaults(fn=cmd_publish)

    s = sub.add_parser("publish-web", help="publish the in-browser demo (static Space, free)")
    s.add_argument("--model-repo", required=True, help="the PUBLIC model repo")
    s.add_argument("--space-repo", required=True)
    s.add_argument("--onnx", required=True, help="8-bit model_quantized.onnx (see docs/WEB_DEMO.md)")
    s.add_argument("--space-dir", default="hf_space")
    s.add_argument("--yes", action="store_true", help="confirm (the Space is public)")
    s.set_defaults(fn=cmd_publish_web)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
