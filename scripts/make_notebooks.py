"""Generate the Kaggle launcher notebooks. Logic lives in the `slm` package.

Run order (each is its own Kaggle notebook):
  1. 01_smoke_cpu          CPU, 2 min: proves the pipeline works end to end.
  2. 02_prepare_data       CPU, repeat until the token target is reached (each run adds data).
                           Phase 2 adds 2B tokens (web + public-domain books), benchmark-decontaminated.
  3. 03_pretrain_gpu       GPU T4 x2, ~10 h per commit; re-run to resume from the Hub checkpoint.
  4. 04_export_eval        export the newest checkpoint and run the benchmark.
  5. 05_publish            upload the model and the demo Space (private) to Hugging Face.
  6. 06_chat_sft_colab     Google Colab (free T4): chat fine-tune so it answers questions briefly.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")

SETUP = '''import os, subprocess, sys
# Secrets come from Kaggle Secrets; nothing is written into this file.
from kaggle_secrets import UserSecretsClient
sec = UserSecretsClient()
os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
os.environ["SLM_REPO_URL"] = sec.get_secret("SLM_REPO_URL")
if not os.path.isdir("/kaggle/working/slm"):
    subprocess.run(["git", "clone", "--depth", "1", os.environ["SLM_REPO_URL"], "/kaggle/working/slm"], check=True)
os.chdir("/kaggle/working/slm")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
'''

# Edit these two names once. They must be PRIVATE repos on your Hugging Face account.
REPOS = '''# EDIT ME: your private Hugging Face repos (created automatically if missing).
DATA_REPO = "YOUR_HF_USERNAME/slm-data-private"   # dataset repo: shards + tokenizer
CKPT_REPO = "YOUR_HF_USERNAME/slm-ckpt-private"   # model repo: checkpoints
'''

HW = '''# Hardware check: the log will show whether a GPU is actually visible to PyTorch.
import torch, subprocess
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
'''

COLAB_SETUP = '''import os, subprocess, sys
# The token comes from Colab secrets; nothing is written into this file.
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
if not os.path.isdir("/content/slm"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/sakthivarshans/SyndraX.git", "/content/slm"], check=True)
os.chdir("/content/slm")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
'''

NOTEBOOKS = {
    "01_smoke_cpu.ipynb": [
        "# 01 - Smoke test (CPU). Accelerator: None. Takes a few minutes.",
        SETUP,
        HW,
        "# Tiny model, real text, end to end: tokenizer, shards, train, checkpoint, resume, export, generate.\n"
        "!python -m slm.cli smoke --out /kaggle/working/runs/smoke\n",
    ],
    "02_prepare_data.ipynb": [
        "# 02 - Prepare data (CPU). Accelerator: None. Re-run to add more tokens.\n"
        "# Each run pulls what exists from the private Hub repo, adds shards, and pushes them back.\n"
        "# Run ONE of the two cells below. Re-running the same cell resumes where it stopped.",
        SETUP,
        REPOS,
        "# Phase 1 (done if you already have 1B tokens): tokenizer + the base mix.\n"
        "# !python -m slm.cli prepare --data-dir /kaggle/working/data --hub-repo {DATA_REPO} "
        "--tokenizer-chars 50000000 --train-tokens 1000000000 --shard-tokens 50000000\n",
        "# Phase 2: +2B tokens (more web text from unread files, public-domain books), same tokenizer.\n"
        "# Documents overlapping the benchmark test sets (13-grams) are dropped.\n"
        "!python -m slm.cli prepare --data-dir /kaggle/working/data --hub-repo {DATA_REPO} "
        "--mix phase2 --decontaminate --train-tokens 3000000000 --shard-tokens 50000000\n",
    ],
    "03_pretrain_gpu.ipynb": [
        "# 03 - Pretraining (GPU T4 x2). Accelerator: GPU T4 x2. Re-run the same notebook to resume.\n"
        "# Continues the finished 6000-step model to 21000 steps over ~3 sessions (LR warms up again).\n"
        "# Keep --total-steps and --schedule-start the same in every session.",
        SETUP,
        REPOS,
        HW,
        "!torchrun --standalone --nproc_per_node=2 --max-restarts=3 -m slm.cli train --model 125m "
        "--data-dir /kaggle/working/data --out /kaggle/working/runs/main "
        "--data-repo {DATA_REPO} --ckpt-repo {CKPT_REPO} --time-budget-hours 9.75 --total-steps 21000 --schedule-start 6000\n",
    ],
    "04_export_eval.ipynb": [
        "# 04 - Export the newest checkpoint and run the benchmark. Accelerator: None (uses no GPU quota).",
        SETUP,
        REPOS,
        "!python -m slm.cli export --checkpoint /kaggle/working/runs/main/ckpt "
        "--tokenizer /kaggle/working/data/tokenizer --data-repo {DATA_REPO} --ckpt-repo {CKPT_REPO} "
        "--out /kaggle/working/runs/export\n",
        "# Full benchmark: our model vs GPT-2 (124M), same 7 tests, same settings, no sampling.\n"
        "# On CPU this takes a few hours; it uses no GPU quota. Prints a side-by-side table.\n"
        "%cd /kaggle/working/slm\n"
        "!pip install -q lm-eval\n"
        "!python -m slm.cli benchmark --model-dir /kaggle/working/runs/export --out /kaggle/working/runs/bench\n",
    ],
    "05_publish.ipynb": [
        "# 05 - Publish SyndraX to Hugging Face. Accelerator: None (uses no GPU quota).\n"
        "# Uploads the model and the demo Space as PRIVATE repos. Making them public is a\n"
        "# separate step you take yourself in each repo's Settings on huggingface.co.",
        SETUP,
        REPOS,
        "# EDIT ME: the public names for the model and the demo.\n"
        "MODEL_REPO = \"YOUR_HF_USERNAME/SyndraX-125M\"\n"
        "SPACE_REPO = \"YOUR_HF_USERNAME/SyndraX-demo\"\n",
        "# Export the final checkpoint (downloaded from the checkpoint repo) to Hugging Face format.\n"
        "!python -m slm.cli export --checkpoint /kaggle/working/runs/main/ckpt "
        "--tokenizer /kaggle/working/data/tokenizer --data-repo {DATA_REPO} --ckpt-repo {CKPT_REPO} "
        "--out /kaggle/working/runs/export\n"
        "!cp MODEL_CARD.md /kaggle/working/runs/export/README.md\n"
        "!cp docs/benchmark_syndrax_vs_gpt2.png /kaggle/working/runs/export/\n"
        "!ls -lh /kaggle/working/runs/export\n",
        "# Upload: the model, then the Streamlit demo (a Docker Space).\n"
        "!python -m slm.cli publish --repo $MODEL_REPO --folder /kaggle/working/runs/export --yes\n"
        "!python -m slm.cli publish --repo $SPACE_REPO --folder space --repo-type space --yes\n",
    ],
    "06_chat_sft_colab.ipynb": [
        "# 06 - Chat fine-tune on Google Colab (free T4 GPU), roughly an hour (not yet timed on Colab).\n"
        "# Runtime -> Change runtime type -> T4 GPU. Add your Hugging Face WRITE token as a Colab\n"
        "# secret named HF_TOKEN (key icon on the left) and switch on 'Notebook access'.\n"
        "# Teaches SyndraX to answer a question briefly and then stop. It does not make a 126M\n"
        "# model reliably correct: check its answers before trusting them.",
        COLAB_SETUP,
        HW,
        "# EDIT ME: where the result is uploaded (a PRIVATE model repo, created if missing).\n"
        "CHAT_REPO = \"YOUR_HF_USERNAME/SyndraX-125M-Instruct\"\n",
        "# Train (about 40k question/answer pairs), compare base vs chat on 20 fixed questions,\n"
        "# and upload the best checkpoint privately. If Colab disconnects, just run it again.\n"
        "!python -m slm.cli chat-sft --out /content/runs/chat --push-repo $CHAT_REPO\n",
        "# Optional (time not measured on Colab): the same 7 benchmarks as before, chat model vs base model vs GPT-2.\n"
        "# These score knowledge and common sense, not how well it answers questions.\n"
        "!pip install -q \"lm-eval>=0.4.5\"\n"
        "!python -m slm.cli benchmark --model-dir $CHAT_REPO "
        "--baselines sakthivarshans/SyndraX-125M openai-community/gpt2 --out /content/runs/bench\n",
    ],
}



def cell(src, kind="code"):
    return {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {})}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        rendered = []
        for i, c in enumerate(cells):
            c = c.replace("{DATA_REPO}", "$DATA_REPO").replace("{CKPT_REPO}", "$CKPT_REPO")
            rendered.append(cell(c, "markdown" if i == 0 else "code"))
        nb = {"cells": rendered,
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print("wrote", name)


if __name__ == "__main__":
    main()
