"""Generate the thin Kaggle launcher notebooks. Logic lives in the `slm` package."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")

SETUP = '''import os, subprocess, sys
# The repo URL and tokens come from Kaggle Secrets (or env), never from this file.
from kaggle_secrets import UserSecretsClient  # available on Kaggle only
sec = UserSecretsClient()
os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
REPO_URL = sec.get_secret("SLM_REPO_URL")
os.environ["SLM_REPO_URL"] = REPO_URL
if not os.path.isdir("/kaggle/working/slm"):
    subprocess.run(["git", "clone", REPO_URL, "/kaggle/working/slm"], check=True)
os.chdir("/kaggle/working/slm")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
'''

NOTEBOOKS = {
    "01_smoke_and_tokenize.ipynb": [
        "# 01 - Smoke test (always first), then CPU tokenisation of the pretraining mix",
        SETUP,
        "# End-to-end check on a tiny config: tokenizer, shards, train, resume, export, generate.\n"
        "!python -m slm.cli smoke --out /kaggle/working/runs/smoke\n",
        "# Plan first: measures the candidates on this GPU and prints the plan before training.\n"
        "!python -m slm.cli plan --seconds 60 --gpus 2 --gpu-hours 20 --out /kaggle/working/runs/plan.json\n",
        "# Tokenise on CPU (no GPU quota). Re-running resumes from the manifest.\n"
        "!python -m slm.cli prepare --data-dir /kaggle/working/data --tokenizer /kaggle/working/data/tokenizer\n",
    ],
    "02_pretrain.ipynb": [
        "# 02 - Resumable pretraining. Re-run this notebook to continue from the last checkpoint.",
        SETUP,
        "# Two GPUs via torchrun (DDP). Stops itself before the 12 h Kaggle cap.\n"
        "!torchrun --standalone --nproc_per_node=2 -m slm.cli train --model 125m "
        "--data-dir /kaggle/working/data --out /kaggle/working/runs/main --time-budget-hours 11.25\n",
    ],
    "03_sft.ipynb": [
        "# 03 - Decision-agent SFT (about 1.5 h on GPU)",
        SETUP,
        "# Not implemented yet: this will exit with an error (see docs/DESIGN.md).\n!python -m slm.cli sft\n",
    ],
    "04_export_benchmark.ipynb": [
        "# 04 - Export, benchmark (same harness for baselines), then a PRIVATE publish",
        SETUP,
        "!python -m slm.cli export --checkpoint /kaggle/working/runs/main/ckpt "
        "--tokenizer /kaggle/working/data/tokenizer --out /kaggle/working/runs/export\n",
        "!python -m slm.cli benchmark --model-dir /kaggle/working/runs/export --out /kaggle/working/runs/bench\n",
        "# Publishing needs your explicit --yes. It is private only; going public is a separate step.\n"
        "# !python -m slm.cli publish --repo YOUR_USER/slm-125m-private --folder /kaggle/working/runs/export --yes\n",
    ],
}


def cell(src, kind="code"):
    lines = src.splitlines(keepends=True)
    base = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        base.update({"execution_count": None, "outputs": []})
    return base


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {"cells": [cell(c, "markdown" if i == 0 else "code") for i, c in enumerate(cells)],
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print("wrote", name)


if __name__ == "__main__":
    main()
