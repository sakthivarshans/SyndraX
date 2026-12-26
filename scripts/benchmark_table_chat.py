import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, INK2, SURF, RULE, HEAD = "#191919", "#666666", "#ffffff", "#e4e4e4", "#f4f4f4"
# Unrounded scores from the Colab run (fp16 on one T4, lm-eval, zero-shot, full test sets).
rows = [  # test, measures, chat, base, gpt2, higher_is_better
    ("ARC-Easy", "school science", .4322, .4251, .3956, True),
    ("ARC-Challenge", "harder science", .2483, .2466, .2278, True),
    ("OpenBookQA", "science facts", .2820, .2940, .2720, True),
    ("Winogrande", 'who "it" refers to', .5091, .5241, .5178, True),
    ("HellaSwag", "sensible story ending", .3012, .3013, .3117, True),
    ("PIQA", "physical common sense", .6034, .6094, .6246, True),
    ("LAMBADA", "last word of a story", .2674, .3089, .3219, True),
]
ppl = ("LAMBADA perplexity", "lower is better", 85.9315, 48.7994, 40.0731, False)
avg = tuple(sum(r[i] for r in rows) / len(rows) for i in (2, 3, 4))
pct = lambda v: 100 * v

W, rowh = 13.5, 0.52
n = len(rows) + 2
H = 1.55 + rowh * (n + 1) + 0.05
fig = plt.figure(figsize=(W, H), dpi=200, facecolor=SURF)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
L, R = 0.5, W - 0.5
cx = {"test": L + 0.15, "meas": L + 3.0, "c": L + 7.2, "b": L + 8.6, "g": L + 9.9, "d": R - 0.2}
y = H - 0.6
ax.text(L, y, "SyndraX Chat vs SyndraX vs GPT-2", fontsize=20, fontweight="bold", color=INK, va="center")
ax.text(L, y - 0.45, "~125M-parameter models, zero-shot, full test sets, one run with the same settings (lm-evaluation-harness)",
        fontsize=11, color=INK2, va="center")
y = H - 1.55
ax.add_patch(Rectangle((L, y - rowh / 2), R - L, rowh, color=HEAD, lw=0))
for k, t, ha in (("test", "Test", "left"), ("meas", "What it measures", "left"), ("c", "SyndraX Chat", "right"),
                 ("b", "SyndraX", "right"), ("g", "GPT-2", "right"), ("d", "Chat vs SyndraX", "right")):
    ax.text(cx[k], y, t, fontsize=11, fontweight="bold", color=INK, va="center", ha=ha)

def row(t, m, vals, hib, y, scale, bold_all=False):
    best = max(vals) if hib else min(vals)
    ax.text(cx["test"], y, t, fontsize=11.5, color=INK, va="center", fontweight="bold" if bold_all else "normal")
    ax.text(cx["meas"], y, m, fontsize=10.5, color=INK2, va="center")
    for k, v in zip(("c", "b", "g"), vals):
        ax.text(cx[k], y, f"{scale(v):.1f}", fontsize=12, color=INK, va="center", ha="right",
                fontweight="bold" if v == best else "normal")
    d = round(scale(vals[0]) - scale(vals[1]), 1)
    txt = "\u2014" if not hib else ("0.0" if d == 0 else f"{d:+.1f}".replace("-", "\u2212"))
    ax.text(cx["d"], y, txt, fontsize=12, color=INK, va="center", ha="right")

for r in rows + [ppl]:
    y -= rowh
    row(r[0], r[1], r[2:5], r[5], y, pct if r[5] else (lambda v: v))
    ax.plot([L, R], [y - rowh / 2, y - rowh / 2], color=RULE, lw=0.8)
y -= rowh
ax.plot([L, R], [y + rowh / 2, y + rowh / 2], color=INK, lw=1.2)
row("Average of the 7 scores", "", avg, True, y, pct, bold_all=True)
fig.savefig("d:/Syndra/docs/benchmark_chat_vs_base_vs_gpt2.png", facecolor=SURF)
print([round(100 * a, 2) for a in avg])
