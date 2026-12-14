"""
Paper figure: OPSD raises response entropy while MATH500 accuracy peaks and declines.

Left : relative change (%) of mean per-token entropy vs. base, greedy decoding,
       100 MATH test problems (outputs/entropy/*_entropy.json).
Right: change (points) of MATH500 greedy accuracy vs. base, from the OPSD runs'
       validation logs (metrics.jsonl).
Also prints the Spearman correlation between entropy and accuracy over checkpoints.

Usage:
  cd /data/home/cuong/RSI
  python analysis/plot_backbone_collapse.py [--out PATH.pdf]
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ENT_DIR = "outputs/entropy"
RUNS = {
    "0.6B": ("/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742", 748),
    "4B":   ("/data/home/cuong/RLCSD/outputs/math12k/Qwen3-4B/opsd/20261125.210718", 748),
    "8B":   ("/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038", 700),
}
COLORS = {"0.6B": "#257de0", "4B": "#f47230", "8B": "#00b894"}   # validated categorical slots 1-3
MARKERS = {"0.6B": "o", "4B": "s", "8B": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def entropy_curve(size, final_step, cfg="greedy"):
    steps, vals = [], []
    for s in [0] + list(range(100, 800, 100)) + [final_step]:
        name = "base" if s == 0 else ("opsd" if s == final_step else f"s{s}")
        f = f"{ENT_DIR}/{size}_{name}_entropy.json"
        if os.path.exists(f) and s not in steps:
            steps.append(s)
            vals.append(json.load(open(f))["decoding"][cfg]["mean_entropy"])
    return np.array(steps), np.array(vals)


def accuracy_curve(run):
    steps, vals = [], []
    for line in open(f"{run}/metrics.jsonl"):
        d = json.loads(line)
        v = d["data"].get("val-core/math500/acc/mean@1")
        if v is not None:
            steps.append(d["step"]); vals.append(v)
    return np.array(steps), np.array(vals)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axhline(0, color=TEXT2, lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("OPSD training step", fontsize=9, color=TEXT)


def label_ends(ax, ends):
    """Direct labels at line ends, nudged apart vertically to avoid collisions."""
    ends = sorted(ends, key=lambda e: e[1])
    lo, hi = ax.get_ylim(); gap = 0.075 * (hi - lo)
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, _, size), y in zip(ends, ys):   # one label column right of the data
        ax.text(790, y, size, va="center", fontsize=8, color=TEXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/home/cuong/Information-Flow-Enhanced-Post-training---NeurIPS-2027/figures/backbone_collapse.pdf")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig, (axE, axA) = plt.subplots(1, 2, figsize=(6.6, 2.4), constrained_layout=True)
    endsE, endsA = [], []
    print(f"{'size':5s} {'H_base':>7s} {'H_final':>7s} {'dH%':>6s} {'acc0':>6s} {'acc_peak@':>10s} {'acc_final':>9s} {'rho(H,acc)':>10s}")
    for size, (run, final) in RUNS.items():
        sE, H = entropy_curve(size, final)
        sA, acc = accuracy_curve(run)
        rel = 100 * (H / H[0] - 1)
        dacc = 100 * (acc - acc[0])
        kw = dict(color=COLORS[size], marker=MARKERS[size], lw=2, ms=4.5,
                  markeredgecolor="white", markeredgewidth=0.8, label=size)
        axE.plot(sE, rel, **kw); endsE.append((sE[-1], rel[-1], size))
        axA.plot(sA, dacc, **{**kw, "ms": 3.5}); endsA.append((sA[-1], dacc[-1], size))
        # Spearman over checkpoints that have both measurements
        common = [s for s in sE if s in set(sA)]
        h = [H[list(sE).index(s)] for s in common]; a = [acc[list(sA).index(s)] for s in common]
        rho, p = spearmanr(h, a)
        pk = int(np.argmax(acc))
        print(f"{size:5s} {H[0]:7.3f} {H[-1]:7.3f} {rel[-1]:6.1f} {acc[0]:6.3f} {acc[pk]:.3f}@{sA[pk]:<4d} {acc[-1]:9.3f} {rho:7.2f} (p={p:.3f}, n={len(common)})")

    style(axE); style(axA)
    axE.set_title("Mean per-token entropy (change vs. base, %)", fontsize=9, color=TEXT, loc="left")
    axA.set_title("MATH500 accuracy (change vs. base, points)", fontsize=9, color=TEXT, loc="left")
    for ax, ends in ((axE, endsE), (axA, endsA)):
        ax.set_xlim(-20, 880)
        label_ends(ax, ends)
    fig.text(0.995, -0.04, "Entropy: greedy decoding, 100 MATH test problems. Accuracy: greedy, MATH500.",
             ha="right", fontsize=6.5, color=TEXT2)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
