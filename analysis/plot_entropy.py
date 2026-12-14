"""
Plot entropy vs training progression (base → ckpts → opsd → lmc) for all model sizes.
Reads from outputs/entropy/*.json — no recomputation needed.

Usage:
  cd /data/home/cuong/RSI
  python analysis/plot_entropy.py
"""
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

OUT_DIR   = "outputs/entropy"
SIZES     = ["0.6B", "4B", "8B"]
CFGS      = ["greedy", "t0.6_p0.9", "t0.7_p0.9", "t1.0_p0.9"]
CFG_LABELS = ["Greedy", "T=0.6 p=0.9", "T=0.7 p=0.9", "T=1.0 p=0.9"]
CFG_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
CFG_STYLES = ["-", "--", "-.", ":"]

SIZE_COLORS = {"0.6B": "#9467bd", "4B": "#2ca02c", "8B": "#1f77b4"}

MTYPES_ORDER = ["base", "ckpt", "opsd", "lmc"]


def load_all():
    results = {}
    for f in glob.glob(f"{OUT_DIR}/*_entropy.json"):
        name = os.path.basename(f).replace("_entropy.json", "")
        with open(f) as fh:
            r = json.load(fh)
        # infer size, mtype, step from name
        for size in SIZES:
            if name.startswith(size + "_") or name == size:
                r["size"] = size
                rest = name[len(size)+1:]
                if rest == "base":
                    r["mtype"] = "base"; r["step"] = 0
                elif rest == "opsd":
                    r["mtype"] = "opsd"; r["step"] = 999
                elif rest.startswith("lmc"):
                    r["mtype"] = "lmc"
                    alpha = rest.replace("lmc", "")
                    r["step"] = 1000
                    r["alpha"] = float(alpha) if alpha else 1.0
                elif rest.startswith("s"):
                    r["mtype"] = "ckpt"; r["step"] = int(rest[1:])
                r["name"] = name
                results[name] = r
                break
    return results


def make_chart(results):
    # ── Figure 1: 3-panel training curve (one per size) ─────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    fig.suptitle("Response Entropy: Training Progression → LMC",
                 fontsize=14, fontweight="bold", y=1.01)

    for ax, size in zip(axes, SIZES):
        # separate entries
        ckpts = sorted([r for r in results.values()
                        if r["size"] == size and r["mtype"] == "ckpt"],
                       key=lambda r: r["step"])
        base  = next((r for r in results.values() if r["size"] == size and r["mtype"] == "base"), None)
        opsd  = next((r for r in results.values() if r["size"] == size and r["mtype"] == "opsd"), None)
        lmcs  = sorted([r for r in results.values() if r["size"] == size and r["mtype"] == "lmc"],
                       key=lambda r: r.get("alpha", 1.0))

        for ci, (cfg, label, col, ls) in enumerate(zip(CFGS, CFG_LABELS, CFG_COLORS, CFG_STYLES)):
            # build trajectory: base → ckpts → opsd
            traj_x, traj_y = [], []
            if base:
                traj_x.append(0); traj_y.append(base["decoding"][cfg]["mean_entropy"])
            for ck in ckpts:
                traj_x.append(ck["step"]); traj_y.append(ck["decoding"][cfg]["mean_entropy"])
            if opsd:
                last_step = ckpts[-1]["step"] if ckpts else 0
                opsd_step = last_step + 100
                traj_x.append(opsd_step); traj_y.append(opsd["decoding"][cfg]["mean_entropy"])
            else:
                opsd_step = traj_x[-1] if traj_x else 0

            ax.plot(traj_x, traj_y, color=col, linestyle=ls, linewidth=2,
                    marker="o", markersize=4, label=label)

            # LMC: plot as x marker at step opsd_step + gap
            for lmc in lmcs:
                lmc_x = opsd_step + 150
                lmc_y = lmc["decoding"][cfg]["mean_entropy"]
                ax.plot(lmc_x, lmc_y, marker="x", markersize=9, color=col,
                        linewidth=2.5, linestyle="none")
                # connect opsd → lmc with dotted line
                if opsd:
                    ax.annotate("", xy=(lmc_x, lmc_y),
                                xytext=(opsd_step, opsd["decoding"][cfg]["mean_entropy"]),
                                arrowprops=dict(arrowstyle="-", color=col,
                                                linestyle="dotted", lw=1.2, alpha=0.6))

        # x-tick labels
        tick_positions, tick_labels = [], []
        if base:
            tick_positions.append(0); tick_labels.append("base")
        for ck in ckpts:
            tick_positions.append(ck["step"]); tick_labels.append(str(ck["step"]))
        if opsd:
            tick_positions.append(opsd_step); tick_labels.append("opsd")
        if lmcs:
            tick_positions.append(opsd_step + 150); tick_labels.append(f"lmc\nα={lmcs[0].get('alpha','?'):g}")

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, fontsize=7.5, rotation=35, ha="right")
        ax.set_title(f"Qwen3-{size}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Mean per-token entropy (nats)" if size == SIZES[0] else "")
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.3, axis="y")
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

        # vertical separator before LMC
        if lmcs and opsd:
            ax.axvline(opsd_step + 75, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    # shared legend
    legend_lines = [Line2D([0], [0], color=c, linestyle=ls, linewidth=2, marker="o",
                            markersize=4, label=lbl)
                    for c, ls, lbl in zip(CFG_COLORS, CFG_STYLES, CFG_LABELS)]
    legend_lines += [Line2D([0], [0], color="gray", marker="x", markersize=8,
                             linewidth=0, label="LMC (×)")]
    fig.legend(handles=legend_lines, loc="lower center", ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, -0.08), frameon=True)

    plt.tight_layout()
    out = f"{OUT_DIR}/entropy_full_chart.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

    # ── Figure 2: heatmap-style table (all models × configs) ─────────────
    all_names = []
    all_vals  = {cfg: [] for cfg in CFGS}

    for size in SIZES:
        entries = []
        base  = next((r for r in results.values() if r["size"] == size and r["mtype"] == "base"), None)
        ckpts = sorted([r for r in results.values() if r["size"] == size and r["mtype"] == "ckpt"],
                       key=lambda r: r["step"])
        opsd  = next((r for r in results.values() if r["size"] == size and r["mtype"] == "opsd"), None)
        lmcs  = sorted([r for r in results.values() if r["size"] == size and r["mtype"] == "lmc"],
                       key=lambda r: r.get("alpha", 1.0))
        for r in ([base] if base else []) + ckpts + ([opsd] if opsd else []) + lmcs:
            if r:
                entries.append(r)

        for r in entries:
            label = r["name"].replace(f"{size}_", "")
            all_names.append(f"{size} {label}")
            for cfg in CFGS:
                all_vals[cfg].append(r["decoding"][cfg]["mean_entropy"])

    n = len(all_names)
    mat = np.array([all_vals[cfg] for cfg in CFGS])  # (4, n)

    fig, ax = plt.subplots(figsize=(max(14, n * 0.55), 4))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(n)); ax.set_xticklabels(all_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(CFG_LABELS, fontsize=9)
    ax.set_title("Entropy Heatmap: All Models × Decoding Configs", fontsize=12, fontweight="bold")
    for i in range(4):
        for j in range(n):
            ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center",
                    fontsize=6.5, color="black" if mat[i,j] < 0.35 else "white")

    # draw size separators
    idx = 0
    for size in SIZES[:-1]:
        cnt = sum(1 for nm in all_names if nm.startswith(size + " "))
        idx += cnt
        ax.axvline(idx - 0.5, color="white", linewidth=2)

    plt.colorbar(im, ax=ax, label="Mean entropy (nats)", shrink=0.8)
    plt.tight_layout()
    out2 = f"{OUT_DIR}/entropy_heatmap.png"
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out2}")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    results = load_all()
    print(f"Loaded {len(results)} models")
    make_chart(results)
    print("Done.")
