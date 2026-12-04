"""
Side-by-side comparison dashboard for 0.6B vs 8B OPSD runs.
Both columns share the same y-axis scale on each row.
Output: img/opsd_comparison/comparison_dashboard.png
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

RUNS = {
    "0.6B": "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742/metrics.jsonl",
    "8B":   "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/metrics.jsonl",
}
OUT = "img/opsd_comparison"
os.makedirs(OUT, exist_ok=True)


def load(path):
    val, train, rollout = {}, {}, {}
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            step = int(obj["step"])
            d = obj.get("data", {})
            if "val-core/math500/acc/mean@1" in d:
                val[step] = d
            if "distill_loss" in d:
                train.setdefault(step, {}).update(d)
            if "response_length/mean" in d or "critic/score/mean" in d:
                rollout.setdefault(step, {}).update(d)
    return val, train, rollout


def smooth(arr, w=5):
    arr = np.array(arr, dtype=float)
    out = np.convolve(arr, np.ones(w)/w, mode="same")
    for i in range(w//2):
        out[i]      = np.nanmean(arr[:i+w//2+1])
        out[-(i+1)] = np.nanmean(arr[-(i+w//2+1):])
    return out


def ylims(*arrays, pad=0.05):
    vals = [v for arr in arrays for v in arr if not np.isnan(v)]
    lo, hi = min(vals), max(vals)
    rng = hi - lo or 1
    return lo - pad*rng, hi + pad*rng


data = {}
for name, path in RUNS.items():
    v, t, r = load(path)
    data[name] = dict(
        val_steps   = sorted(v),
        train_steps = sorted(t),
        roll_steps  = sorted(r),
        val_acc     = [v[s]["val-core/math500/acc/mean@1"]*100 for s in sorted(v)],
        distill     = [t[s]["distill_loss"] for s in sorted(t)],
        tgap        = [t[s].get("teacher_gap", float("nan")) for s in sorted(t)],
        tent        = [t[s].get("teacher_entropy", float("nan")) for s in sorted(t)],
        resp_len    = [r[s].get("response_length/mean", float("nan")) for s in sorted(r)],
        clip        = [r[s].get("response_length/clip_ratio", float("nan"))*100 for s in sorted(r)],
        score       = [r[s].get("critic/score/mean", float("nan")) for s in sorted(r)],
    )

COLORS = {"0.6B": "#4C72B0", "8B": "#DD8452"}

lim_acc     = ylims(*[data[n]["val_acc"]  for n in RUNS])
lim_distill = ylims(*[data[n]["distill"]  for n in RUNS])
lim_tgap    = ylims(*[data[n]["tgap"]     for n in RUNS])
lim_tent    = ylims(*[data[n]["tent"]     for n in RUNS])
lim_resp    = ylims(*[data[n]["resp_len"] for n in RUNS])
lim_clip    = ylims(*[data[n]["clip"]     for n in RUNS])

panel_labels = [
    "A — Val accuracy (no thinking)",
    "B — Distill loss",
    "C — Teacher/student divergence",
    "D — Response length & truncation",
]

fig = plt.figure(figsize=(14, 14))
fig.suptitle("0.6B vs 8B OPSD — Training Dynamics (same scale)", fontsize=14, fontweight="bold", y=0.99)
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.30)

for col, name in enumerate(["0.6B", "8B"]):
    d = data[name]
    c = COLORS[name]

    # Row 0 — val accuracy
    ax = fig.add_subplot(gs[0, col])
    ax.plot(d["val_steps"], d["val_acc"], "o-", color=c, linewidth=2, markersize=4)
    ax.axhline(d["val_acc"][0], color="gray", linestyle="--", linewidth=1,
               label=f"baseline {d['val_acc'][0]:.1f}%")
    ax.set_ylim(lim_acc)
    ax.set_title(f"{panel_labels[0]}\n({name})", fontsize=9)
    ax.set_xlabel("Step"); ax.set_ylabel("Acc (%)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    delta = d["val_acc"][-1] - d["val_acc"][0]
    ax.annotate(f"{delta:+.1f}pp",
                xy=(d["val_steps"][-1], d["val_acc"][-1]),
                xytext=(d["val_steps"][-1]-120, d["val_acc"][-1]+(1.2 if delta < 0 else -1.8)),
                arrowprops=dict(arrowstyle="->", color="red"), color="red", fontsize=8)

    # Row 1 — distill loss
    ax = fig.add_subplot(gs[1, col])
    ax.plot(d["train_steps"], d["distill"], color=c, linewidth=1, alpha=0.4)
    ax.plot(d["train_steps"], smooth(d["distill"]), color=c, linewidth=2.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.fill_between(d["train_steps"], d["distill"], 0,
                    where=[v < 0 for v in d["distill"]], alpha=0.15, color="red")
    ax.set_ylim(lim_distill)
    ax.set_title(f"{panel_labels[1]}\n({name})", fontsize=9)
    ax.set_xlabel("Step"); ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)

    # Row 2 — teacher gap + entropy
    ax = fig.add_subplot(gs[2, col])
    ax.plot(d["train_steps"], d["tgap"], color=c, linewidth=1, alpha=0.4)
    ax.plot(d["train_steps"], smooth(d["tgap"]), color=c, linewidth=2.5, label="teacher gap")
    ax.set_ylim(lim_tgap)
    ax.set_xlabel("Step"); ax.set_ylabel("|teacher − student| log-prob", color=c)
    ax.tick_params(axis="y", colors=c)
    ax.set_title(f"{panel_labels[2]}\n({name})", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(d["train_steps"], d["tent"], color="gray", linewidth=1, alpha=0.4, linestyle="--")
    ax2.plot(d["train_steps"], smooth(d["tent"]), color="gray", linewidth=2, linestyle="--")
    ax2.set_ylim(lim_tent)
    ax2.set_ylabel("Teacher entropy", color="gray")
    ax2.tick_params(axis="y", colors="gray")
    lines = [Line2D([0],[0],color=c,lw=2), Line2D([0],[0],color="gray",lw=2,linestyle="--")]
    ax.legend(lines, ["teacher gap", "teacher entropy"], fontsize=7)
    ax.grid(alpha=0.3)

    # Row 3 — resp len + clip
    ax = fig.add_subplot(gs[3, col])
    ax.plot(d["roll_steps"], d["resp_len"], color=c, linewidth=1, alpha=0.4)
    ax.plot(d["roll_steps"], smooth(d["resp_len"]), color=c, linewidth=2.5, label="resp len")
    ax.set_ylim(lim_resp)
    ax.set_xlabel("Step"); ax.set_ylabel("Mean resp length (tokens)", color=c)
    ax.tick_params(axis="y", colors=c)
    ax.set_title(f"{panel_labels[3]}\n({name})", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(d["roll_steps"], d["clip"], color="purple", linewidth=1, alpha=0.4, linestyle="--")
    ax2.plot(d["roll_steps"], smooth(d["clip"]), color="purple", linewidth=2, linestyle="--")
    ax2.set_ylim(lim_clip)
    ax2.set_ylabel("Clip ratio (%)", color="purple")
    ax2.tick_params(axis="y", colors="purple")
    lines = [Line2D([0],[0],color=c,lw=2), Line2D([0],[0],color="purple",lw=2,linestyle="--")]
    ax.legend(lines, ["resp len", "clip %"], fontsize=7)
    ax.grid(alpha=0.3)

fig.savefig(f"{OUT}/comparison_dashboard.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}/comparison_dashboard.png")
