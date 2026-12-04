"""
Visualise training dynamics for the 0.6B OPSD run.
Outputs go to img/opsd_0.6b_analysis/.
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

METRICS = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742/metrics.jsonl"
OUT     = "img/opsd_0.6b_analysis"
os.makedirs(OUT, exist_ok=True)

val_data, train_data, rollout_data = {}, {}, {}
with open(METRICS) as f:
    for line in f:
        try:
            obj = json.loads(line)
        except Exception:
            continue
        step = int(obj["step"])
        d = obj.get("data", {})
        if "val-core/math500/acc/mean@1" in d:
            val_data[step] = d
        if "distill_loss" in d:
            train_data.setdefault(step, {}).update(d)
        if "response_length/mean" in d or "critic/score/mean" in d:
            rollout_data.setdefault(step, {}).update(d)

val_steps   = sorted(val_data)
train_steps = sorted(train_data)
roll_steps  = sorted(rollout_data)

val_acc      = [val_data[s]["val-core/math500/acc/mean@1"] * 100 for s in val_steps]
distill_loss = [train_data[s]["distill_loss"] for s in train_steps]
teacher_gap  = [train_data[s].get("teacher_gap", float("nan")) for s in train_steps]
teacher_ent  = [train_data[s].get("teacher_entropy", float("nan")) for s in train_steps]
resp_len     = [rollout_data[s].get("response_length/mean", float("nan")) for s in roll_steps]
clip_ratio   = [rollout_data[s].get("response_length/clip_ratio", float("nan")) for s in roll_steps]
score        = [rollout_data[s].get("critic/score/mean", float("nan")) for s in roll_steps]

def smooth(arr, w=5):
    arr = np.array(arr, dtype=float)
    out = np.convolve(arr, np.ones(w)/w, mode="same")
    for i in range(w//2):
        out[i]      = np.nanmean(arr[:i+w//2+1])
        out[-(i+1)] = np.nanmean(arr[-(i+w//2+1):])
    return out

C = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

# ── Dashboard ──────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.suptitle("0.6B OPSD Training — Dynamics Dashboard", fontsize=14, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

ax0 = fig.add_subplot(gs[0, 0])
ax0.plot(val_steps, val_acc, "o-", color=C[0], linewidth=2, markersize=5)
ax0.axhline(val_acc[0], color="gray", linestyle="--", linewidth=1, label=f"step-0 baseline {val_acc[0]:.1f}%")
ax0.set_xlabel("Training step"); ax0.set_ylabel("MATH500 acc (%, no thinking)")
ax0.set_title("A — Val accuracy")
ax0.legend(fontsize=8); ax0.grid(alpha=0.3)
delta = val_acc[-1] - val_acc[0]
color_arrow = C[3] if delta < 0 else C[2]
ax0.annotate(f"{delta:+.1f}pp",
             xy=(val_steps[-1], val_acc[-1]),
             xytext=(val_steps[-1]-100, val_acc[-1] + (1.5 if delta < 0 else -2)),
             arrowprops=dict(arrowstyle="->", color=color_arrow), color=color_arrow, fontsize=9)

ax1 = fig.add_subplot(gs[0, 1])
ax1.plot(train_steps, distill_loss, color=C[1], linewidth=1.5, alpha=0.5)
ax1.plot(train_steps, smooth(distill_loss), color=C[1], linewidth=2.5, label="smoothed")
ax1.axhline(0, color="black", linestyle="--", linewidth=1, label="KL = 0")
ax1.fill_between(train_steps, distill_loss, 0,
                 where=[v < 0 for v in distill_loss], alpha=0.15, color=C[3])
ax1.set_xlabel("Training step"); ax1.set_ylabel("Distill loss")
ax1.set_title("B — Distill loss")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(train_steps, teacher_gap, color=C[2], linewidth=1.5, alpha=0.5)
ax2.plot(train_steps, smooth(teacher_gap), color=C[2], linewidth=2.5, label="teacher gap (smoothed)")
ax2.set_xlabel("Training step"); ax2.set_ylabel("Teacher − student log-prob gap")
ax2.set_title("C — Teacher/student divergence")
ax2b = ax2.twinx()
ax2b.plot(train_steps, teacher_ent, color=C[0], linewidth=1.5, alpha=0.4, linestyle="--")
ax2b.plot(train_steps, smooth(teacher_ent), color=C[0], linewidth=2, linestyle="--")
ax2b.set_ylabel("Teacher entropy", color=C[0])
ax2b.tick_params(axis="y", colors=C[0])
lines = [Line2D([0],[0],color=C[2],lw=2), Line2D([0],[0],color=C[0],lw=2,linestyle="--")]
ax2.legend(lines, ["teacher gap", "teacher entropy"], fontsize=8)
ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(roll_steps, resp_len, color=C[3], linewidth=1.5, alpha=0.5)
ax3.plot(roll_steps, smooth(resp_len), color=C[3], linewidth=2.5, label="resp len (smoothed)")
ax3.set_xlabel("Training step"); ax3.set_ylabel("Mean response length (tokens)", color=C[3])
ax3.tick_params(axis="y", colors=C[3])
ax3.set_title("D — Responses & truncation")
ax3b = ax3.twinx()
ax3b.plot(roll_steps, [v*100 for v in clip_ratio], color="purple", linewidth=1.5, alpha=0.5)
ax3b.plot(roll_steps, smooth([v*100 for v in clip_ratio]), color="purple", linewidth=2, linestyle="--")
ax3b.set_ylabel("Clip ratio (%)", color="purple")
ax3b.tick_params(axis="y", colors="purple")
lines = [Line2D([0],[0],color=C[3],lw=2), Line2D([0],[0],color="purple",lw=2,linestyle="--")]
ax3.legend(lines, ["resp len", "clip %"], fontsize=8)
ax3.grid(alpha=0.3)

fig.savefig(f"{OUT}/dashboard.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}/dashboard.png")

# ── Training score ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(roll_steps, score, color=C[0], linewidth=1, alpha=0.4)
ax.plot(roll_steps, smooth(score, w=7), color=C[0], linewidth=2.5, label="training score (smoothed)")
ax.set_xlabel("Training step"); ax.set_ylabel("Score (fraction correct)")
ax.set_title("0.6B OPSD — Training rollout score over time")
ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 1.0)
fig.tight_layout()
fig.savefig(f"{OUT}/training_score.png", dpi=150)
plt.close(fig)
print(f"saved {OUT}/training_score.png")

# ── Summary table ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 4))
ax.axis("off")
headers = ["Step", "Val acc (%)", "Distill loss", "Teacher gap", "Resp len", "Clip %", "Train score"]
rows = []
for step in val_steps:
    td = train_data.get(step, {})
    rd = rollout_data.get(step, {})
    rows.append([
        str(step),
        f"{val_data[step]['val-core/math500/acc/mean@1']*100:.1f}",
        f"{td.get('distill_loss', float('nan')):.4f}",
        f"{td.get('teacher_gap', float('nan')):.3f}",
        f"{rd.get('response_length/mean', float('nan')):.0f}",
        f"{rd.get('response_length/clip_ratio', float('nan'))*100:.1f}",
        f"{rd.get('critic/score/mean', float('nan')):.3f}",
    ])
tbl = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
for j in range(len(headers)):
    tbl[(0,j)].set_facecolor("#4C72B0")
    tbl[(0,j)].set_text_props(color="white", fontweight="bold")
for i, step in enumerate(val_steps):
    acc = val_data[step]["val-core/math500/acc/mean@1"] * 100
    color = "#ffcccc" if acc < 55 else "#fff3cc" if acc < 60 else "#ccffcc"
    tbl[(i+1, 1)].set_facecolor(color)
ax.set_title("0.6B OPSD — Per-checkpoint summary", fontsize=11, pad=10, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT}/summary_table.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}/summary_table.png")
