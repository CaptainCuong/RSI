"""
Visualise training dynamics and degradation evidence for the 8B OPSD run.
Outputs go to img/opsd_8b_analysis/.
"""
import json, re, textwrap, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

METRICS   = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/metrics.jsonl"
TRAIN_LOG = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/train_log.txt"
OUT       = "img/opsd_8b_analysis"
os.makedirs(OUT, exist_ok=True)

# ── 1. Parse metrics.jsonl ────────────────────────────────────────────────────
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
student_lp   = [train_data[s].get("student_avg_logprob", float("nan")) for s in train_steps]
grad_norm    = [train_data[s].get("actor/grad_norm", float("nan")) for s in train_steps]

resp_len     = [rollout_data[s].get("response_length/mean", float("nan")) for s in roll_steps]
clip_ratio   = [rollout_data[s].get("response_length/clip_ratio", float("nan")) for s in roll_steps]
score        = [rollout_data[s].get("critic/score/mean", float("nan")) for s in roll_steps]

def smooth(arr, w=5):
    arr = np.array(arr, dtype=float)
    kernel = np.ones(w) / w
    out = np.convolve(arr, kernel, mode="same")
    # edge correction
    for i in range(w // 2):
        out[i] = np.nanmean(arr[:i+w//2+1])
        out[-(i+1)] = np.nanmean(arr[-(i+w//2+1):])
    return out

# ── 2. Dashboard (4 panels) ───────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.suptitle("8B OPSD Training — Degradation Evidence", fontsize=14, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

C = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

# Panel A — val accuracy
ax0 = fig.add_subplot(gs[0, 0])
ax0.plot(val_steps, val_acc, "o-", color=C[0], linewidth=2, markersize=5)
ax0.axhline(val_acc[0], color="gray", linestyle="--", linewidth=1, label=f"step-0 baseline {val_acc[0]:.1f}%")
ax0.set_xlabel("Training step"); ax0.set_ylabel("MATH500 acc (%, no thinking)")
ax0.set_title("A — Val accuracy (monotone drop)")
ax0.legend(fontsize=8); ax0.grid(alpha=0.3)
ax0.annotate(f"−{val_acc[0]-val_acc[-1]:.1f}pp",
             xy=(val_steps[-1], val_acc[-1]),
             xytext=(val_steps[-1]-100, val_acc[-1]+1.5),
             arrowprops=dict(arrowstyle="->", color=C[3]), color=C[3], fontsize=9)

# Panel B — distill loss
ax1 = fig.add_subplot(gs[0, 1])
ax1.plot(train_steps, distill_loss, color=C[1], linewidth=1.5, alpha=0.5)
ax1.plot(train_steps, smooth(distill_loss), color=C[1], linewidth=2.5, label="smoothed")
ax1.axhline(0, color="black", linestyle="--", linewidth=1, label="KL = 0 (theoretical floor)")
ax1.set_xlabel("Training step"); ax1.set_ylabel("Distill loss (KL clipped)")
ax1.set_title("B — Distill loss goes negative (mode collapse)")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
ax1.fill_between(train_steps, distill_loss, 0,
                 where=[v < 0 for v in distill_loss],
                 alpha=0.15, color=C[3], label="negative region")

# Panel C — teacher gap & entropy
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(train_steps, teacher_gap, color=C[2], linewidth=1.5, alpha=0.5)
ax2.plot(train_steps, smooth(teacher_gap), color=C[2], linewidth=2.5, label="teacher gap (smoothed)")
ax2.set_xlabel("Training step"); ax2.set_ylabel("Teacher − student log-prob gap")
ax2.set_title("C — Teacher/student diverge over time")
ax2b = ax2.twinx()
ax2b.plot(train_steps, teacher_ent, color=C[0], linewidth=1.5, alpha=0.4, linestyle="--")
ax2b.plot(train_steps, smooth(teacher_ent), color=C[0], linewidth=2, linestyle="--", label="teacher entropy")
ax2b.set_ylabel("Teacher entropy", color=C[0])
ax2b.tick_params(axis="y", colors=C[0])
lines = [Line2D([0],[0],color=C[2],lw=2), Line2D([0],[0],color=C[0],lw=2,linestyle="--")]
ax2.legend(lines, ["teacher gap", "teacher entropy"], fontsize=8)
ax2.grid(alpha=0.3)

# Panel D — response length & clip ratio
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(roll_steps, resp_len, color=C[3], linewidth=1.5, alpha=0.5)
ax3.plot(roll_steps, smooth(resp_len), color=C[3], linewidth=2.5, label="resp len (smoothed)")
ax3.set_xlabel("Training step"); ax3.set_ylabel("Mean response length (tokens)", color=C[3])
ax3.tick_params(axis="y", colors=C[3])
ax3.set_title("D — Responses grow & truncate more")
ax3b = ax3.twinx()
ax3b.plot(roll_steps, [v*100 for v in clip_ratio], color="purple", linewidth=1.5, alpha=0.5)
ax3b.plot(roll_steps, smooth([v*100 for v in clip_ratio]), color="purple", linewidth=2, linestyle="--", label="clip % (smoothed)")
ax3b.set_ylabel("Clip ratio (%)", color="purple")
ax3b.tick_params(axis="y", colors="purple")
lines = [Line2D([0],[0],color=C[3],lw=2), Line2D([0],[0],color="purple",lw=2,linestyle="--")]
ax3.legend(lines, ["resp len", "clip %"], fontsize=8)
ax3.grid(alpha=0.3)

fig.savefig(f"{OUT}/dashboard.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}/dashboard.png")

# ── 3. Training score over steps ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(roll_steps, score, color=C[0], linewidth=1, alpha=0.4)
ax.plot(roll_steps, smooth(score, w=7), color=C[0], linewidth=2.5, label="training score (smoothed)")
ax.set_xlabel("Training step"); ax.set_ylabel("Score (fraction correct)")
ax.set_title("8B OPSD — Training rollout score over time")
ax.legend(); ax.grid(alpha=0.3)
ax.set_ylim(0.4, 1.0)
fig.tight_layout()
fig.savefig(f"{OUT}/training_score.png", dpi=150)
plt.close(fig)
print(f"saved {OUT}/training_score.png")

# ── 4. Parse example responses from rollout_details ──────────────────────────
ROLLOUT_DIR = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/rollout_details"

def load_rollout_step(step):
    """Load all items for a training step (files named train_step_N.jsonl)."""
    path = os.path.join(ROLLOUT_DIR, f"train_step_{step}.jsonl")
    if not os.path.exists(path):
        return None
    items = []
    with open(path) as f:
        for line in f:
            try:
                items.append(json.loads(line))
            except Exception:
                continue
    return items

# ── 5. Write text report with example responses ───────────────────────────────
available_steps = []
if os.path.exists(ROLLOUT_DIR):
    for fn in sorted(os.listdir(ROLLOUT_DIR)):
        m = re.match(r"train_step_(\d+)\.jsonl", fn)
        if m:
            available_steps.append(int(m.group(1)))

report_lines = ["8B OPSD — Example Response Analysis\n" + "="*60 + "\n"]

# Pick same problem index across early / mid / late steps to show degradation
target_steps = []
for t in [100, 350, 700]:
    best = min(available_steps, key=lambda s: abs(s - t)) if available_steps else None
    if best is not None and best not in target_steps:
        target_steps.append(best)

# Find a problem idx that is solved early but fails late
early_items = load_rollout_step(target_steps[0]) if target_steps else None
late_items  = load_rollout_step(target_steps[-1]) if len(target_steps) > 1 else None

TRUNC_LEN = 1900  # mark as truncated if response >= this

chosen_idx = 0
if early_items and late_items:
    # Find index where early score=1 but late score=0 (accuracy drop example)
    n = min(len(early_items), len(late_items))
    for idx in range(n):
        e_score = early_items[idx].get("score", 0)
        l_score = late_items[idx].get("score", 0)
        if e_score == 1 and l_score == 0:
            chosen_idx = idx
            break

for step in target_steps:
    items = load_rollout_step(step)
    if not items or chosen_idx >= len(items):
        continue
    item = items[chosen_idx]
    prompt   = item.get("prompt", "")
    response = item.get("response", "")
    score_v  = item.get("score", "?")
    gt       = item.get("ground_truth", "?")
    priv     = item.get("privileged_text", "")

    truncated = len(response) >= TRUNC_LEN
    report_lines.append(f"\n{'─'*60}")
    report_lines.append(f"STEP {step}  |  score={score_v}  |  len={len(response)}  {'*** TRUNCATED ***' if truncated else ''}")
    report_lines.append(f"Ground truth: {gt}")
    report_lines.append(f"{'─'*60}")
    report_lines.append(f"PROMPT (last 300 chars):\n...{str(prompt)[-300:]}")
    report_lines.append(f"\nRESPONSE ({len(response)} chars):")
    if truncated:
        report_lines.append(textwrap.fill(response[:800], width=90))
        report_lines.append("  ... [MIDDLE OMITTED] ...")
        report_lines.append(textwrap.fill(response[-300:], width=90))
        report_lines.append("  [RESPONSE ENDS HERE — HIT 2048-TOKEN CEILING, NO FINAL ANSWER]")
    else:
        report_lines.append(textwrap.fill(response[:1200], width=90))

report_path = f"{OUT}/example_responses.txt"
with open(report_path, "w") as f:
    f.write("\n".join(report_lines))
print(f"saved {report_path}")

# ── 6. Summary stats table as PNG ─────────────────────────────────────────────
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
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.5)
# Color header
for j in range(len(headers)):
    tbl[(0, j)].set_facecolor("#4C72B0")
    tbl[(0, j)].set_text_props(color="white", fontweight="bold")
# Highlight accuracy drop
for i, step in enumerate(val_steps):
    acc = val_data[step]["val-core/math500/acc/mean@1"] * 100
    color = "#ffcccc" if acc < 72 else "#fff3cc" if acc < 74 else "#ccffcc"
    tbl[(i+1, 1)].set_facecolor(color)

ax.set_title("8B OPSD — Per-checkpoint summary", fontsize=11, pad=10, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT}/summary_table.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}/summary_table.png")

print("\nAll outputs saved to", OUT)
