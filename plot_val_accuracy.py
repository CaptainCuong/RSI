import re
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

LOGS = {
    "Qwen3-0.6B": "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742/train_log.txt",
    "Qwen3-4B":   "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-4B/opsd/20261125.210718/train_log.txt",
    "Qwen3-8B":   "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/train_log.txt",
}

colors = {"Qwen3-0.6B": "#4C72B0", "Qwen3-4B": "#DD8452", "Qwen3-8B": "#55A868"}


def parse_val_accuracy(path):
    steps, accs = [], []
    with open(path) as f:
        for line in f:
            m = re.search(r"val-core/math500/acc/mean@1:([\d.]+).*training/global_step:(\d+)", line)
            if m:
                accs.append(float(m.group(1)))
                steps.append(int(m.group(2)))
    return steps, accs


# --- Plot 1: all models overlaid ---
fig, ax = plt.subplots(figsize=(9, 5))
for name, path in LOGS.items():
    steps, accs = parse_val_accuracy(path)
    pct = [a * 100 for a in accs]
    ax.plot(steps, pct, label=name, color=colors[name], linewidth=1.8, marker="o", markersize=3)
    if steps:
        ax.annotate(f"{pct[-1]:.1f}%", xy=(steps[-1], pct[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    color=colors[name], fontsize=8, va="center")

ax.set_xlabel("Training step")
ax.set_ylabel("MATH500 accuracy (%)")
ax.set_title("OPSD validation accuracy on MATH500 — all models")
ax.legend()
ax.grid(True, alpha=0.3)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
plt.tight_layout()
plt.savefig("img/opsd_val_accuracy_all.png", dpi=150)
plt.close()
print("saved img/opsd_val_accuracy_all.png")

# --- Plot 2: separate subplots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
for ax, (name, path) in zip(axes, LOGS.items()):
    steps, accs = parse_val_accuracy(path)
    pct = [a * 100 for a in accs]
    ax.plot(steps, pct, color=colors[name], linewidth=1.8, marker="o", markersize=3)
    if steps:
        ax.axhline(pct[0], color="gray", linestyle="--", linewidth=0.8, alpha=0.6, label=f"start {pct[0]:.1f}%")
        ax.axhline(max(pct), color=colors[name], linestyle=":", linewidth=0.8, alpha=0.6, label=f"best {max(pct):.1f}%")
        ax.legend(fontsize=7)
    ax.set_title(name)
    ax.set_xlabel("Step")
    ax.set_ylabel("MATH500 acc (%)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.grid(True, alpha=0.3)

fig.suptitle("OPSD validation accuracy on MATH500", fontsize=13)
plt.tight_layout()
plt.savefig("img/opsd_val_accuracy_subplots.png", dpi=150)
plt.close()
print("saved img/opsd_val_accuracy_subplots.png")
