import re
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

LOGS = {
    "Qwen3-0.6B": "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742/train_log.txt",
    "Qwen3-4B":   "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-4B/opsd/20261125.210718/train_log.txt",
    "Qwen3-8B":   "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038/train_log.txt",
}

def parse_log(path):
    steps, losses = [], []
    with open(path) as f:
        for line in f:
            s = re.search(r"training/global_step:(\d+)", line)
            l = re.search(r"distill_loss:(-?[\d.eE+\-]+)", line)
            if s and l:
                steps.append(int(s.group(1)))
                losses.append(float(l.group(1)))
    return steps, losses

colors = {"Qwen3-0.6B": "#4C72B0", "Qwen3-4B": "#DD8452", "Qwen3-8B": "#55A868"}

# --- Plot 1: all models on one chart ---
fig, ax = plt.subplots(figsize=(9, 5))
for name, path in LOGS.items():
    steps, losses = parse_log(path)
    ax.plot(steps, losses, label=name, color=colors[name], linewidth=1.8)

ax.set_xlabel("Training step")
ax.set_ylabel("Distill loss")
ax.set_title("OPSD training loss — all models")
ax.legend()
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}"))
plt.tight_layout()
plt.savefig("img/opsd_training_loss_all.png", dpi=150)
plt.close()
print("saved img/opsd_training_loss_all.png")

# --- Plot 2: separate subplots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
for ax, (name, path) in zip(axes, LOGS.items()):
    steps, losses = parse_log(path)
    ax.plot(steps, losses, color=colors[name], linewidth=1.8)
    ax.set_title(name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Distill loss")
    ax.grid(True, alpha=0.3)

fig.suptitle("OPSD training loss", fontsize=13)
plt.tight_layout()
plt.savefig("img/opsd_training_loss_subplots.png", dpi=150)
plt.close()
print("saved img/opsd_training_loss_subplots.png")
