import json
import matplotlib.pyplot as plt
import numpy as np

log_path = "/helios-storage/helios4-data/cuong/model/RSI/Qwen3-0.6B_math12k_prompt_simple_correct/trainer_state.json"
d = json.load(open(log_path))

steps, losses = [], []
for entry in d["log_history"]:
    if "loss" in entry and "step" in entry:
        steps.append(entry["step"])
        losses.append(entry["loss"])

steps = np.array(steps)
losses = np.array(losses)

# Sparse: sample every N steps, then smooth with rolling mean
STRIDE = 50
WINDOW = 20

idx = np.arange(0, len(steps), STRIDE)
s = steps[idx]
l = losses[idx]

# Rolling mean for smoothing
def rolling_mean(arr, w):
    out = np.convolve(arr, np.ones(w)/w, mode='valid')
    pad = np.full(w - 1, np.nan)
    return np.concatenate([pad, out])

l_smooth = rolling_mean(l, WINDOW)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(s, l, color="#4C72B0", alpha=0.25, linewidth=0.6, label="raw (1-in-50)")
ax.plot(s, l_smooth, color="#4C72B0", linewidth=2.0, label=f"smoothed (window={WINDOW})")

ax.set_xlabel("Training step")
ax.set_ylabel("Loss")
ax.set_title("Qwen3-0.6B SFT — training loss (sparse view)")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig("img/normal_sft/training_loss_sparse.png", dpi=150)
plt.close()
print("saved img/normal_sft/training_loss_sparse.png")
