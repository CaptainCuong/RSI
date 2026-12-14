"""
Compute per-token generation entropy for 9 Qwen3 models (3 sizes × base/opsd/lmc)
across 4 decoding configs, using vLLM with top-200 logprobs per token.

Usage:
  cd /data/home/cuong/RSI
  CUDA_VISIBLE_DEVICES=3 python analysis/response_entropy.py [--n 100] [--gpu_mem 0.9]
"""
import argparse, json, os, sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from transformers import AutoTokenizer

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_8B_RUN   = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-8B/opsd/20261126.063038"
_4B_RUN   = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-4B/opsd/20261125.210718"
_06B_RUN  = "/data/home/cuong/RLCSD/outputs/math12k/Qwen3-0.6B/opsd/20261121.011742"

def _hf(run, step):
    return f"{run}/global_step_{step}/actor/huggingface"

def _lmc(run, step, alpha):
    return f"{run}/global_step_{step}/actor/huggingface_lmc/alpha-{alpha}"

# Ordered list: (display_name, path, size_group, model_type, training_step)
# model_type: "base" | "ckpt" | "opsd" (final ckpt) | "lmc"
# training_step: int for ckpt/opsd/lmc, 0 for base
MODELS = [
    # 8B — final ckpt at step 700, LMC best α=0.6
    ("8B_base",    "Qwen/Qwen3-8B",           "8B",   "base",  0),
    ("8B_s100",    _hf(_8B_RUN, 100),          "8B",   "ckpt",  100),
    ("8B_s200",    _hf(_8B_RUN, 200),          "8B",   "ckpt",  200),
    ("8B_s300",    _hf(_8B_RUN, 300),          "8B",   "ckpt",  300),
    ("8B_s400",    _hf(_8B_RUN, 400),          "8B",   "ckpt",  400),
    ("8B_s500",    _hf(_8B_RUN, 500),          "8B",   "ckpt",  500),
    ("8B_s600",    _hf(_8B_RUN, 600),          "8B",   "ckpt",  600),
    ("8B_opsd",    _hf(_8B_RUN, 700),          "8B",   "opsd",  700),
    ("8B_lmc0.6",  _lmc(_8B_RUN, 700, "0.6"), "8B",   "lmc",   700),
    # 4B — final ckpt at step 748, LMC best α=1.3
    ("4B_base",    "Qwen/Qwen3-4B",           "4B",   "base",  0),
    ("4B_s100",    _hf(_4B_RUN, 100),          "4B",   "ckpt",  100),
    ("4B_s200",    _hf(_4B_RUN, 200),          "4B",   "ckpt",  200),
    ("4B_s300",    _hf(_4B_RUN, 300),          "4B",   "ckpt",  300),
    ("4B_s400",    _hf(_4B_RUN, 400),          "4B",   "ckpt",  400),
    ("4B_s500",    _hf(_4B_RUN, 500),          "4B",   "ckpt",  500),
    ("4B_s600",    _hf(_4B_RUN, 600),          "4B",   "ckpt",  600),
    ("4B_s700",    _hf(_4B_RUN, 700),          "4B",   "ckpt",  700),
    ("4B_opsd",    _hf(_4B_RUN, 748),          "4B",   "opsd",  748),
    ("4B_lmc1.3",  _lmc(_4B_RUN, 748, "1.3"), "4B",   "lmc",   748),
    # 0.6B — final ckpt at step 748, LMC best α=0.6
    ("0.6B_base",   "Qwen/Qwen3-0.6B",          "0.6B", "base",  0),
    ("0.6B_s100",   _hf(_06B_RUN, 100),          "0.6B", "ckpt",  100),
    ("0.6B_s200",   _hf(_06B_RUN, 200),          "0.6B", "ckpt",  200),
    ("0.6B_s300",   _hf(_06B_RUN, 300),          "0.6B", "ckpt",  300),
    ("0.6B_s400",   _hf(_06B_RUN, 400),          "0.6B", "ckpt",  400),
    ("0.6B_s500",   _hf(_06B_RUN, 500),          "0.6B", "ckpt",  500),
    ("0.6B_s600",   _hf(_06B_RUN, 600),          "0.6B", "ckpt",  600),
    ("0.6B_s700",   _hf(_06B_RUN, 700),          "0.6B", "ckpt",  700),
    ("0.6B_opsd",   _hf(_06B_RUN, 748),          "0.6B", "opsd",  748),
    ("0.6B_lmc0.6", _lmc(_06B_RUN, 748, "0.6"), "0.6B", "lmc",   748),
]

# (name, temperature, top_p, n_samples)
DECODING_CONFIGS = [
    ("greedy",    0.0, 1.0, 1),
    ("t0.6_p0.9", 0.6, 0.9, 8),
    ("t0.7_p0.9", 0.7, 0.9, 8),
    ("t1.0_p0.9", 1.0, 0.9, 1),
]

DATA_PATH  = "eval/data/math/test.jsonl"
OUT_DIR    = "outputs/entropy"
MAX_NEW    = 1024
LOGPROBS_K = 200

SYSTEM_PROMPT = "You are a helpful assistant."
QUESTION_FMT  = "{question}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."

TYPE_COLORS  = {"base": "#4C72B0", "ckpt": "#888888", "opsd": "#DD8452", "lmc": "#55A868"}
SIZE_MARKERS = {"8B": "o", "4B": "s", "0.6B": "^"}


def build_prompt(tokenizer, problem):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": QUESTION_FMT.format(question=problem)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )


def entropy_from_step_logprobs(step_lp_dict):
    logp = np.array([lp.logprob for lp in step_lp_dict.values()], dtype=np.float64)
    p    = np.exp(logp)
    return float(-(p * logp).sum())


def run_model(name, model_path, problems, args):
    from vllm import LLM, SamplingParams

    print(f"\n{'='*65}")
    print(f"  {name}  |  {model_path}")
    print(f"{'='*65}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts   = [build_prompt(tokenizer, p) for p in problems]

    available_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        tensor_parallel_size=len(available_gpus),
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        max_logprobs=LOGPROBS_K,
        seed=0,
    )

    result = {"model": name, "path": model_path, "n_problems": len(problems), "decoding": {}}

    for cfg_name, temp, top_p, n_samples in DECODING_CONFIGS:
        print(f"\n  Config: {cfg_name}  (temp={temp}, top_p={top_p}, n={n_samples})")
        sp = SamplingParams(
            temperature=temp,
            top_p=top_p if temp > 0.0 else 1.0,
            max_tokens=MAX_NEW,
            n=n_samples,
            logprobs=LOGPROBS_K,
            seed=0,
        )
        completions = llm.generate(prompts, sp)

        all_entropies, per_problem_means, resp_lens = [], [], []
        for comp in completions:
            prob_H = []
            for output in comp.outputs:
                token_H = [entropy_from_step_logprobs(s) for s in (output.logprobs or [])]
                all_entropies.extend(token_H)
                prob_H.extend(token_H)
                resp_lens.append(len(token_H))
            per_problem_means.append(float(np.mean(prob_H)) if prob_H else 0.0)

        all_H = np.array(all_entropies)
        result["decoding"][cfg_name] = {
            "temperature":      temp,
            "top_p":            top_p,
            "n_samples":        n_samples,
            "mean_entropy":     float(np.mean(all_H)),
            "std_entropy":      float(np.std(all_H)),
            "median_entropy":   float(np.median(all_H)),
            "mean_resp_length": float(np.mean(resp_lens)),
            "per_problem_mean": per_problem_means,
            "per_problem_std":  float(np.std(per_problem_means)),
        }
        print(f"    >> mean_H={np.mean(all_H):.4f}  std={np.std(all_H):.4f}  "
              f"median={np.median(all_H):.4f}  mean_len={np.mean(resp_lens):.0f}")

    del llm
    torch.cuda.empty_cache()
    return result


def plot_group(results_by_size, cfg_names, out_dir):
    """One figure per size group: bar chart of mean entropy across configs."""
    for size, results in results_by_size.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Qwen3-{size}: Response Entropy per Decoding Config", fontsize=12, fontweight="bold")

        x     = np.arange(len(cfg_names))
        width = 0.25
        ax    = axes[0]
        for i, r in enumerate(results):
            mtype  = r["mtype"]
            means  = [r["decoding"][c]["mean_entropy"] for c in cfg_names]
            stds   = [r["decoding"][c]["std_entropy"]  for c in cfg_names]
            offset = (i - 1) * width
            ax.bar(x + offset, means, width, label=r["model"],
                   color=TYPE_COLORS[mtype], alpha=0.85)
            ax.errorbar(x + offset, means, yerr=stds, fmt="none",
                        color="black", capsize=3, linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(cfg_names, fontsize=9)
        ax.set_ylabel("Mean per-token entropy (nats)")
        ax.set_title("Mean ± std (token-level)")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        for r in results:
            means = [r["decoding"][c]["mean_entropy"] for c in cfg_names]
            stds  = [r["decoding"][c]["std_entropy"]  for c in cfg_names]
            col   = TYPE_COLORS[r["mtype"]]
            ax.plot(range(len(cfg_names)), means, "o-", color=col,
                    linewidth=2, markersize=6, label=r["model"])
            ax.fill_between(range(len(cfg_names)),
                            [m - s for m, s in zip(means, stds)],
                            [m + s for m, s in zip(means, stds)],
                            color=col, alpha=0.15)
        ax.set_xticks(range(len(cfg_names))); ax.set_xticklabels(cfg_names, fontsize=9)
        ax.set_ylabel("Mean entropy (nats)")
        ax.set_title("Entropy vs decoding config (mean ± std)")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

        plt.tight_layout()
        path = f"{out_dir}/entropy_{size}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


def plot_summary(all_results, cfg_names, out_dir):
    """Summary: entropy vs model size for each config and model type."""
    sizes  = ["0.6B", "4B", "8B"]
    mtypes = ["base", "opsd", "lmc"]
    x      = np.arange(len(sizes))
    width  = 0.25

    fig, axes = plt.subplots(1, len(cfg_names), figsize=(5 * len(cfg_names), 5), sharey=True)
    fig.suptitle("Entropy vs Model Size (base / opsd / lmc)", fontsize=12, fontweight="bold")

    # build lookup: (size, mtype) → result
    lookup = {(r["size"], r["mtype"]): r for r in all_results}

    for ax, cfg in zip(axes, cfg_names):
        for i, mtype in enumerate(mtypes):
            means = [lookup.get((s, mtype), {}).get("decoding", {}).get(cfg, {}).get("mean_entropy", np.nan)
                     for s in sizes]
            stds  = [lookup.get((s, mtype), {}).get("decoding", {}).get(cfg, {}).get("std_entropy",  np.nan)
                     for s in sizes]
            offset = (i - 1) * width
            ax.bar(x + offset, means, width, label=mtype,
                   color=TYPE_COLORS[mtype], alpha=0.85)
            ax.errorbar(x + offset, means, yerr=stds, fmt="none",
                        color="black", capsize=3, linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(sizes)
        ax.set_title(cfg, fontsize=10)
        ax.set_xlabel("Model size")
        ax.grid(axis="y", alpha=0.3)
        if ax is axes[0]:
            ax.set_ylabel("Mean per-token entropy (nats)")
            ax.legend(fontsize=9)

    plt.tight_layout()
    path = f"{out_dir}/entropy_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_training_curve(all_results, cfg_names, out_dir):
    """Entropy vs training step per model size, one panel per decoding config."""
    sizes = ["0.6B", "4B", "8B"]
    size_colors = {"0.6B": "#9467BD", "4B": "#2CA02C", "8B": "#1F77B4"}

    fig, axes = plt.subplots(len(sizes), len(cfg_names),
                             figsize=(4.5 * len(cfg_names), 4 * len(sizes)),
                             sharex=False, sharey="row")
    fig.suptitle("Entropy vs Training Step (base → ckpts → opsd → lmc)",
                 fontsize=13, fontweight="bold")

    for row, size in enumerate(sizes):
        # collect sorted ckpt/opsd entries for this size
        ckpts = sorted(
            [r for r in all_results if r["size"] == size and r["mtype"] in ("ckpt", "opsd")],
            key=lambda r: r["step"],
        )
        base_r = next((r for r in all_results if r["size"] == size and r["mtype"] == "base"), None)
        lmc_r  = next((r for r in all_results if r["size"] == size and r["mtype"] == "lmc"),  None)

        for col, cfg in enumerate(cfg_names):
            ax  = axes[row][col]
            col_color = size_colors[size]

            if ckpts:
                steps = [r["step"] for r in ckpts]
                means = [r["decoding"][cfg]["mean_entropy"] for r in ckpts]
                stds  = [r["decoding"][cfg]["std_entropy"]  for r in ckpts]
                ax.plot(steps, means, "o-", color=col_color, linewidth=2, markersize=5, label="ckpts")
                ax.fill_between(steps,
                                [m - s for m, s in zip(means, stds)],
                                [m + s for m, s in zip(means, stds)],
                                color=col_color, alpha=0.15)

            if base_r:
                bH = base_r["decoding"][cfg]["mean_entropy"]
                ax.axhline(bH, color=TYPE_COLORS["base"], linestyle="--", linewidth=1.5, label="base")

            if lmc_r:
                lH = lmc_r["decoding"][cfg]["mean_entropy"]
                ax.axhline(lH, color=TYPE_COLORS["lmc"], linestyle=":", linewidth=1.5, label="lmc")

            if col == 0:
                ax.set_ylabel(f"{size}\nMean entropy (nats)", fontsize=9)
            if row == 0:
                ax.set_title(cfg, fontsize=10)
            if row == len(sizes) - 1:
                ax.set_xlabel("Training step")
            ax.grid(alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    plt.tight_layout()
    path = f"{out_dir}/entropy_training_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    import subprocess

    parser = argparse.ArgumentParser()
    parser.add_argument("--n",             type=int,   default=100)
    parser.add_argument("--gpu_mem",       type=float, default=0.9)
    parser.add_argument("--max_model_len", type=int,   default=4096)
    # Internal: run a single model by index and exit (called as subprocess)
    parser.add_argument("--_model_idx",    type=int,   default=-1)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    problems = []
    with open(DATA_PATH) as f:
        for line in f:
            problems.append(json.loads(line)["problem"])
            if len(problems) == args.n:
                break

    # ── Single-model mode (subprocess) ───────────────────────────────────
    if args._model_idx >= 0:
        name, model_path, size, mtype, step = MODELS[args._model_idx]
        out_file = f"{OUT_DIR}/{name}_entropy.json"
        r = run_model(name, model_path, problems, args)
        with open(out_file, "w") as f:
            json.dump(r, f, indent=2)
        print(f"  Saved {out_file}")
        return

    # ── Orchestrator: spawn one subprocess per model ──────────────────────
    print(f"Loaded {len(problems)} problems")
    print(f"Configs: " + ", ".join(f"{c[0]}(n={c[3]})" for c in DECODING_CONFIGS))
    print(f"Models ({len(MODELS)}): " + ", ".join(m[0] for m in MODELS))

    cfg_names   = [c[0] for c in DECODING_CONFIGS]
    all_results = []
    python      = sys.executable
    script      = os.path.abspath(__file__)

    for idx, (name, model_path, size, mtype, step) in enumerate(MODELS):
        out_file = f"{OUT_DIR}/{name}_entropy.json"
        if os.path.exists(out_file):
            print(f"\n  Skipping {name} (already done)")
        else:
            print(f"\n  Launching subprocess for {name} ...")
            env = os.environ.copy()
            ret = subprocess.run(
                [python, script,
                 "--n",             str(args.n),
                 "--gpu_mem",       str(args.gpu_mem),
                 "--max_model_len", str(args.max_model_len),
                 "--_model_idx",    str(idx)],
                env=env,
            )
            if ret.returncode != 0:
                print(f"  ERROR: {name} failed (rc={ret.returncode}), skipping.")
                continue

        with open(out_file) as f:
            r = json.load(f)
        r["size"]  = size
        r["mtype"] = mtype
        r["step"]  = step
        all_results.append(r)

    # Print summary table
    print(f"\n{'='*75}")
    print(f"SUMMARY — mean entropy (n={args.n} problems)")
    print(f"{'='*75}")
    print(f"{'Model':<15}" + "".join(f" {c:>12}" for c in cfg_names))
    print("-" * (15 + 13 * len(cfg_names)))
    for r in all_results:
        row = f"{r['model']:<15}"
        for c in cfg_names:
            row += f" {r['decoding'][c]['mean_entropy']:>12.4f}"
        print(row)

    with open(f"{OUT_DIR}/summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Plots
    results_by_size = {}
    for r in all_results:
        results_by_size.setdefault(r["size"], []).append(r)

    plot_group(results_by_size, cfg_names, OUT_DIR)
    plot_summary(all_results, cfg_names, OUT_DIR)
    plot_training_curve(all_results, cfg_names, OUT_DIR)
    print(f"\nAll results saved to {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
