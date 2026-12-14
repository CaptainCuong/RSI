"""Compare OPSD vs OPSD-Flow 0.6B eval results across checkpoints."""
import json
import glob
import sys

RSI = "/data/home/cuong/RSI"
OPSD_DIR = f"{RSI}/outputs/eval/opsd_0.6b"
FLOW_DIR = f"{RSI}/outputs/eval/opsd_flow_0.6b"
DATASETS = ["math", "aime", "amc"]
KS = [8]


def load(base_dir):
    results = {}
    for f in glob.glob(f"{base_dir}/global_step_*/actor/huggingface/metrics_test_t0.7_n8.json"):
        step = int(f.split("global_step_")[1].split("/")[0])
        results[step] = json.load(open(f))
    return results


def fmt(d, name, k):
    v = d.get(name, {}).get(f"pass@{k}")
    return f"{v:.3f}" if v is not None else "  -  "


opsd = load(OPSD_DIR)
flow = load(FLOW_DIR)
steps = sorted(set(opsd) | set(flow))

col_w = 7
header_parts = [f"{'step':>6}"]
for ds in DATASETS:
    for label in [f"{ds}@1", f"{ds}@8"]:
        header_parts.append(f"{'opsd_'+label:>{col_w+1}}  {'flow_'+label:>{col_w}}")
print("  ".join(header_parts))
print("-" * (6 + (col_w * 2 + 4) * len(DATASETS) * 2 + 2 * len(DATASETS) * 2))

def fmt1(d, name):
    # pass@1 == avg@n (always computed)
    v = d.get(name, {}).get("avg@8")
    return f"{v:.3f}" if v is not None else "  -  "

for step in steps:
    od = opsd.get(step, {})
    fd = flow.get(step, {})
    row = [f"{step:>6}"]
    for ds in DATASETS:
        row.append(f"{fmt1(od, ds):>{col_w+1}}  {fmt1(fd, ds):>{col_w}}")
        row.append(f"{fmt(od, ds, 8):>{col_w+1}}  {fmt(fd, ds, 8):>{col_w}}")
    print("  ".join(row))
