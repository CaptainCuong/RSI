"""
Which tokens are high- and low-entropy in a model's own answers?

For each model, greedy-decode answers to MATH500 problems (vLLM), then re-score every answer with a
Hugging Face forward pass and compute the *full-vocabulary* entropy of the model's next-token
distribution at each response position:

    H_t = logsumexp(z_t) - sum_v softmax(z_t)_v * z_t,v      (logits at temperature 1, fp32)

This is the same quantity that entropy-based token selection ranks during OPSD training
(verl.utils.torch_functional.entropy_from_logits), not the top-k estimate of analysis/response_entropy.py.

Stages (each model's `gen` + `score` can run in its own process / GPU; `report` merges them):

  # 1) answers + per-token entropy for one model
  CUDA_VISIBLE_DEVICES=0 python analysis/token_entropy_keywords.py run \
      --name base --model Qwen/Qwen3-0.6B --out outputs/token_entropy
  # 2) keyword tables + example answers for all models found in --out
  python analysis/token_entropy_keywords.py report --out outputs/token_entropy

Prompt: by default the student prompt of the RSI OPSD runs (problem text only, thinking disabled),
so the entropies are those the selection saw in training. Use --prompt boxed for the evaluation prompt
with the \\boxed{} instruction.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(THIS_DIR)
DATA_PATH = os.path.join(REPO, "eval/data/math/test.jsonl")

PROMPTS = {
    "train": "{problem}",
    "boxed": "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
}


# ---------------------------------------------------------------- generation + scoring
def load_problems(n, seed):
    rows = [json.loads(l) for l in open(DATA_PATH)]
    if n and n < len(rows):
        import random
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


def build_prompt(tok, problem, kind):
    msgs = [{"role": "user", "content": PROMPTS[kind].format(problem=problem)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def generate(args, rows, tok):
    from vllm import LLM, SamplingParams
    prompts = [build_prompt(tok, r["problem"], args.prompt) for r in rows]
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_new + 1024, seed=0, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new, seed=0)
    outs = llm.generate(prompts, sp)
    res = []
    for r, p, o in zip(rows, prompts, outs):
        c = o.outputs[0]
        res.append(dict(unique_id=r["unique_id"], prompt=p, response_ids=list(c.token_ids),
                        response=c.text, finish_reason=c.finish_reason))
    del llm
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()
    return res


def score(args, gens, tok):
    """Full-vocabulary entropy of the model at every response position, teacher-forced on its own answer."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    for g in gens:
        p_ids = tok(g["prompt"], add_special_tokens=False)["input_ids"]
        r_ids = g["response_ids"]
        if not r_ids:
            g["entropy"] = []; g["top1_prob"] = []; continue
        ids = torch.tensor([p_ids + r_ids], device="cuda")
        with torch.no_grad():
            logits = model(ids).logits[0, len(p_ids) - 1: len(p_ids) - 1 + len(r_ids)].float()
            lse = torch.logsumexp(logits, -1)
            prob = torch.softmax(logits, -1)
            ent = lse - (prob * logits).sum(-1)
            p_tok = prob.gather(1, torch.tensor(r_ids, device="cuda")[:, None])[:, 0]
        g["entropy"] = [round(x, 5) for x in ent.tolist()]
        g["token_prob"] = [round(x, 5) for x in p_tok.tolist()]
    return gens


def grade(gens, rows):
    sys.path.insert(0, os.path.join(REPO, "gen_data"))
    from utils import extract_answer, check_is_correct
    gold = {r["unique_id"]: r["answer"] for r in rows}
    for g in gens:
        pred = extract_answer(g["response"])
        try:
            g["correct"] = bool(check_is_correct(pred, gold[g["unique_id"]]))
        except Exception:
            g["correct"] = False
        g["pred"] = pred


def cmd_run(args):
    from transformers import AutoTokenizer
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.name}.jsonl")
    rows = load_problems(args.n, args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    gens = generate(args, rows, tok)
    gens = score(args, gens, tok)
    grade(gens, rows)
    with open(path, "w") as f:
        for g in gens:
            g["tokens"] = [tok.decode([i]) for i in g["response_ids"]]
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    acc = sum(g["correct"] for g in gens) / len(gens)
    ment = sum(sum(g["entropy"]) for g in gens) / max(1, sum(len(g["entropy"]) for g in gens))
    meta = dict(name=args.name, model=args.model, prompt=args.prompt, n=len(gens), accuracy=acc,
                mean_entropy=ment, mean_len=sum(len(g["response_ids"]) for g in gens) / len(gens))
    json.dump(meta, open(os.path.join(args.out, f"{args.name}.meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- report
CATEGORIES = [
    # order matters: first match wins
    ("whitespace/newline", re.compile(r"^\s*$")),
    ("number", re.compile(r"^\s*[\d.,]+\s*$")),
    ("markdown/format", re.compile(r"^\s*(#+|\*+|-{2,}|`+|>+)[\s:]*$")),
    ("math operator/symbol", re.compile(r"^\s*([=+\-*/^<>()\[\]{}|!]|\\[a-zA-Z]+|\$+|\\\(|\\\)|\\\[|\\\])+\s*$")),
    ("punctuation", re.compile(r"^\s*[.,:;?'\"`]+\s*$")),
    ("connective/discourse", re.compile(
        r"^\s*(so|then|therefore|thus|hence|now|next|first|second|finally|but|however|since|because|wait|"
        r"let|we|let's|note|recall|also|and|or|which|this|that|if|to|of|the|a|an|is|are|be|for|in|on|by|with|as|"
        r"it|step|answer|solution|final)\s*$", re.I)),
    ("word", re.compile(r"^\s*[A-Za-z]+\s*$")),
]


def category(tok):
    for name, rx in CATEGORIES:
        if rx.match(tok):
            return name
    return "other"


def norm(tok):
    t = tok.replace("\n", "\\n")
    return t.strip() if t.strip() else repr(tok)


def load_model_records(out):
    models = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".jsonl"):
            name = f[:-6]
            models[name] = {json.loads(l)["unique_id"]: json.loads(l) for l in open(os.path.join(out, f))}
    return models


def keyword_tables(gens, min_count, top_frac, k):
    pos = []  # (entropy, token, category)
    for g in gens:
        for t, h in zip(g["tokens"], g["entropy"]):
            pos.append((h, t))
    if not pos:
        return {}
    hs = sorted(h for h, _ in pos)
    hi_thr = hs[int((1 - top_frac) * (len(hs) - 1))]
    lo_thr = hs[int(top_frac * (len(hs) - 1))]
    stats = defaultdict(lambda: [0, 0.0, 0, 0])  # count, sum H, n in top decile, n in bottom decile
    cat = defaultdict(lambda: [0, 0.0, 0, 0])
    for h, t in pos:
        key = norm(t)
        for d, kk in ((stats, key), (cat, category(t))):
            s = d[kk]; s[0] += 1; s[1] += h; s[2] += h >= hi_thr; s[3] += h <= lo_thr
    n_hi = sum(s[2] for s in stats.values()); n_lo = sum(s[3] for s in stats.values())
    rows = [dict(token=key, count=s[0], mean_H=s[1] / s[0], share_of_top=s[2] / max(1, n_hi),
                 frac_in_top=s[2] / s[0], frac_in_bottom=s[3] / s[0])
            for key, s in stats.items() if s[0] >= min_count]
    by_mean = sorted(rows, key=lambda r: -r["mean_H"])
    top_mass = sorted(rows, key=lambda r: -r["share_of_top"])
    cats = sorted([dict(category=c, count=s[0], share_tokens=s[0] / len(pos), mean_H=s[1] / s[0],
                        share_of_top=s[2] / max(1, n_hi), share_of_bottom=s[3] / max(1, n_lo))
                   for c, s in cat.items()], key=lambda r: -r["share_of_top"])
    return dict(n_tokens=len(pos), mean_H=sum(hs) / len(hs), median_H=hs[len(hs) // 2],
                top_threshold=hi_thr, bottom_threshold=lo_thr,
                highest_mean=by_mean[:k], lowest_mean=by_mean[::-1][:k], most_in_top=top_mass[:k],
                categories=cats)


def highlight_md(g, frac):
    """Answer text with the top-`frac` entropy tokens in **bold [H]** and bottom ones untouched; top list."""
    hs = g["entropy"]
    if not hs:
        return "", []
    order = sorted(range(len(hs)), key=lambda i: -hs[i])
    k = max(1, int(round(frac * len(hs))))
    top = set(order[:k])
    parts = []
    for i, t in enumerate(g["tokens"]):
        parts.append(f"⟦{t}|{hs[i]:.2f}⟧" if i in top else t)
    tops = [(g["tokens"][i], hs[i]) for i in order[:15]]
    return "".join(parts), tops


def pick_examples(models, n_ex):
    """Problems answered by all models; prefer ones where correctness differs between models, then short ones."""
    names = list(models)
    common = set.intersection(*[set(m) for m in models.values()])
    def key(uid):
        corr = [models[n][uid]["correct"] for n in names]
        length = max(len(models[n][uid]["response_ids"]) for n in names)
        return (len(set(corr)) == 1, length)
    picks = sorted(common, key=key)
    # one disagreement case first, then all-correct short cases
    out, seen_all_correct = [], 0
    for uid in picks:
        corr = [models[n][uid]["correct"] for n in names]
        length = max(len(models[n][uid]["response_ids"]) for n in names)
        if length > 450:
            continue
        if len(set(corr)) > 1 and len([o for o in out if o[1] == "disagree"]) < (n_ex + 1) // 2:
            out.append((uid, "disagree"))
        elif all(corr) and seen_all_correct < n_ex // 2:
            out.append((uid, "all-correct")); seen_all_correct += 1
        if len(out) >= n_ex:
            break
    return out


def cmd_report(args):
    models = load_model_records(args.out)
    order = [n for n in args.order.split(",") if n in models] + [n for n in models if n not in args.order.split(",")]
    models = {n: models[n] for n in order}
    report = {}
    lines = ["# Top- and bottom-entropy tokens in each model's own greedy answers", "",
             f"Full-vocabulary student entropy (nats) at each response position, teacher-forced on the model's own answer. "
             f"Top/bottom = top/bottom {int(args.top_frac*100)}% of all response positions of that model. "
             f"Per-token rows require >= {args.min_count} occurrences.", ""]
    for name, recs in models.items():
        gens = list(recs.values())
        meta = json.load(open(os.path.join(args.out, f"{name}.meta.json")))
        t = keyword_tables(gens, args.min_count, args.top_frac, args.k)
        report[name] = dict(meta=meta, **t)
        lines += [f"## {name}  (`{meta['model']}`)", "",
                  f"accuracy {meta['accuracy']:.3f} | mean length {meta['mean_len']:.0f} tokens | "
                  f"mean H {t['mean_H']:.3f} | median H {t['median_H']:.4f} | "
                  f"top-{int(args.top_frac*100)}% threshold {t['top_threshold']:.3f} | "
                  f"bottom-{int(args.top_frac*100)}% threshold {t['bottom_threshold']:.5f}", "",
                  "| category | share of tokens | mean H | share of top | share of bottom |", "|---|---|---|---|---|"]
        for c in t["categories"]:
            lines.append(f"| {c['category']} | {c['share_tokens']:.3f} | {c['mean_H']:.3f} | {c['share_of_top']:.3f} | {c['share_of_bottom']:.3f} |")
        lines += ["", "**Tokens contributing most to the top-entropy positions** (share of all top positions; mean H; fraction of this token's occurrences that are in the top):", "",
                  "| token | count | share of top | mean H | frac in top |", "|---|---|---|---|---|"]
        for r in t["most_in_top"]:
            lines.append(f"| `{r['token']}` | {r['count']} | {r['share_of_top']:.3f} | {r['mean_H']:.3f} | {r['frac_in_top']:.2f} |")
        lines += ["", "**Highest mean-entropy tokens:** " + ", ".join(f"`{r['token']}` ({r['mean_H']:.2f}, n={r['count']})" for r in t["highest_mean"]), "",
                  "**Lowest mean-entropy tokens:** " + ", ".join(f"`{r['token']}` ({r['mean_H']:.4f}, n={r['count']})" for r in t["lowest_mean"]), ""]
    # cross-model comparison on common tokens
    names = list(models)
    lines += ["## Same token across models (mean H)", "", "| token | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    common_tok = None
    per = {}
    for n in names:
        per[n] = {r["token"]: r for r in keyword_tables(list(models[n].values()), args.min_count, args.top_frac, 10**9)["highest_mean"]}
        common_tok = set(per[n]) if common_tok is None else common_tok & set(per[n])
    base = names[0]
    for tk in sorted(common_tok, key=lambda x: -per[base][x]["mean_H"])[: args.k]:
        lines.append(f"| `{tk}` | " + " | ".join(f"{per[n][tk]['mean_H']:.3f}" for n in names) + " |")
    # example answers
    lines += ["", "## Example answers", "",
              f"Tokens in the top {int(args.ex_frac*100)}% of entropy within the answer are shown as ⟦token|H⟧.", ""]
    examples = []
    for uid, kind in pick_examples(models, args.n_examples):
        lines += [f"### {uid}  ({kind})", ""]
        any_rec = next(iter(models.values()))[uid]
        prob = [json.loads(l) for l in open(DATA_PATH) if json.loads(l)["unique_id"] == uid][0]
        lines += [f"**Problem.** {prob['problem']}", "", f"**Reference answer.** {prob['answer']}", ""]
        ex = dict(unique_id=uid, kind=kind, problem=prob["problem"], answer=prob["answer"], models={})
        for n in names:
            g = models[n][uid]
            txt, tops = highlight_md(g, args.ex_frac)
            low = sorted(zip(g["tokens"], g["entropy"]), key=lambda x: x[1])[:10]
            lines += [f"**{n}** — {'correct' if g['correct'] else 'wrong'} (pred `{g['pred']}`), {len(g['entropy'])} tokens, mean H {sum(g['entropy'])/max(1,len(g['entropy'])):.3f}", "",
                      "```", txt, "```", "",
                      "top tokens: " + ", ".join(f"`{norm(t)}` {h:.2f}" for t, h in tops), "",
                      "bottom tokens: " + ", ".join(f"`{norm(t)}` {h:.5f}" for t, h in low), ""]
            ex["models"][n] = dict(correct=g["correct"], pred=g["pred"], tokens=g["tokens"], entropy=g["entropy"])
        examples.append(ex)
    json.dump(dict(report=report, examples=examples), open(os.path.join(args.out, "report.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:200]))
    print(f"\nwrote {args.out}/report.md and report.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", default="outputs/token_entropy")
    r.add_argument("--n", type=int, default=500, help="number of MATH500 problems (0 = all)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--prompt", choices=list(PROMPTS), default="train")
    r.add_argument("--max_new", type=int, default=2048)
    r.add_argument("--gpu_mem", type=float, default=0.6)
    p = sub.add_parser("report")
    p.add_argument("--out", default="outputs/token_entropy")
    p.add_argument("--order", default="base,highent,lowent")
    p.add_argument("--min_count", type=int, default=30)
    p.add_argument("--top_frac", type=float, default=0.1)
    p.add_argument("--k", type=int, default=25)
    p.add_argument("--n_examples", type=int, default=4)
    p.add_argument("--ex_frac", type=float, default=0.1)
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
