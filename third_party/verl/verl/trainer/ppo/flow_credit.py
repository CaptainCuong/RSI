"""
FlowTracer token credit for self-distillation (OPSD).

Port of RSI/newloss.py (arXiv:2606.10646, Sec. 3.1/3.3) into the verl actor:

  1. W_ik  = attention of token k on token i (i < k), averaged over heads of the middle layers
  2. h(i)  = sum_{k>i} W_ik h(k),  h = 1 on answer tokens          (reachability of the answer)
  3. f(k)  = src(k) + sum_{i<k} f(i) W_ik h(k)/h(i), src = 1/|Q|  (question -> answer flow)
  4. tau(k)= inflow + outflow = 2 f(k)
  5. top `flow_top_ratio` response tokens by tau get weight `flow_gamma`, the rest 1

Attention maps are NOT taken from the model's attention kernel (flash-attn never
materializes them). Instead, forward pre-hooks on the mid-layer ``self_attn`` modules
capture ``hidden_states`` and the RoPE ``position_embeddings`` of the student forward
that the actor runs anyway, and rebuild softmax(QK^T) per sequence from the module's
own q/k projections. Works with remove-padding (packed) and padded inputs; no extra
forward pass.
"""

from __future__ import annotations

import sys
from typing import Optional

import torch

# ---------------------------------------------------------------------------
# Answer span (driver side, needs the tokenizer)
# ---------------------------------------------------------------------------

_BOXED = "\\boxed{"


def boxed_answer_token_mask(tokenizer, response_ids, cache: Optional[dict] = None) -> list[bool]:
    """
    Mark the response tokens overlapping the last ``\\boxed{...}`` (balanced braces).

    Offsets come from decoding each token on its own and concatenating, and the span is
    searched in that same concatenation, so the token <-> character mapping is exact
    (no re-tokenization). ``cache`` memoizes id -> string across calls.
    """
    cache = {} if cache is None else cache
    pieces = []
    for tid in response_ids:
        s = cache.get(tid)
        if s is None:
            s = tokenizer.decode([tid], skip_special_tokens=False)
            cache[tid] = s
        pieces.append(s)
    text = "".join(pieces)
    mask = [False] * len(pieces)

    start = text.rfind(_BOXED)
    if start < 0:
        return mask
    depth, end = 0, None
    for i in range(start + len(_BOXED) - 1, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        return mask

    pos = 0
    for t, s in enumerate(pieces):
        nxt = pos + len(s)
        if nxt > start and pos < end:
            mask[t] = True
        if pos >= end:
            break
        pos = nxt
    return mask


# ---------------------------------------------------------------------------
# Flow on the attention DAG (single sequence)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_flow(
    attn: torch.Tensor,
    question_mask: torch.Tensor,
    answer_mask: torch.Tensor,
    eps: float = 1e-30,
    dtype: torch.dtype = torch.float64,
):
    """
    attn: (T, T) causal attention, attn[q, k] = attention of query q on key k.
    Returns (h, f, throughput), each (T,). See newloss.py for the derivation; this
    version reuses one T x T buffer for both triangular solves.
    """
    a = answer_mask.bool()
    q = question_mask.bool()
    # M = I - W~,  W[i, k] = attn[k, i] for i < k,  answer rows zeroed (absorbing).
    M = attn.to(dtype).transpose(0, 1).triu(1).neg_()
    M[a] = 0.0
    M.diagonal().fill_(1.0)

    h = torch.linalg.solve_triangular(M, a.to(dtype).unsqueeze(1), upper=True).squeeze(1)
    reach = h > eps

    # Nodes that cannot reach the answer neither send nor receive flow.
    unreach = ~reach
    M[unreach] = 0.0
    M[:, unreach] = 0.0
    M.diagonal().fill_(1.0)

    src = q.to(dtype) / q.sum().clamp_min(1)
    rhs = torch.where(reach, src / h.clamp_min(eps), torch.zeros_like(src))
    g = torch.linalg.solve_triangular(M.mT, rhs.unsqueeze(1), upper=False).squeeze(1)
    f = torch.where(reach, g * h, torch.zeros_like(g))
    # Re-weighted out-weights of every reaching node sum to 1, so outflow == inflow.
    return h, f, 2.0 * f


def flow_credit_weights(throughput, response_mask, top_ratio=0.4, gamma_flow=1.5):
    """gamma = gamma_flow on the top `top_ratio` response tokens by throughput, else 1."""
    gamma = torch.ones(throughput.shape, dtype=torch.float32, device=throughput.device)
    idx = response_mask.bool().nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return gamma
    k = max(1, int(round(top_ratio * idx.numel())))
    top = idx[torch.topk(throughput[idx], k).indices]
    gamma[top] = gamma_flow
    return gamma


# ---------------------------------------------------------------------------
# Attention capture from the student forward (worker side)
# ---------------------------------------------------------------------------

def _find_attention_modules(model):
    mods = []
    for name, mod in model.named_modules():
        if name.endswith("self_attn") and hasattr(mod, "q_proj") and hasattr(mod, "k_proj"):
            mods.append(mod)
    return mods


class AttentionFlowCapture:
    """
    Context manager: while active, each forward of a hooked attention module adds its
    head-averaged attention map of every sequence in the micro-batch to an accumulator.

    Args:
        model: the actor module (HF causal LM, possibly FSDP-wrapped).
        attention_mask: (B, S) mask of the micro-batch that is about to be forwarded.
        packed: True if the forward uses remove-padding (inputs packed to (1, total_nnz)).
        layer_start / layer_end: indices into the list of attention modules; default
            is the middle third [L//3, 2L//3).
    """

    def __init__(self, model, attention_mask, packed, layer_start=None, layer_end=None):
        mods = _find_attention_modules(model)
        if not mods:
            raise RuntimeError("FlowTracer: no `self_attn` modules with q_proj/k_proj found in the actor.")
        L = len(mods)
        lo = L // 3 if layer_start is None or layer_start < 0 else int(layer_start)
        hi = (2 * L) // 3 if layer_end is None or layer_end < 0 else int(layer_end)
        lo, hi = max(0, lo), min(L, max(hi, lo + 1))
        self.modules = mods[lo:hi]
        self.attention_mask = attention_mask.bool()
        self.packed = packed
        self.lens = self.attention_mask.sum(-1).tolist()
        self.acc: list[Optional[torch.Tensor]] = [None] * len(self.lens)
        self.n_layers = 0
        self._handles = []

    # -- hooks ---------------------------------------------------------------
    def __enter__(self):
        for m in self.modules:
            self._handles.append(m.register_forward_pre_hook(self._hook, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False

    def _hook(self, module, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
        if hs is None or pe is None:
            raise RuntimeError("FlowTracer: attention module was called without hidden_states/position_embeddings.")
        with torch.no_grad():
            self._accumulate(module, hs.detach(), pe[0].detach(), pe[1].detach())
        self.n_layers += 1

    def _sequence_slices(self, hs, cos, sin):
        if self.packed:
            assert hs.shape[0] == 1 and hs.shape[1] >= sum(self.lens), (
                f"FlowTracer: packed hidden_states {tuple(hs.shape)} do not match {sum(self.lens)} valid tokens "
                "(ulysses sequence parallel is not supported)."
            )
            if cos.shape[0] != 1:
                raise RuntimeError("FlowTracer: unexpected RoPE shape in packed mode.")
            start = 0
            for b, n in enumerate(self.lens):
                if n > 0:
                    yield b, hs[0, start:start + n], cos[0, start:start + n], sin[0, start:start + n]
                start += n
        else:
            for b, n in enumerate(self.lens):
                if n > 0:
                    idx = self.attention_mask[b].nonzero(as_tuple=True)[0]
                    cb = cos[b] if cos.shape[0] == hs.shape[0] else cos[0]
                    sb = sin[b] if sin.shape[0] == hs.shape[0] else sin[0]
                    yield b, hs[b, idx], cb[idx], sb[idx]

    def _accumulate(self, module, hs, cos, sin):
        apply_rope = getattr(sys.modules[type(module).__module__], "apply_rotary_pos_emb", None)
        if apply_rope is None:
            raise RuntimeError(f"FlowTracer: cannot find apply_rotary_pos_emb for {type(module).__name__}.")
        head_dim = module.head_dim
        scaling = getattr(module, "scaling", head_dim**-0.5)
        q_norm = getattr(module, "q_norm", None)
        k_norm = getattr(module, "k_norm", None)

        for b, h, c, s in self._sequence_slices(hs, cos, sin):
            n = h.shape[0]
            x = h.unsqueeze(0)  # (1, n, d)
            q = module.q_proj(x)
            k = module.k_proj(x)
            n_kv = k.shape[-1] // head_dim
            q = q.view(1, n, -1, head_dim)
            if q.shape[2] == 2 * n_kv * module.num_key_value_groups:
                # gated attention (q_proj emits [query | gate] per head): keep the query half
                q = q.view(1, n, -1, 2 * head_dim)[..., :head_dim]
            q = q_norm(q) if q_norm is not None else q
            k = k.view(1, n, n_kv, head_dim)
            k = k_norm(k) if k_norm is not None else k
            q, k = apply_rope(q.transpose(1, 2), k.transpose(1, 2), c.unsqueeze(0), s.unsqueeze(0))
            q = q[0].float()  # (H, n, hd)
            k = k[0].float()  # (KV, n, hd)
            H = q.shape[0]
            G = H // n_kv

            causal = torch.ones(n, n, dtype=torch.bool, device=h.device).triu_(1)
            acc = torch.zeros(n, n, dtype=torch.float32, device=h.device)
            for kv in range(n_kv):
                scores = torch.matmul(q[kv * G:(kv + 1) * G], k[kv].transpose(0, 1)) * scaling  # (G, n, n)
                scores.masked_fill_(causal, float("-inf"))
                acc += torch.softmax(scores, dim=-1).sum(0)
                del scores
            acc /= H
            self.acc[b] = acc if self.acc[b] is None else self.acc[b].add_(acc)

    # -- gammas --------------------------------------------------------------
    @torch.no_grad()
    def compute_gammas(self, responses_len, answer_mask, response_mask, top_ratio=0.4, gamma_flow=1.5):
        """
        Args:
            responses_len: R, number of response columns.
            answer_mask: (B, R) bool, answer span in response coordinates.
            response_mask: (B, R) loss mask.
        Returns:
            gamma: (B, R) float32, metrics: dict
        """
        B, S = self.attention_mask.shape
        P = S - responses_len
        device = response_mask.device
        gamma = torch.ones(B, responses_len, dtype=torch.float32, device=device)
        n_found = n_used = 0
        reach_frac, boosted_pos = [], []
        for b in range(B):
            A = self.acc[b]
            if A is None or not bool(answer_mask[b].any()):
                continue
            n_found += 1
            p = int(self.attention_mask[b, :P].sum())
            r = int(self.attention_mask[b, P:].sum())
            if p == 0 or r == 0 or A.shape[0] != p + r:
                continue
            A = A / max(self.n_layers, 1)  # mean over hooked layers (heads already averaged)
            q_full = torch.zeros(p + r, dtype=torch.bool, device=A.device)
            q_full[:p] = True
            a_full = torch.zeros_like(q_full)
            a_full[p:] = answer_mask[b, :r].to(A.device).bool()
            h, f, tau = compute_flow(A, q_full, a_full)
            rm = response_mask[b, :r].to(A.device).bool()
            g = flow_credit_weights(tau[p:], rm, top_ratio, gamma_flow)
            gamma[b, :r] = g.to(device)
            n_used += 1
            reach_frac.append((h[p:][rm] > 0).float().mean().item() if rm.any() else 0.0)
            boosted = (g > 1).nonzero(as_tuple=True)[0]
            if boosted.numel() > 0:
                boosted_pos.append((boosted.float().mean() / max(r - 1, 1)).item())
        self.acc = [None] * len(self.acc)  # free memory
        metrics = {
            "flow/answer_found_frac": n_found / max(B, 1),
            "flow/applied_frac": n_used / max(B, 1),
            "flow/gamma_mean": (gamma * response_mask).sum().item() / max(response_mask.sum().item(), 1.0),
        }
        if reach_frac:
            metrics["flow/reach_frac"] = sum(reach_frac) / len(reach_frac)
        if boosted_pos:
            metrics["flow/boosted_rel_pos"] = sum(boosted_pos) / len(boosted_pos)
        return gamma, metrics
