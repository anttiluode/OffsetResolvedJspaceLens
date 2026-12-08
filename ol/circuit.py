"""P40 measurements on a real push: each head's exact value change at the pushed position, and attention to
the pushed position from later tokens.

The value side is exact: a later token that attends to position p receives (attention weight) x W_O,h v_h(p),
and v_h(p) is captured with and without the push. No direct-path approximation, no assumption about what the
layers between the push and the head do. The attention side needs eager attention (weights returned).
"""
import contextlib

import torch

from .model_io import parts
from . import heads as H


def use_eager(model):
    try:
        model.set_attn_implementation("eager")
    except Exception:
        model.config._attn_implementation = "eager"


@contextlib.contextmanager
def capture_v(model, layers, pos):
    """dict layer -> (B, n_kv * dh) value vectors at position pos."""
    _, lays, *_ = parts(model)
    st, hks = {}, []
    for m in layers:
        def hook(mod, i, o, m=m):
            if o.shape[1] > pos:
                x = o[:, pos]
                st[m] = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x.clone()
        hks.append(lays[m].self_attn.v_proj.register_forward_hook(hook))
    try:
        yield st
    finally:
        for h in hks:
            h.remove()


def head_writes(model, layers, dV):
    """dV: dict layer -> (B, n_kv * dh) value change. Returns (B, len(layers), n_heads, d): W_O,h dv_h."""
    _, lays, *_ = parts(model)
    Hn = model.config.num_attention_heads
    nkv = getattr(model.config, "num_key_value_heads", None) or Hn
    out = []
    for m in layers:
        v = dV[m]
        Wo = lays[m].self_attn.o_proj.weight.to(v.device, v.dtype if v.dtype == torch.float64 else torch.float32)
        v = v.to(Wo.dtype)
        dh = Wo.shape[1] // Hn
        out.append(torch.stack([v[:, (h // (Hn // nkv)) * dh:((h // (Hn // nkv)) + 1) * dh] @ Wo[:, h * dh:(h + 1) * dh].T
                                for h in range(Hn)], 1))
    return torch.stack(out, 1)


@torch.no_grad()
def run(model, X, p, layer, vecs, layers, lags=(5, 17)):
    """One pass with vecs pushed at (layer, p) (vecs=None: no push). Returns value vectors at p per layer and
    the attention from positions p+lags[0] .. p+lags[1]-1 to p, averaged over those positions: (B, layers, H)."""
    ctxm = H.push(model, layer, p, vecs) if vecs is not None else contextlib.nullcontext()
    with ctxm, capture_v(model, layers, p) as V:
        o = model(input_ids=X, use_cache=False, output_attentions=True)
    A = torch.stack([o.attentions[m][:, :, p + lags[0]:p + lags[1], p].float().mean(2) for m in layers], 1)
    return {m: V[m].clone() for m in layers}, A


def identity_ranks(W, U):
    """W (n, d) a head set's summed write for each word, U (n, d) the same words' readout directions.
    C[i, j] = cos(write_i, readout_j). Returns two per-word percentiles (fraction of the other n-1 beaten):
      registered (P40b as pre-registered): given word i's WRITE, where does its own readout rank among all readouts
                                           -> row i of C
      reverse    (descriptive only)      : given word j's READOUT, where does its own write rank among all writes
                                           -> column j of C"""
    C = torch.nn.functional.normalize(W.float(), dim=1) @ torch.nn.functional.normalize(U.float(), dim=1).T
    own = C.diag()
    n = C.shape[0]
    registered = (C < own[:, None]).sum(1).float() / (n - 1)
    reverse = (C < own[None, :]).sum(0).float() / (n - 1)
    return registered.numpy(), reverse.numpy()
