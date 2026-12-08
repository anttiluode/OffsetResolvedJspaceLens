"""Pushes, attention-head capture / restore / swap, attribution and offset profiles.

A head's contribution is its slice of the input to the attention output projection (o_proj): the
concatenated per-head outputs, head-major, in Qwen3, Llama (SmolLM2) and OLMo-2 alike.
"Restore" a head = put back its no-push values at positions after the push; the push can then no longer
travel through that head to later tokens. MLPs act on one position at a time, so attention heads are
the only road from position p to later positions: restoring every head in the layers at or after the
pushed layer removes the delayed effect exactly (checked in tests).
"""
import contextlib

import torch

from .model_io import parts, out_tensor, replace_out


def n_heads(model):
    return model.config.num_attention_heads


def o_projs(model):
    return [lay.self_attn.o_proj for lay in parts(model)[1]]


def head_dim(model):
    return o_projs(model)[0].in_features // n_heads(model)


@contextlib.contextmanager
def push(model, layer, pos, vecs):
    """Adds vecs (B, d) to h_layer (= output of block layer-1) at position pos, only on passes whose
    sequence covers pos (so during cached generation only the prompt pass is pushed)."""
    lay = parts(model)[1][layer - 1]

    def hook(m, i, o):
        h = out_tensor(o)
        if h.shape[1] <= pos:
            return o
        h = h.clone()
        h[:, pos, :] = h[:, pos, :] + vecs.to(h.dtype)
        return replace_out(o, h)
    hk = lay.register_forward_hook(hook)
    try:
        yield
    finally:
        hk.remove()


@contextlib.contextmanager
def capture(model, layers):
    """Records the o_proj inputs of the given layers: dict layer -> (B, T, H*dh)."""
    store, hooks = {}, []
    ops = o_projs(model)
    for m in layers:
        hooks.append(ops[m].register_forward_pre_hook(lambda mod, args, m=m: store.__setitem__(m, args[0].detach())))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def patch(model, heads, source, start):
    """For each (layer, head) in heads, replace that head's o_proj input at positions >= start with
    source[layer] (B or 1, T, H*dh)."""
    dh = head_dim(model)
    by_layer = {}
    for m, h in heads:
        by_layer.setdefault(m, []).append(h)
    ops = o_projs(model)
    hooks = []
    for m, hs in by_layer.items():
        def pre(mod, args, m=m, hs=hs):
            x = args[0].clone()
            src = source[m].to(x.dtype)
            if src.shape[0] != x.shape[0]:
                src = src.expand(x.shape[0], -1, -1)
            for h in hs:
                x[:, start:, h * dh:(h + 1) * dh] = src[:, start:x.shape[1], h * dh:(h + 1) * dh]
            return (x,) + tuple(args[1:])
        hooks.append(ops[m].register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def grad_taps(model, layers):
    """Adds a zero leaf z_m to each o_proj input so that d(loss)/d z_m is the full gradient of the loss
    with respect to that layer's head outputs (all downstream paths kept)."""
    taps, hooks = {}, []
    ops = o_projs(model)
    for m in layers:
        def pre(mod, args, m=m):
            z = torch.zeros_like(args[0], requires_grad=True)
            taps[m] = (args[0].detach(), z)
            return (args[0] + z,) + tuple(args[1:])
        hooks.append(ops[m].register_forward_pre_hook(pre))
    try:
        yield taps
    finally:
        for h in hooks:
            h.remove()


def logp_profile(model, X, p, tids, horizon):
    """log p(tids[b]) at outputs p .. p+horizon (B, horizon+1). Differentiable if the graph allows."""
    base, _, _, _, head = parts(model)
    h = base(input_ids=X, use_cache=False).last_hidden_state[:, p:p + horizon + 1]
    lp = torch.log_softmax(head(h).float(), -1)
    return lp.gather(2, tids[:, None, None].expand(-1, lp.shape[1], 1)).squeeze(-1)


@torch.no_grad()
def greedy(model, X, steps):
    """Greedy continuation with a KV cache. X (B, T). Returns (B, steps) new token ids."""
    out = model(input_ids=X, use_cache=True)
    past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
    toks = [nxt]
    for _ in range(steps - 1):
        out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
        toks.append(nxt)
    return torch.stack(toks, 1)


def seq_logp(model, ids, start):
    """Sum of log p of tokens ids[start:] given what precedes them. ids (B, T)."""
    logits = model(input_ids=ids, use_cache=False).logits[:, start - 1:-1].float()
    lp = torch.log_softmax(logits, -1).gather(2, ids[:, start:, None]).squeeze(-1)
    return lp.sum(1)
