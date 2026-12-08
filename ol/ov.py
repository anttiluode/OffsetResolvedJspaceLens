"""Weights-only view of what an attention head passes on (P39).

A head's write at a later position, when it attends to position p, is W_O,h W_V,g(h) norm(x_p). For a push u
added at p the direct-path change is W_O,h W_V,g(h) (gain * u) / rms(x_p): the same rms for every head in a
layer, so comparisons within a layer need only W_O,h W_V,g(h) (gain * u). gain = the layer's input RMSNorm
weight where the layer has one (Qwen3, Llama/SmolLM2); OLMo-2 normalises after attention, so gain = 1 there.
This ignores where the heads look (query-key) and what the layers between the push and the head do to u.
"""
import torch

from .model_io import parts


@torch.no_grad()
def head_gains(model, U, layers):
    """U (N, d) directions. Returns (len(layers), n_heads, N): the norm of each head's direct-path write."""
    _, lays, *_ = parts(model)
    Hn = model.config.num_attention_heads
    nkv = getattr(model.config, "num_key_value_heads", None) or Hn
    out = []
    for m in layers:
        lay = lays[m]
        Wv = lay.self_attn.v_proj.weight.float()
        Wo = lay.self_attn.o_proj.weight.float()
        dh = Wo.shape[1] // Hn
        x = U.to(Wv.device).float()
        ln = getattr(lay, "input_layernorm", None)
        if ln is not None:
            x = x * ln.weight.float()[None]
        V = x @ Wv.T                                                   # (N, nkv * dh)
        g = []
        for h in range(Hn):
            k = h // (Hn // nkv)
            g.append((V[:, k * dh:(k + 1) * dh] @ Wo[:, h * dh:(h + 1) * dh].T).norm(dim=1))
        out.append(torch.stack(g))
    return torch.stack(out).cpu()


def selectivity(model, U, layers, n_random=256, seed=0):
    """Gain on each direction in U (made unit) divided by the same head's mean gain on random unit directions.
    1 = the head passes this direction on no more than a random one."""
    d = U.shape[1]
    g = torch.Generator().manual_seed(seed)
    R = torch.randn(n_random, d, generator=g)
    R = R / R.norm(dim=1, keepdim=True)
    Uu = U.float() / U.float().norm(dim=1, keepdim=True)
    base = head_gains(model, R, layers).mean(2, keepdim=True)
    return head_gains(model, Uu, layers) / base
