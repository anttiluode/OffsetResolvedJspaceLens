"""P34, the behavioural check: push the same layer with a word's NOW-direction or its LATER-direction
(equal size) at one position p of held-out text and score how much more likely the word becomes
    at the next token (offset 0: the output at p)      and     5-16 tokens later (outputs p+5..p+16).
The text after p is unchanged (teacher forcing), so only the push differs.
Also: the full broad-lens direction and a random direction of the same size.
Dose: c * mean |h_layer| at the pushed positions, with c chosen on separate calibration words so the
full direction's median next-token lift is closest to 3 nats (as in MathematicalQualiaClaude2).
"""
import numpy as np
import torch

from .model_io import parts, out_tensor, replace_out

DIRS = ["now", "later", "full", "random"]
CANDIDATE_C = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
LATE = (5, 16)


@torch.no_grad()
def _logp(model, X, p, tids, layer=None, add=None):
    """X (B, T). Returns (B, LATE[1] + 1) log-probs of tids at outputs p .. p+16."""
    base, layers, _, _, head = parts(model)
    hk = None
    if add is not None:
        def hook(m, i, o):
            h = out_tensor(o).clone()
            h[:, p, :] = h[:, p, :] + add.to(h.dtype)
            return replace_out(o, h)
        hk = layers[layer - 1].register_forward_hook(hook)
    try:
        h = base(input_ids=X, use_cache=False).last_hidden_state[:, p:p + LATE[1] + 1]
    finally:
        if hk is not None:
            hk.remove()
    lp = torch.log_softmax(head(h).float(), -1)
    return lp.gather(2, tids[:, None, None].expand(-1, lp.shape[1], 1)).squeeze(-1)


@torch.no_grad()
def _norm_at(model, X, p, layer):
    _, layers, _, _, _ = parts(model)
    st = {}
    hk = layers[layer - 1].register_forward_hook(lambda m, i, o: st.__setitem__("h", out_tensor(o)[:, p].float()))
    try:
        parts(model)[0](input_ids=X, use_cache=False)
    finally:
        hk.remove()
    return float(st["h"].norm(dim=-1).mean())


def lifts(model, ctx, layer, tids, dirs, delta, batch, device):
    """tids (n,), dirs (n, d) unit. Returns (n, 2): mean over contexts of the lift at offset 0 and the
    mean lift over offsets 5..16."""
    n = len(tids)
    tot = np.zeros((n, 2))
    tid_t = torch.as_tensor(tids, device=device)
    D = torch.as_tensor(dirs, device=device, dtype=torch.float32)
    for ids, p in ctx:
        X1 = torch.tensor([ids[:p + LATE[1] + 1]], device=device)
        for i in range(0, n, batch):
            j = slice(i, min(n, i + batch))
            b = j.stop - j.start
            X = X1.expand(b, -1)
            base = _logp(model, X, p, tid_t[j])
            st = _logp(model, X, p, tid_t[j], layer, delta * D[j])
            dlt = (st - base).cpu().numpy()
            tot[j, 0] += dlt[:, 0]
            tot[j, 1] += dlt[:, LATE[0]:LATE[1] + 1].mean(1)
    return tot / len(ctx)


def run(model, ctx, layer, words, tids, V, calib_tids, calib_full, batch, device, log, seed=0):
    """V: dict name -> (n, d) unit directions for the test words. Returns per-word lifts and the dose."""
    mean_norm = np.mean([_norm_at(model, torch.tensor([ids[:p + 1]], device=device), p, layer) for ids, p in ctx])
    best, c_best = None, None
    for c in CANDIDATE_C:
        l0 = np.median(lifts(model, ctx[:4], layer, calib_tids, calib_full, c * mean_norm, batch, device)[:, 0])
        log(f"    calibration c={c}: median next-token lift {l0:.2f} nats")
        if best is None or abs(l0 - 3.0) < abs(best - 3.0):
            best, c_best = l0, c
    delta = c_best * mean_norm
    log(f"    dose c={c_best} (median calibration lift {best:.2f}); |h| at layer {layer} = {mean_norm:.1f}")
    rng = np.random.default_rng(seed)
    V = dict(V)
    R = rng.standard_normal(V["full"].shape).astype(np.float32)
    V["random"] = R / np.linalg.norm(R, axis=1, keepdims=True)
    out = {}
    for name in DIRS:
        out[name] = lifts(model, ctx, layer, tids, V[name], delta, batch, device)
        log(f"    {name:7s} next token {np.mean(out[name][:, 0]):+.3f}   5-16 later {np.mean(out[name][:, 1]):+.4f}")
    return out, c_best, mean_norm
