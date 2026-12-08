"""Next tests on the existing offset lenses (P35-P38). Needs `python offsetlens.py` to have run first (it uses
runs/<model>/slices.pt and steer.json); no lens is rebuilt.

    python nextlens.py                           # all three models, all four tests (about 1.5-2 h, untimed)
    python nextlens.py --models Qwen/Qwen3-1.7B
    python nextlens.py --smoke                   # tiny random models on CPU

  P35  free generation: push the "later" direction once while the prompt is read, then let the model write
       40 tokens. Does the word appear only after the first 4 tokens more often than with a random push, with
       no push, and does it appear in the first 4 tokens less often than with the "now" push?
  P36  depth as time horizon (the theta-sequence analogy): push "later" at each of the 12 depths; does the
       lift land further ahead when the push is earlier?
  P37  relay heads: which attention heads carry the "later" push from its position to later tokens? Ranked by
       gradients on half the words, tested by real restoring on the other half, against layer-matched
       random heads.
  P38  matched scenes: foam vs stone object thrown at a window. Swap the P37 heads' outputs (after the
       material word) between the two scenes. Does the "shattered" vs "not scratched" judgement move?
Results: runs/nextlens_results.txt and runs/<model>/p35.json ... p38.json.
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch

import offsetlens as olz
from ol import heads as H
from ol import scenes as SC
from ol import steer as st
from ol.analysis import mean_ci, unit

GEN = 40
EARLY = 4
HORIZON = 40
KS = [1, 2, 4, 8, 16, 32]
K_MAIN = 8
N_RANDOM = 10
P35B_DOSES = [0.8, 1.6, 3.2, 6.4]

PREDICTIONS = """Written before any real run (Dec 8 2026):
  P35  Free generation (40 greedy tokens, one push at the last prompt token, depth 0.33, P34's dose). The
       "later" push makes the word appear ONLY after the first 4 tokens more often than (i) a random push and
       (ii) no push, AND it makes the word appear within the first 4 tokens less often than the "now" push.
       All three 95% intervals (bootstrap over words) above 0. In two of three models.
  P36  The "later" direction pushed at each of the 12 depths (same fraction of |h|). The lift's centre of mass
       over offsets 1-40 moves closer as the push gets deeper: Spearman(depth, centre) <= -0.6 and the bootstrap
       interval of the slope below 0. In two of three models.
  P37  Restoring the 8 heads ranked highest (on the other half of the words) removes at least 30% of the
       "later" push's delayed lift (outputs 5-16 after the push) and more than 8 layer-matched random heads,
       95% interval of the difference above 0. In two of three models.
  P38  Swapping those 8 heads' outputs after the material word between the foam and stone versions of a
       scene moves its score at least 20% of the way to the other version, and more than 8 layer-matched
       random heads, 95% interval (bootstrap over scene pairs) above 0. Only pairs the model already tells apart
       (hard - soft > 0.5 nats) count. In two of three models.
Added Dec 8 2026 after Neon and Sol, while the run above was going, before any of it was seen:
  P35b (redesigned after P35 hit a floor: at P34's dose even the "now" push almost never put the word in greedy
       text; written before P35b ran). Dose = the smallest of 0.8, 1.6, 3.2, 6.4 x |h| at which the "now" push puts
       the word in the first 4 tokens in at least half of 20 calibration words x 4 contexts. At that dose, the
       "later" direction with its "now" component projected out (later_perp) appears in the first 4 tokens less
       often than both the "now" and the plain "later" push, AND appears only after them more often than a random
       push. All three 95% intervals above 0. In two of three models.
  P37b (descriptive) The top 8 heads and 8 layer-matched random heads restored from the pushed position itself
       onward: how much of the next-token lift and of the delayed lift each removes. Do the relay heads
       prefer the delayed horizon?"""


# ---------------------------------------------------------------------------------------------- shared
def directions(model, sl, k, ids):
    """Unit now / later / full lens directions at depth index k for token ids."""
    from ol.model_io import readout_vectors
    nA, nB = sl["nA"], sl["nB"]
    J = (nA * sl["JwA"][k].float() + nB * sl["JwB"][k].float()) / (nA + nB)
    U = readout_vectors(model, ids).float()
    now, later = U @ J[0], U @ J[1:].sum(0)
    t = lambda x: torch.as_tensor(unit(x.numpy()), dtype=torch.float32)  # noqa: E731
    return {"now": t(now), "later": t(later), "full": t(now + later)}


def hnorm(model, ctx, layer, device):
    return float(np.mean([st._norm_at(model, torch.tensor([ids[:p + 1]], device=device), p, layer) for ids, p in ctx]))


def first_hit(tok, gen, word, tid):
    """1-based index of the first generated token at which the word has appeared, or 0."""
    pat = re.compile(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])")
    for i in range(1, len(gen) + 1):
        if gen[i - 1] == tid or (tok is not None and pat.search(tok.decode(gen[:i]).lower())):
            return i
    return 0


# ---------------------------------------------------------------------------------------------- P35
def p35(model, tok, ctx, layer, delta, words, tids, V, a, dev, say):
    n = len(tids)
    early = {c: np.zeros(n) for c in ("none", "now", "later", "random")}
    late = {c: np.zeros(n) for c in early}
    rng = np.random.default_rng(3)
    R = rng.standard_normal(V["later"].shape).astype(np.float32)
    V = dict(V, random=torch.as_tensor(unit(R)))
    for ci, (ids, p) in enumerate(ctx):
        X1 = torch.tensor([ids[:p + 1]], device=dev)
        base = H.greedy(model, X1, GEN)[0].tolist()
        for i in range(n):
            h = first_hit(tok, base, words[i], tids[i])
            early["none"][i] += 0 < h <= EARLY
            late["none"][i] += h > EARLY
        for c in ("now", "later", "random"):
            for j0 in range(0, n, a.batch):
                j = slice(j0, min(n, j0 + a.batch))
                X = X1.expand(j.stop - j.start, -1)
                with H.push(model, layer, p, delta * V[c][j].to(dev)):
                    G = H.greedy(model, X, GEN).tolist()
                for r, i in enumerate(range(j.start, j.stop)):
                    h = first_hit(tok, G[r], words[i], tids[i])
                    early[c][i] += 0 < h <= EARLY
                    late[c][i] += h > EARLY
        say(f"    P35 context {ci + 1}/{len(ctx)}")
    for c in early:
        early[c] /= len(ctx)
        late[c] /= len(ctx)
    rng = np.random.default_rng(0)
    r = {"rates": {c: {"early": float(early[c].mean()), "late_only": float(late[c].mean())} for c in early}}
    for name, d in (("later_minus_random_late", late["later"] - late["random"]),
                    ("later_minus_none_late", late["later"] - late["none"]),
                    ("now_minus_later_early", early["now"] - early["later"])):
        m, ci = mean_ci(d, rng)
        r[name] = [m, float(ci[0]), float(ci[1])]
    r["holds"] = all(r[k][1] > 0 for k in ("later_minus_random_late", "later_minus_none_late", "now_minus_later_early"))
    return r


# ---------------------------------------------------------------------------------------------- P36
@torch.no_grad()
def p36(model, sl, ctx, c, tids_t, ids, a, dev, say):
    K = len(sl["layers"])
    prof = {d: [] for d in ("later", "now")}
    base = {}
    for ci, (ids_c, p) in enumerate(ctx):                    # the no-push profile, once per context
        X1 = torch.tensor([ids_c[:p + HORIZON + 1]], device=dev)
        for j0 in range(0, len(ids), a.batch):
            j = slice(j0, min(len(ids), j0 + a.batch))
            base[ci, j0] = H.logp_profile(model, X1.expand(j.stop - j.start, -1), p, tids_t[j], HORIZON)
    for k in range(K):
        layer = int(sl["layers"][k])
        if layer < 1:
            prof["later"].append(None)
            prof["now"].append(None)
            continue
        D = directions(model, sl, k, ids)
        delta = c * hnorm(model, ctx, layer, dev)
        for dname in ("later", "now"):
            tot = np.zeros((len(ids), HORIZON + 1))
            for ci, (ids_c, p) in enumerate(ctx):
                X1 = torch.tensor([ids_c[:p + HORIZON + 1]], device=dev)
                for j0 in range(0, len(ids), a.batch):
                    j = slice(j0, min(len(ids), j0 + a.batch))
                    X = X1.expand(j.stop - j.start, -1)
                    b0 = base[ci, j0]
                    with H.push(model, layer, p, delta * D[dname][j].to(dev)):
                        b1 = H.logp_profile(model, X, p, tids_t[j], HORIZON)
                    tot[j] += (b1 - b0).cpu().numpy()
            prof[dname].append(tot / len(ctx))
        say(f"    P36 depth {k + 1}/{K} (layer {layer}) done")
    return prof


def centre(P):
    w = np.clip(P[..., 1:], 0, None)
    tau = np.arange(1, P.shape[-1])
    return (w * tau).sum(-1) / (w.sum(-1) + 1e-12)


def p36_stats(prof, depths):
    ok = [k for k, v in enumerate(prof["later"]) if v is not None]
    L = np.stack([prof["later"][k] for k in ok])                    # (K, n, H+1)
    rng = np.random.default_rng(0)
    cen = centre(L.mean(1))
    from offsetlens import an
    rho = an.partial_spearman(np.array(ok, float), cen, [])
    slopes = []
    n = L.shape[1]
    for _ in range(2000):
        i = rng.integers(0, n, n)
        cb = centre(L[:, i].mean(1))
        slopes.append(np.polyfit(np.array(ok, float), cb, 1)[0])
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    out = {"depths": [float(depths[k]) for k in ok], "centre_later": cen.tolist(), "spearman": rho,
           "slope": float(np.polyfit(np.array(ok, float), cen, 1)[0]), "slope_ci": [float(lo), float(hi)],
           "profile_later": L.mean(1).tolist()}
    N = np.stack([prof["now"][k] for k in ok])
    out["centre_now"] = centre(N.mean(1)).tolist()
    out["profile_now"] = N.mean(1).tolist()
    out["holds"] = bool(rho <= -0.6 and hi < 0)
    return out


# ---------------------------------------------------------------------------------------------- P37
def matched_random(top, Hn, seed):
    """For each head in `top`, a random other head from the same layer (not in top, not repeated)."""
    g = np.random.default_rng(seed)
    out = []
    for m, _ in top:
        cand = [h for h in range(Hn) if (m, h) not in top and (m, h) not in out]
        if not cand:
            cand = [h for h in range(Hn) if (m, h) not in out]
        if cand:
            out.append((m, int(g.choice(cand))))
    return out


def delayed(lp):
    return lp[:, 5:17].mean(1)


def p37(model, ctx, layer, delta, Vl, Vn, tids_t, sel, ev, a, dev, say):
    L = len(H.o_projs(model))
    Hn, dh = H.n_heads(model), H.head_dim(model)
    layers = list(range(layer, L))
    score = np.zeros((L, Hn))
    count = 0
    # 1. attribution on the selection words
    for ids, p in ctx:
        X1 = torch.tensor([ids[:p + 17]], device=dev)
        with torch.no_grad(), H.capture(model, layers) as clean:
            model(input_ids=X1, use_cache=False)
        for j0 in range(0, len(sel), a.attr_batch):
            j = sel[j0:j0 + a.attr_batch]
            X = X1.expand(len(j), -1)
            with H.push(model, layer, p, delta * Vl[j].to(dev)), H.grad_taps(model, layers) as taps:
                lp = H.logp_profile(model, X, p, tids_t[j], 16)
                D = delayed(lp).sum()
                zs = [taps[m][1] for m in layers]
                gs = torch.autograd.grad(D, zs)
            for m, g in zip(layers, gs):
                diff = (clean[m] - taps[m][0])[:, p + 1:].float()                 # restoring = clean - pushed
                contrib = (diff * g[:, p + 1:].float()).reshape(len(j), -1, Hn, dh).sum((1, 3)).sum(0)
                score[m] += contrib.cpu().numpy()
            count += len(j)
    score /= count
    order = [(m, h) for m, h in sorted(((m, h) for m in layers for h in range(Hn)), key=lambda x: score[x])]
    say(f"    P37 top heads by attribution (layer, head: estimated change of the delayed lift): "
        + ", ".join(f"L{m}H{h} {score[m, h]:+.3f}" for m, h in order[:K_MAIN]))

    # 2. real restoring on the evaluation words
    @torch.no_grad()
    def run(hset, V):
        out = np.zeros((len(ev), 2))
        for ids, p in ctx:
            X1 = torch.tensor([ids[:p + 17]], device=dev)
            with H.capture(model, layers) as clean:
                model(input_ids=X1, use_cache=False)
            for j0 in range(0, len(ev), a.batch):
                j = ev[j0:j0 + a.batch]
                X = X1.expand(len(j), -1)
                b0 = H.logp_profile(model, X, p, tids_t[j], 16)
                with H.push(model, layer, p, delta * V[j].to(dev)), H.patch(model, hset, clean, p + 1):
                    b1 = H.logp_profile(model, X, p, tids_t[j], 16)
                d = (b1 - b0).cpu().numpy()
                out[j0:j0 + len(j), 0] += d[:, 0]
                out[j0:j0 + len(j), 1] += d[:, 5:17].mean(1)
        return out / len(ctx)

    full = run([], Vl)
    res = {"top_heads": [[int(m), int(h), float(score[m, h])] for m, h in order[:32]],
           "lift_no_restore": [float(full[:, 0].mean()), float(full[:, 1].mean())]}
    rng = np.random.default_rng(0)
    removed = {}
    for k in KS:
        r = run(order[:k], Vl)
        removed[k] = 1 - r[:, 1] / np.maximum(full[:, 1], 1e-9)
        res[f"top{k}_removed"] = float(1 - r[:, 1].mean() / full[:, 1].mean())
        say(f"    P37 restoring top {k:2d} heads removes {res[f'top{k}_removed']:.1%} of the delayed lift "
            f"(next token {r[:, 0].mean():+.3f} vs {full[:, 0].mean():+.3f})")
    allr = run([(m, h) for m in layers for h in range(Hn)], Vl)
    res["all_heads_removed"] = float(1 - allr[:, 1].mean() / full[:, 1].mean())
    top = order[:K_MAIN]
    rand_rem = []
    for t in range(N_RANDOM):
        rs = matched_random(top, Hn, 100 + t)
        rr = run(rs, Vl)
        rand_rem.append(rr[:, 1])
    rand_mean = np.mean(rand_rem, 0)
    top_r = run(top, Vl)[:, 1]
    d = rand_mean - top_r                                      # more removed by top = lower remaining lift
    m, ci = mean_ci(d / full[:, 1].mean(), rng)
    res["random8_removed"] = float(1 - rand_mean.mean() / full[:, 1].mean())
    res["top_minus_random_removed"] = [m, float(ci[0]), float(ci[1])]
    nr = run([], Vn)
    nt = run(top, Vn)
    res["now_push_delayed_removed_by_top8"] = float(1 - nt[:, 1].mean() / max(nr[:, 1].mean(), 1e-9))
    res["holds"] = bool(res[f"top{K_MAIN}_removed"] >= 0.30 and ci[0] > 0)
    return res, top


# ---------------------------------------------------------------------------------------------- P35b, P37b
def p35b(model, tok, ctx, layer, hn, words, tids, V, a, dev, say):
    """P35 at a dose strong enough to show in greedy text: the smallest c (x |h|) at which the NOW push puts the
    word in the first 4 tokens in at least half the (calibration word, context) cases. Then now, later,
    later_perp (now component removed) and random at that dose, plus no push. Per-word rates kept."""
    n = len(tids)
    nw = V["now"]
    lp = V["later"] - (V["later"] * nw).sum(1, keepdim=True) * nw
    rng = np.random.default_rng(3)
    R = rng.standard_normal(V["later"].shape).astype(np.float32)
    dirs = {"now": nw, "later": V["later"], "later_perp": torch.as_tensor(unit(lp.numpy())),
            "random": torch.as_tensor(unit(R))}

    def rates(D, idx, cs, delta):
        e = np.zeros(len(idx))
        l_ = np.zeros(len(idx))
        for ids, p in cs:
            X1 = torch.tensor([ids[:p + 1]], device=dev)
            for j0 in range(0, len(idx), a.batch):
                j = idx[j0:j0 + a.batch]
                with H.push(model, layer, p, delta * D[j].to(dev)):
                    G = H.greedy(model, X1.expand(len(j), -1), GEN).tolist()
                for r, i in enumerate(j):
                    h = first_hit(tok, G[r], words[i], tids[i])
                    e[j0 + r] += 0 < h <= EARLY
                    l_[j0 + r] += h > EARLY
        return e / len(cs), l_ / len(cs)

    nc = min(20, max(2, n // 5))
    calib, test = list(range(nc)), list(range(nc, n))
    c_used = None
    for c in P35B_DOSES:
        e, _ = rates(dirs["now"], calib, ctx[:4], c * hn)
        say(f"    P35b calibration c={c}: now push says the word in the first 4 tokens in {e.mean():.0%}")
        c_used = c
        if e.mean() >= 0.5:
            break
    delta = c_used * hn
    early, late = {}, {}
    for name, D in dirs.items():
        early[name], late[name] = rates(D, test, ctx, delta)
        say(f"    P35b {name:10s} first 4 tokens {early[name].mean():.3f}   only after {late[name].mean():.3f}")
    early["none"], late["none"] = rates(torch.zeros_like(nw), test, ctx, 0.0)
    rng = np.random.default_rng(0)
    r = {"c": c_used, "rates": {k: {"early": float(early[k].mean()), "late_only": float(late[k].mean())} for k in early},
         "cos_later_now_mean": float((V["later"] * nw).sum(1).mean())}
    for name, d in (("now_minus_perp_early", early["now"] - early["later_perp"]),
                    ("later_minus_perp_early", early["later"] - early["later_perp"]),
                    ("perp_minus_random_late", late["later_perp"] - late["random"]),
                    ("perp_minus_none_late", late["later_perp"] - late["none"])):
        m, ci = mean_ci(d, rng)
        r[name] = [m, float(ci[0]), float(ci[1])]
    r["holds"] = all(r[k][1] > 0 for k in ("now_minus_perp_early", "later_minus_perp_early", "perp_minus_random_late"))
    return r


@torch.no_grad()
def p37b(model, ctx, layer, delta, Vl, tids_t, ev, top, a, dev, say):
    """Restore top-8 and layer-matched random-8 heads from the pushed position p itself onward."""
    L = len(H.o_projs(model))
    Hn = H.n_heads(model)
    layers = list(range(layer, L))

    def run(hset, start_off):
        out = np.zeros((len(ev), 2))
        for ids, p in ctx:
            X1 = torch.tensor([ids[:p + 17]], device=dev)
            with H.capture(model, layers) as clean:
                model(input_ids=X1, use_cache=False)
            for j0 in range(0, len(ev), a.batch):
                j = ev[j0:j0 + a.batch]
                X = X1.expand(len(j), -1)
                b0 = H.logp_profile(model, X, p, tids_t[j], 16)
                with H.push(model, layer, p, delta * Vl[j].to(dev)), H.patch(model, hset, clean, p + start_off):
                    b1 = H.logp_profile(model, X, p, tids_t[j], 16)
                d = (b1 - b0).cpu().numpy()
                out[j0:j0 + len(j), 0] += d[:, 0]
                out[j0:j0 + len(j), 1] += d[:, 5:17].mean(1)
        return out / len(ctx)

    full = run([], 0)
    t = run(top, 0)
    rs = [run(matched_random(top, Hn, 100 + i), 0) for i in range(N_RANDOM)]
    rm = np.mean(rs, 0)
    rem = lambda x, k: float(1 - x[:, k].mean() / full[:, k].mean())  # noqa: E731
    r = {"lift": [float(full[:, 0].mean()), float(full[:, 1].mean())],
         "top8_removed_next": rem(t, 0), "top8_removed_delayed": rem(t, 1),
         "random8_removed_next": rem(rm, 0), "random8_removed_delayed": rem(rm, 1)}
    say(f"    P37b from the pushed position on: top 8 remove {r['top8_removed_next']:.0%} of the next-token lift and "
        f"{r['top8_removed_delayed']:.0%} of the delayed lift; random 8: {r['random8_removed_next']:.0%} / "
        f"{r['random8_removed_delayed']:.0%}")
    return r


@torch.no_grad()
def p37c(model, ctx, layer, delta, Vl, tids_t, ev, top, a, dev, say):
    """Denominators for P37b (Neon): restore ALL heads from the pushed position on. What remains of the
    next-token lift went around attention (residual stream + MLPs at the pushed position). Reported in nats."""
    L = len(H.o_projs(model))
    Hn = H.n_heads(model)
    layers = list(range(layer, L))

    def run(hset):
        out = np.zeros((len(ev), 2))
        for ids, p in ctx:
            X1 = torch.tensor([ids[:p + 17]], device=dev)
            with H.capture(model, layers) as clean:
                model(input_ids=X1, use_cache=False)
            for j0 in range(0, len(ev), a.batch):
                j = ev[j0:j0 + a.batch]
                X = X1.expand(len(j), -1)
                b0 = H.logp_profile(model, X, p, tids_t[j], 16)
                with H.push(model, layer, p, delta * Vl[j].to(dev)), H.patch(model, hset, clean, p):
                    b1 = H.logp_profile(model, X, p, tids_t[j], 16)
                d = (b1 - b0).cpu().numpy()
                out[j0:j0 + len(j), 0] += d[:, 0]
                out[j0:j0 + len(j), 1] += d[:, 5:17].mean(1)
        return (out / len(ctx)).mean(0)

    full, allh, t8 = run([]), run([(m, h) for m in layers for h in range(Hn)]), run(top)
    r = {"lift_nats": full.tolist(), "after_all_heads_nats": allh.tolist(), "after_top8_nats": t8.tolist()}
    att = full[0] - allh[0]
    r["next_token_through_attention_share"] = float(att / full[0])
    r["top8_share_of_attention_next_token"] = float((full[0] - t8[0]) / att) if abs(att) > 1e-9 else None
    r["top8_removed_nats"] = [float(full[0] - t8[0]), float(full[1] - t8[1])]
    say(f"    P37c next-token lift {full[0]:+.3f} nats, of which {r['next_token_through_attention_share']:.0%} goes "
        f"through attention heads; the top 8 remove {r['top8_removed_nats'][0]:.3f} nats now and "
        f"{r['top8_removed_nats'][1]:.3f} nats later ({r['top8_share_of_attention_next_token']:.0%} of the "
        f"attention-borne next-token lift)")
    return r


# ---------------------------------------------------------------------------------------------- P38
@torch.no_grad()
def p38(model, pairs, layer, top, a, dev, say):
    L = len(H.o_projs(model))
    Hn = H.n_heads(model)
    layers = list(range(L))

    def score(ids_b, ids_i, start, hset=None, src=None, q=None):
        out = []
        for ids, key in ((ids_b, "break"), (ids_i, "intact")):
            X = torch.tensor([ids], device=dev)
            if hset:
                with H.patch(model, hset, src[key], q + 1):
                    out.append(float(H.seq_logp(model, X, start)))
            else:
                out.append(float(H.seq_logp(model, X, start)))
        return out[0] - out[1]

    def caps(item, which):
        c = {}
        for key in ("break", "intact"):
            ids = item[key][0 if which == "soft" else 1]
            with H.capture(model, layers) as cl:
                model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
            c[key] = dict(cl)
        return c

    def swap_shift(item, hset, ss, sh, cs, chd):
        q, start = item["q"], item["break"][2]
        s_soft_sw = score(item["break"][0], item["intact"][0], start, hset, {k: chd[k] for k in chd}, q)
        s_hard_sw = score(item["break"][1], item["intact"][1], start, hset, {k: cs[k] for k in cs}, q)
        return 0.5 * ((s_soft_sw - ss) + (sh - s_hard_sw)) / (sh - ss)

    rows = []
    allh = [(m, h) for m in layers for h in range(Hn)]
    after = [(m, h) for m in range(layer, L) for h in range(Hn)]
    for n, item in enumerate(pairs):
        start = item["break"][2]
        ss = score(item["break"][0], item["intact"][0], start)
        sh = score(item["break"][1], item["intact"][1], start)
        row = {"soft": item["soft"], "hard": item["hard"], "template": item["template"], "soft_score": ss,
               "hard_score": sh}
        if sh - ss > 0.5:
            cs, chd = caps(item, "soft"), caps(item, "hard")
            row["top8"] = swap_shift(item, top, ss, sh, cs, chd)
            rs = []
            for t in range(N_RANDOM):
                rs.append(swap_shift(item, matched_random(top, Hn, 200 + t), ss, sh, cs, chd))
            row["random8"] = float(np.mean(rs))
            row["all_after_layer"] = swap_shift(item, after, ss, sh, cs, chd)
            row["all_heads"] = swap_shift(item, allh, ss, sh, cs, chd)
        rows.append(row)
        if (n + 1) % 8 == 0:
            say(f"    P38 pair {n + 1}/{len(pairs)}")
    used = [r for r in rows if "top8" in r]
    res = {"pairs": rows, "n_pairs": len(rows), "n_used": len(used),
           "mean_gap": float(np.mean([r["hard_score"] - r["soft_score"] for r in rows])) if rows else None}
    if len(used) >= 5:
        rng = np.random.default_rng(0)
        t8 = np.array([r["top8"] for r in used])
        r8 = np.array([r["random8"] for r in used])
        m, ci = mean_ci(t8 - r8, rng)
        res.update({"top8_shift": float(t8.mean()), "random8_shift": float(r8.mean()),
                    "all_after_layer_shift": float(np.mean([r["all_after_layer"] for r in used])),
                    "all_heads_shift": float(np.mean([r["all_heads"] for r in used])),
                    "top_minus_random": [m, float(ci[0]), float(ci[1])],
                    "holds": bool(t8.mean() >= 0.2 and ci[0] > 0)})
    else:
        res["holds"] = False
    return res


# ---------------------------------------------------------------------------------------------- per model
def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    t0 = time.time()
    if smoke:
        model, ctx_all, eval_words, anchors, tok_ids, lap, steer_ctx, _ = smoke
        tok = None
    else:
        from ol.model_io import load
        say(f"\n[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        eval_words, anchors, idmap, _ = olz.mqc2_words(a.mqc2, tag)
        tok_ids = [idmap[w] for w in eval_words + anchors]
        texts = json.load(open(os.path.join(a.mqc2, "runs", "passages.json"), encoding="utf-8"))[:a.passages]
        steer_ctx = olz.steer_passages(tok, texts, a.steer_passages, 80 + HORIZON + 2)
    dev = next(model.parameters()).device
    sl = torch.load(os.path.join(out, "slices.pt"))
    sj = json.load(open(os.path.join(out, "steer.json")))
    layer, c = int(sj["layer"]), float(sj["c"])
    widx = {w: i for i, w in enumerate(eval_words)}
    words = [w for w in sj["words"] if w in widx]
    ids = [tok_ids[widx[w]] for w in words]
    ctx = [(s, p) for s in steer_ctx for p in (40, 80) if len(s) >= p + HORIZON + 2]
    say(f"[{tag}] {len(words)} words (P34's test words), {len(ctx)} held-out contexts, push layer {layer}, dose c={c}")
    k3 = olz.STEER_DEPTH
    D3 = directions(model, sl, k3, ids)
    delta = c * hnorm(model, ctx, layer, dev)
    tids_t = torch.as_tensor(ids, device=dev)
    res = {}

    def stage(name, fn):
        jp = os.path.join(out, f"{name}.json")
        if os.path.exists(jp) and not a.smoke:
            say(f"[{tag}] {name} already done")
            return json.load(open(jp))
        say(f"[{tag}] {name} ...")
        r = fn()
        json.dump(r, open(jp, "w"), indent=1)
        return r

    res["p35"] = stage("p35", lambda: p35(model, tok, ctx, layer, delta, words, ids, D3, a, dev, say))
    half = len(ids) // 2
    sub = ids[half:half + a.p36_words]
    res["p36"] = stage("p36", lambda: p36_stats(p36(model, sl, ctx, c, torch.as_tensor(sub, device=dev), sub, a, dev, say),
                                                 olz.DEPTHS))
    sel, ev = list(range(half)), list(range(half, len(ids)))

    def do37():
        r, top = p37(model, ctx, layer, delta, D3["later"], D3["now"], tids_t, sel, ev, a, dev, say)
        return r
    res["p37"] = stage("p37", do37)
    top = [(m, h) for m, h, _ in res["p37"]["top_heads"][:K_MAIN]]
    if smoke:
        pairs = smoke_pairs()
    else:
        pairs, skipped = SC.build(tok)
        say(f"[{tag}] {len(pairs)} aligned scene pairs ({skipped} skipped: material words tokenise differently)")
    res["p38"] = stage("p38", lambda: p38(model, pairs, layer, top, a, dev, say))
    res["p35b"] = stage("p35b", lambda: p35b(model, tok, ctx, layer, delta / c, words, ids, D3, a, dev, say))
    res["p37b"] = stage("p37b", lambda: p37b(model, ctx, layer, delta, D3["later"], tids_t, ev, top, a, dev, say))
    res["p37c"] = stage("p37c", lambda: p37c(model, ctx, layer, delta, D3["later"], tids_t, ev, top, a, dev, say))
    say(f"[{tag}] done in {(time.time() - t0) / 60:.0f} min")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def smoke_pairs():
    g = np.random.default_rng(0)
    out = []
    for i in range(8):
        a = list(map(int, g.integers(0, 64, 30)))
        b = list(a)
        b[5] = (a[5] + 1) % 64
        e1, e2 = [7, 8, 9], [10, 11]
        out.append({"template": "smoke", "soft": "x", "hard": "y", "q": 5,
                    "break": (a + e1, b + e1, 30), "intact": (a + e2, b + e2, 30)})
    return out


def report(tag, r, say):
    say(f"\n== {tag} ==")
    if "p35b" in r:
        b = r["p35b"]
        say(f"  P35b at dose c={b['c']} (mean cos(later, now) {b['cos_later_now_mean']:+.2f}): word in first 4 tokens / only after")
        for c, v in b["rates"].items():
            say(f"     {c:10s} {v['early']:.3f} / {v['late_only']:.3f}")
        for k in ("now_minus_perp_early", "later_minus_perp_early", "perp_minus_random_late", "perp_minus_none_late"):
            m, lo, hi = b[k]
            say(f"     {k}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    if "p37c" in r:
        b = r["p37c"]
        say(f"  P37c (later push) next-token lift {b['lift_nats'][0]:+.3f} nats, delayed {b['lift_nats'][1]:+.3f}; "
            f"share of the next-token lift that goes through attention {b['next_token_through_attention_share']:.0%}; "
            f"top 8 remove {b['top8_removed_nats'][0]:.3f} / {b['top8_removed_nats'][1]:.3f} nats "
            f"(= {b['top8_share_of_attention_next_token']:.0%} of the attention-borne next-token lift)")
    if "p37b" in r:
        b = r["p37b"]
        say(f"  P37b restoring from the pushed position on (next token / delayed): top 8 removes "
            f"{b['top8_removed_next']:.0%} / {b['top8_removed_delayed']:.0%}, random 8 removes "
            f"{b['random8_removed_next']:.0%} / {b['random8_removed_delayed']:.0%}")
    p = r["p35"]
    say("  P35 free generation: word appears in the first 4 tokens / only after them (fraction of contexts)")
    for c, v in p["rates"].items():
        say(f"     {c:7s} {v['early']:.3f} / {v['late_only']:.3f}")
    for k in ("later_minus_random_late", "later_minus_none_late", "now_minus_later_early"):
        m, lo, hi = p[k]
        say(f"     {k}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    q = r["p36"]
    say("  P36 centre of the lift over offsets 1-40, by push depth (later push / now push):")
    say("     " + "  ".join(f"{d:.2f}:{a:.1f}/{b:.1f}" for d, a, b in zip(q["depths"], q["centre_later"], q["centre_now"])))
    say(f"     Spearman(depth, centre) {q['spearman']:+.2f}; slope {q['slope']:+.3f} per depth step "
        f"[{q['slope_ci'][0]:+.3f}, {q['slope_ci'][1]:+.3f}]")
    s = r["p37"]
    say(f"  P37 relay heads. Delayed lift of the later push without restoring: {s['lift_no_restore'][1]:+.3f} nats")
    say("     restoring top-k removes: " + "  ".join(f"k={k} {s[f'top{k}_removed']:.0%}" for k in KS)
        + f"   all heads after the push layer {s['all_heads_removed']:.0%}")
    m, lo, hi = s["top_minus_random_removed"]
    say(f"     top 8 vs 8 layer-matched random heads: {s['top8_removed']:.1%} vs {s['random8_removed']:.1%} "
        f"(difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}])")
    say(f"     the same 8 heads remove {s['now_push_delayed_removed_by_top8']:.0%} of the NOW push's (small) delayed lift")
    say("     heads: " + ", ".join(f"L{m}H{h}" for m, h, _ in s["top_heads"][:K_MAIN]))
    t = r["p38"]
    say(f"  P38 matched scenes: {t['n_pairs']} pairs, {t['n_used']} that the model tells apart (mean hard - soft "
        f"score {t['mean_gap'] if t['mean_gap'] is None else round(t['mean_gap'], 2)} nats)")
    if "top8_shift" in t:
        m, lo, hi = t["top_minus_random"]
        say(f"     shift toward the other scene: top 8 {t['top8_shift']:.1%}, random 8 {t['random8_shift']:.1%}, "
            f"all heads after layer {t['all_after_layer_shift']:.1%}, all heads {t['all_heads_shift']:.1%}")
        say(f"     top 8 - random 8: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(olz.MODELS))
    ap.add_argument("--mqc2", default=os.path.join("..", "MathematicalQualiaClaude2"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--passages", type=int, default=32)
    ap.add_argument("--steer_passages", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--attr_batch", type=int, default=4, help="words per backward pass in P37 (memory)")
    ap.add_argument("--p36_words", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    lines = []
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
    os.makedirs(a.runs, exist_ok=True)

    def say(s=""):
        print(s, flush=True)
        lines.append(s)
        with open(os.path.join(a.runs, "nextlens_log.txt"), "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say("Next tests on the offset lens. " + time.strftime("%Y-%m-%d %H:%M"))
    say(PREDICTIONS)
    tally = {}
    if a.smoke:
        a.dtype, a.batch, a.p36_words = "float32", 8, 6
        tags = [("smoke", "smoke0", 0)]
    else:
        tags = [(m, olz.MODELS.get(m, m.split("/")[-1]), None) for m in a.models.split(",")]
    for mid, tag, seed in tags:
        try:
            if seed is not None:
                if not os.path.exists(os.path.join(a.runs, tag, "steer.json")):
                    raise SystemExit("run `python offsetlens.py --smoke` first")
                r = run_model(mid, tag, a, say, smoke=olz.smoke_setup(seed))
            else:
                r = run_model(mid, tag, a, say)
        except Exception as e:
            import traceback
            say(f"[{tag}] FAILED: {e!r}\n{traceback.format_exc()}")
            continue
        report(tag, r, say)
        for k in ("p35", "p36", "p37", "p38", "p35b"):
            tally.setdefault(k.upper(), []).append(bool(r[k].get("holds")))
        open(os.path.join(a.runs, "nextlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    say("\n== verdicts (each needs two of three models) ==")
    for k, v in tally.items():
        say(f"  {k}: {sum(v)} of {len(v)} -> {'HOLDS' if sum(v) >= 2 else 'DOES NOT HOLD'}")
    open(os.path.join(a.runs, "nextlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
