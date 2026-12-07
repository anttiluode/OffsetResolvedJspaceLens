"""Per-model analyses on the offset-resolved lens (P31, P32, profiles) and the cross-model
fingerprint test (P33).

Vectors per word w at depth k (rows of U = readout vectors, folded with the final norm gain):
    now_k   = u_w J^(tau=0)_k                    (weighted slice 0)
    later_k = u_w sum_{bins >= 1} J^(bin)_k      (weighted: the rest of the broad lens)
    full_k  = now_k + later_k                    (the broad lens, offsets <= 95)
Half A (even passages) and half B (odd passages) give independent estimates.
"""
import numpy as np
import torch

from .offsets import BINS, BIN_NAMES


def unit(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def relational(Vw, Va):
    """Centred cosines of words to anchors (as in MathematicalQualiaClaude2's fingerprints)."""
    V = unit(np.concatenate([Vw, Va], 0))
    V = unit(V - V.mean(0, keepdims=True))
    return V[:len(Vw)] @ V[len(Vw):].T


# ------------------------------------------------------------------------------------- stats
def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def partial_spearman(x, y, controls):
    """Spearman correlation of x and y after regressing the ranks of the controls out of both."""
    R = lambda v: (rank(v) - rank(v).mean()) / (rank(v).std() + 1e-12)  # noqa: E731
    C = np.column_stack([np.ones(len(x))] + [R(c) for c in controls]) if controls else np.ones((len(x), 1))
    def resid(v):
        b, *_ = np.linalg.lstsq(C, v, rcond=None)
        return v - C @ b
    rx, ry = resid(R(x)), resid(R(y))
    return float(rx @ ry / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def boot(fn, n_items, rng, n=1000):
    vals = [fn(rng.integers(0, n_items, n_items)) for _ in range(n)]
    return np.percentile(vals, [2.5, 97.5])


def mean_ci(d, rng, n=5000):
    b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(np.mean(d)), np.percentile(b, [2.5, 97.5])


# ------------------------------------------------------------------------------------- per depth
@torch.no_grad()
def word_vectors(sl, U, n_eval, device, broad=None, layers=None, log=print):
    """sl: dict with JwA, JwB (K, nb, d, d), Ju (K, nb, d, d), nA, nB. U (N, d) readout rows (eval
    words first, then anchors). Returns a dict of numpy arrays (see keys below)."""
    K, nb = sl["JwA"].shape[:2]
    nA, nB = sl["nA"], sl["nB"]
    Ud = U.to(device).float()
    N = len(U)
    out = {k: [] for k in ["now", "later", "full", "theta_A", "ratio", "rel_full", "B_full_unit",
                           "w_norm", "u_strength", "split_half", "sanity"]}
    widths = np.array([hi - lo + 1 for lo, hi in BINS], dtype=np.float32)
    for k in range(K):
        A = sl["JwA"][k].to(device).float()
        B = sl["JwB"][k].to(device).float()
        Ju = sl["Ju"][k].to(device).float()
        Cw = (nA * A + nB * B) / (nA + nB)
        vA = torch.stack([Ud @ A[b] for b in range(nb)])            # (nb, N, d)
        vB = torch.stack([Ud @ B[b] for b in range(nb)])
        vC = torch.stack([Ud @ Cw[b] for b in range(nb)])
        vU = torch.stack([Ud @ Ju[b] for b in range(nb)])
        nowA, laterA = vA[0], vA[1:].sum(0)
        fullA, fullB = vA.sum(0), vB.sum(0)
        now, later = vC[0], vC[1:].sum(0)
        cos = lambda a, b: (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)  # noqa: E731
        out["theta_A"].append(torch.arccos(cos(nowA, laterA).clamp(-1, 1)).cpu().numpy())
        out["ratio"].append(torch.log(later.norm(dim=-1) / (now.norm(dim=-1) + 1e-12) + 1e-12).cpu().numpy())
        out["rel_full"].append(cos(fullA, fullB).cpu().numpy())
        out["B_full_unit"].append(unit(fullB.cpu().numpy()))
        out["now"].append(unit(now.cpu().numpy()))
        out["later"].append(unit(later.cpu().numpy()))
        out["full"].append(unit((now + later).cpu().numpy()))
        out["w_norm"].append(vC.norm(dim=-1)[:, :n_eval].cpu().numpy())                   # (nb, n_eval)
        out["u_strength"].append((vU.norm(dim=-1)[:, :n_eval].cpu().numpy() / widths[:, None]))
        out["split_half"].append(np.array([float(cos(vA[b], vB[b])[:n_eval].median()) for b in range(nb)]))
        if broad is not None:
            vb = Ud @ broad[layers[k]].to(device).float()
            out["sanity"].append(float(cos(vb, now + later)[:n_eval].median()))
        log(f"    depth {k + 1}/{K} (layer {layers[k] if layers else k}) done")
    return {k: (np.stack(v) if v and not isinstance(v[0], float) else np.array(v)) for k, v in out.items()}


# ------------------------------------------------------------------------------------- P31
def p31(W, n_eval, freq, lap, rng):
    """Does the angle between a word's now- and later-directions predict how much it turns?
    The angle comes from half A, the turning from half B (independent noise)."""
    theta = W["theta_A"][:, :n_eval].mean(0)
    Bu = W["B_full_unit"]
    raw = 1 - np.mean([(Bu[k, :n_eval] * Bu[k + 1, :n_eval]).sum(1) for k in range(len(Bu) - 1)], 0)
    S = np.stack([relational(Bu[k, :n_eval], Bu[k, n_eval:]) for k in range(len(Bu))])
    reld = np.linalg.norm(np.diff(S, axis=0), axis=2).mean(0)
    ratio = W["ratio"][:, :n_eval].mean(0)
    relia = W["rel_full"][:, :n_eval].mean(0)
    ctrl = [freq, ratio, relia]
    res = {"theta": theta, "raw_drift": raw, "rel_drift": reld}
    for name, y in (("raw_drift", raw), ("rel_drift", reld)):
        rho = partial_spearman(theta, y, ctrl)
        ci = boot(lambda i: partial_spearman(theta[i], y[i], [c[i] for c in ctrl]), len(theta), rng, 500)
        res[name + "_rho"] = rho
        res[name + "_ci"] = ci
        res[name + "_plain"] = partial_spearman(theta, y, [])
    if lap is not None:
        ok = ~np.isnan(lap)
        res["lap_rho"] = partial_spearman(theta[ok], lap[ok], [c[ok] for c in ctrl])
        res["lap_n"] = int(ok.sum())
    return res


# ------------------------------------------------------------------------------------- P32
def _mix_cos(a, b, c, phi):
    """cos between (cos phi n + sin phi r) and v, given a = n.v, b = r.v, c = n.r (all unit)."""
    cp, sp = np.cos(phi), np.sin(phi)
    return (cp * a + sp * b) / np.sqrt(np.maximum(1 + 2 * cp * sp * c, 1e-9))


PHIS = np.linspace(-np.pi, np.pi, 721)


def fit_phi(a, b, c):
    scores = [_mix_cos(a, b, c, p).mean() for p in PHIS]
    return PHIS[int(np.argmax(scores))]


def p32(W, n_eval, rng):
    """Can a changing mix of two FIXED directions per word (now and later, each averaged over the
    training depths) predict the word's broad-lens vector at held-out depths? Mixing angle per
    depth fitted on the other half of the words."""
    now, later, full = W["now"][:, :n_eval], W["later"][:, :n_eval], W["full"][:, :n_eval]
    K = len(full)
    train = list(range(0, K, 2))
    test = list(range(1, K, 2))
    n = unit(now[train].sum(0))
    r = unit(later[train].sum(0))
    f = unit(full[train].sum(0))
    perm = rng.permutation(n_eval)
    rp = r[perm]
    half = rng.permutation(n_eval) < n_eval // 2
    c, cnull = (n * r).sum(1), (n * rp).sum(1)
    scores = {k: np.zeros(n_eval) for k in ["mixture", "single", "null_mixture", "neighbours", "now_only", "later_only"]}
    phis = {}
    for k in test:
        v = full[k]
        a, b, bnull = (n * v).sum(1), (r * v).sum(1), (rp * v).sum(1)
        for fit_on in (half, ~half):
            ev = ~fit_on
            phi = fit_phi(a[fit_on], b[fit_on], c[fit_on])
            phin = fit_phi(a[fit_on], bnull[fit_on], cnull[fit_on])
            scores["mixture"][ev] += _mix_cos(a[ev], b[ev], c[ev], phi)
            scores["null_mixture"][ev] += _mix_cos(a[ev], bnull[ev], cnull[ev], phin)
        scores["single"] += (f * v).sum(1)
        nb_ = full[k - 1] + (full[k + 1] if k + 1 < K else 0)
        scores["neighbours"] += (unit(nb_) * v).sum(1)
        scores["now_only"] += np.abs((n * v).sum(1))
        scores["later_only"] += np.abs((r * v).sum(1))
    scores = {k: v / len(test) for k, v in scores.items()}
    for k in range(K):    # descriptive: the mixing angle at every depth, fitted on all words
        v = full[k]
        phis[k] = float(fit_phi((n * v).sum(1), (r * v).sum(1), c))
    still = {}
    for name, X in (("now", now), ("later", later), ("full", full)):
        cons = np.mean([(X[k] * X[k + 1]).sum(1).mean() for k in range(K - 1)])
        ends = float((X[0] * X[-1]).sum(1).mean())
        still[name] = (float(cons), ends)
    return scores, phis, still


# ------------------------------------------------------------------------------------- fingerprints
def mixture_vectors(W, n_eval_total):
    """Two-direction model of every word's journey (words AND anchors): n, r from all depths,
    one mixing angle per depth shared by all words (fitted on the evaluation words)."""
    now, later, full = W["now"], W["later"], W["full"]
    n, r = unit(now.sum(0)), unit(later.sum(0))
    c = (n * r).sum(1)
    out = []
    for k in range(len(full)):
        v = full[k]
        a, b = (n * v).sum(1), (r * v).sum(1)
        phi = fit_phi(a[:n_eval_total], b[:n_eval_total], c[:n_eval_total])
        out.append(unit(np.cos(phi) * n + np.sin(phi) * r))
    return np.stack(out)


def fingerprints(W, n_eval):
    mix = mixture_vectors(W, n_eval)
    F = {}
    for name, X in (("real", W["full"]), ("mixture", mix), ("now", W["now"]), ("later", W["later"])):
        F[name] = np.stack([relational(X[k, :n_eval], X[k, n_eval:]) for k in range(len(X))], 1).astype(np.float16)
    return F                                    # each (n_eval, K, n_anchors)


def zfeat(X):
    X = X - X.mean(0)
    X = X / (X.std(0) + 1e-8)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def change_shape(S):
    S = S.astype(np.float32)
    d = np.diff(S, axis=1)
    return zfeat((d - d.mean(1, keepdims=True)).reshape(len(S), -1))


def top1(XA, XB):
    sim = XA @ XB.T
    return float(((sim > np.diag(sim)[:, None]).sum(1) == 0).mean() * 100)
