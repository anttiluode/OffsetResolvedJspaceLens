"""P40: the relay heads on a real push. What they pass on (exact), whether the word survives, where they look.
Needs runs/<model>/slices.pt, steer.json, p37.json (offsetlens.py and nextlens.py done). A few minutes per model.

    python circuitlens.py
    python circuitlens.py --smoke        # tiny random model on CPU

Same words (the held-out half of P34's test words), contexts, push layer and dose as P37. Results:
runs/circuitlens_results.txt and runs/<model>/p40.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import offsetlens as olz
import nextlens as nl
from ol import circuit as C
from ol.analysis import mean_ci
from ol.model_io import readout_vectors

N_DRAWS = 10
N_RAND_DIRS = 16

PREDICTIONS = """Written before any run (Dec 8 2026, after P39 was seen). Each needs two of three models.
  P40a Exact value change. Push the "later" direction as in P37; at the pushed position, each head's change
       of W_O,h v_h with and without the push, as a multiple of the same head's change under random pushes of the
       same size ("exact selectivity"). The 8 P37 heads > 8 layer-matched random heads (mean of 10 draws),
       95% interval (bootstrap over words) of the difference above 0.
  P40b Identity. Sum the 8 heads' exact writes for a word (mean over contexts) and compare it with the readout
       direction of every held-out word: the pushed word's own readout should rank high among them (percentile of
       the right word, chance 50%). Top 8 >= 70% AND above 8 layer-matched random heads, interval above 0.
  P40c Where they look. Mean attention from 5-16 tokens after the push back to the pushed position: the "later"
       push raises it more for the 8 P37 heads than for 8 layer-matched random heads, interval above 0.
  Descriptive: exact vs direct-path (P39) selectivity per head; the same for the "now" push; attention to the
  pushed position on clean text; identity by matching a word's write across two halves of the contexts."""


def setup(mid, tag, a, say):
    if a.smoke:
        model, _, _, _, _, _, steer_ctx, _ = olz.smoke_setup(0)
        d = model.config.hidden_size
        g = torch.Generator().manual_seed(1)
        ids = list(range(10, 50))
        D = {k: torch.nn.functional.normalize(torch.randn(len(ids), d, generator=g), dim=1) for k in ("later", "now")}
        ctx = [(s, p) for s in steer_ctx for p in (40, 80) if len(s) >= p + 17]
        layer, c = 3, 0.8
        top = [(3, 0), (4, 1), (5, 2), (6, 3), (7, 0), (4, 2), (5, 1), (6, 0)]
        return model, ids, D, ctx, layer, c, top, {}
    from ol.model_io import load
    say(f"\n[{tag}] loading {mid}")
    model, tok = load(mid, a.device, a.dtype)
    out = os.path.join(a.runs, tag)
    sl = torch.load(os.path.join(out, "slices.pt"))
    sj = json.load(open(os.path.join(out, "steer.json")))
    p37 = json.load(open(os.path.join(out, "p37.json")))
    p39p = os.path.join(out, "p39.json")
    p39 = json.load(open(p39p)) if os.path.exists(p39p) else {}
    eval_words, anchors, idmap, _ = olz.mqc2_words(a.mqc2, tag)
    texts = json.load(open(os.path.join(a.mqc2, "runs", "passages.json"), encoding="utf-8"))[:a.passages]
    steer_ctx = olz.steer_passages(tok, texts, a.steer_passages, 80 + nl.HORIZON + 2)
    words = [w for w in sj["words"] if w in idmap]
    ids = [idmap[w] for w in words]
    ctx = [(s, p) for s in steer_ctx for p in (40, 80) if len(s) >= p + nl.HORIZON + 2]
    D = nl.directions(model, sl, olz.STEER_DEPTH, ids)
    top = [(m, h) for m, h, _ in p37["top_heads"][:nl.K_MAIN]]
    return model, ids, D, ctx, int(sj["layer"]), float(sj["c"]), top, p39


def p40(model, ids, D, ctx, layer, c, top, p39, a, say):
    dev = next(model.parameters()).device
    C.use_eager(model)
    L, Hn, d = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.hidden_size
    layers = list(range(layer, L))
    li = {m: i for i, m in enumerate(layers)}
    ev = list(range(len(ids) // 2, len(ids)))
    n = len(ev)
    delta = c * nl.hnorm(model, ctx, layer, dev)
    draws = [nl.matched_random(top, Hn, 300 + t) for t in range(N_DRAWS)]
    sets = [top] + draws
    g = torch.Generator().manual_seed(5)
    R = torch.nn.functional.normalize(torch.randn(N_RAND_DIRS, d, generator=g), dim=1)

    base = torch.zeros(len(layers), Hn)
    normL = torch.zeros(n, len(layers), Hn)
    normN = torch.zeros(n, len(layers), Hn)
    dA = torch.zeros(n, len(layers), Hn)
    A0s = torch.zeros(len(layers), Hn)
    Wset = torch.zeros(2, len(sets), n, d)                       # context halves x head sets x words x d
    for ci, (s, p) in enumerate(ctx):
        X1 = torch.tensor([s[:p + 17]], device=dev)
        V0, A0 = C.run(model, X1, p, layer, None, layers)
        A0s += A0[0].cpu()
        Vr, _ = C.run(model, X1.expand(N_RAND_DIRS, -1), p, layer, delta * R.to(dev), layers)
        base += C.head_writes(model, layers, {m: Vr[m] - V0[m] for m in layers}).norm(dim=-1).mean(0).cpu()
        for j0 in range(0, n, a.batch):
            j = list(range(j0, min(n, j0 + a.batch)))
            X = X1.expand(len(j), -1)
            w = [ev[k] for k in j]
            VL, AL = C.run(model, X, p, layer, delta * D["later"][w].to(dev), layers)
            WL = C.head_writes(model, layers, {m: VL[m] - V0[m] for m in layers})      # (B, layers, H, d)
            normL[j] += WL.norm(dim=-1).cpu()
            dA[j] += (AL - A0).cpu()
            for si, hs in enumerate(sets):
                Wset[ci % 2, si, j] += sum(WL[:, li[m], h] for m, h in hs).cpu()
            VN, _ = C.run(model, X, p, layer, delta * D["now"][w].to(dev), layers)
            normN[j] += C.head_writes(model, layers, {m: VN[m] - V0[m] for m in layers}).norm(dim=-1).cpu()
        if (ci + 1) % 6 == 0:
            say(f"    P40 context {ci + 1}/{len(ctx)}")
    k = len(ctx)
    base, A0s = base / k, A0s / k
    selL, selN, dA = (normL / k / base).numpy(), (normN / k / base).numpy(), (dA / k).numpy()
    A0n = A0s.numpy()

    def over(arr, hs):
        return np.mean([arr[:, li[m], h] for m, h in hs], 0)

    rng = np.random.default_rng(0)
    res = {"n_words": n, "n_contexts": k, "layers": [layer, L - 1]}

    def cmp(name, arr):
        t = over(arr, top)
        r = np.mean([over(arr, dr) for dr in draws], 0)
        m, ci_ = mean_ci(t - r, rng)
        res[name] = {"top8": float(t.mean()), "random8": float(r.mean()), "diff": [m, float(ci_[0]), float(ci_[1])]}
        return ci_[0] > 0

    a_ok = cmp("exact_sel_later", selL)
    cmp("exact_sel_now", selN)
    c_ok = cmp("attention_change", dA)
    res["clean_attention"] = {"top8": float(np.mean([A0n[li[m], h] for m, h in top])),
                              "random8": float(np.mean([[A0n[li[m], h] for m, h in dr] for dr in draws])),
                              "uniform": float(np.mean([1.0 / (p + 11) for _, p in ctx]))}
    dp = {(m, h): s for m, h, s, _ in p39.get("top8_heads", [])}
    res["per_head"] = [[int(m), int(h), float(selL[:, li[m], h].mean()), dp.get((m, h)),
                        float(dA[:, li[m], h].mean()), float(A0n[li[m], h])] for m, h in top]

    # identity: readout of every held-out word vs each set's summed write. Corrected Dec 8 (Sol): the first run
    # ranked each word's write among all writes (columns, the reverse question); P40b as registered ranks each
    # write's own word among all readouts (rows). Both are reported; only the registered one decides P40b.
    U = readout_vectors(model, [ids[e] for e in ev]).float()
    Wall = Wset.sum(0)
    reg, rev = zip(*[C.identity_ranks(Wall[si], U) for si in range(len(sets))])
    for key, pct in (("identity_percentile", reg), ("identity_percentile_reverse", rev)):
        t, r = pct[0], np.mean(pct[1:], 0)
        m, ci_ = mean_ci(t - r, rng)
        res[key] = {"top8": float(t.mean()), "random8": float(r.mean()), "diff": [m, float(ci_[0]), float(ci_[1])]}
    x = res["identity_percentile"]
    b_ok = bool(x["top8"] >= 0.70 and x["diff"][1] > 0)
    xs = []
    for si in range(len(sets)):
        A_, B_ = (torch.nn.functional.normalize(Wset[h, si], dim=1) for h in (0, 1))
        xs.append(float(((A_ @ B_.T).argmax(1) == torch.arange(n)).float().mean()))
    res["cross_context_top1"] = {"top8": xs[0], "random8": float(np.mean(xs[1:])), "chance": 1.0 / n}
    res["holds"] = {"P40a": bool(a_ok), "P40b": b_ok, "P40c": bool(c_ok)}
    return res


def report(tag, r, say):
    say(f"\n== {tag} ==  ({r['n_words']} held-out words x {r['n_contexts']} contexts, heads in layers {r['layers'][0]}-{r['layers'][1]})")
    for key, lab in (("exact_sel_later", "P40a exact selectivity, later push"), ("exact_sel_now", "     exact selectivity, now push  "),
                     ("identity_percentile", "P40b rank of the pushed word      "),
                     ("identity_percentile_reverse", "     reverse ranking (descriptive) "), ("attention_change", "P40c attention change, lags 5-16  ")):
        x = r[key]
        m, lo, hi = x["diff"]
        fmt = "{:.3f}" if key == "attention_change" else ("{:.0%}" if key.startswith("identity") else "{:.2f}x")
        say(f"  {lab}: top 8 {fmt.format(x['top8'])}, random 8 {fmt.format(x['random8'])} "
            f"(difference {m:+.4f} [{lo:+.4f}, {hi:+.4f}])")
    ca = r["clean_attention"]
    say(f"  clean attention to the pushed position from 5-16 tokens later: top 8 {ca['top8']:.3f}, random 8 "
        f"{ca['random8']:.3f}, uniform {ca['uniform']:.3f}")
    cc = r["cross_context_top1"]
    say(f"  identity across context halves (top-1): top 8 {cc['top8']:.0%}, random 8 {cc['random8']:.0%}, chance {cc['chance']:.0%}")
    say("  per head (exact sel / direct-path sel / attention change / clean attention): " + ", ".join(
        f"L{m}H{h} {s:.2f}x/{'-' if q is None else f'{q:.2f}x'}/{da:+.3f}/{a0:.3f}" for m, h, s, q, da, a0 in r["per_head"]))
    say("  " + "  ".join(f"{k}: {'holds' if v else 'does not hold'}" for k, v in r["holds"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(olz.MODELS))
    ap.add_argument("--mqc2", default=os.path.join("..", "MathematicalQualiaClaude2"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--passages", type=int, default=32)
    ap.add_argument("--steer_passages", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.runs, a.dtype = os.path.join(a.runs, "smoke"), "float32"
    os.makedirs(a.runs, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)
        with open(os.path.join(a.runs, "circuitlens_log.txt"), "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say("P40, the relay heads on a real push. " + time.strftime("%Y-%m-%d %H:%M"))
    say(PREDICTIONS)
    say("Scoring fix, Dec 8 2026 after the first run (Sol): P40b is now scored as registered (each write's own word ranked\n"
        "  among all readouts). The first run ranked each word's write among all writes (the reverse question); that is\n"
        "  still printed, as descriptive. P40a and P40c are unchanged.")
    tally = {"P40a": [], "P40b": [], "P40c": []}
    tags = [("smoke", "smoke0")] if a.smoke else [(m, olz.MODELS.get(m, m.split("/")[-1])) for m in a.models.split(",")]
    for mid, tag in tags:
        try:
            t0 = time.time()
            model, ids, D, ctx, layer, c, top, p39 = setup(mid, tag, a, say)
            r = p40(model, ids, D, ctx, layer, c, top, p39, a, say)
            if not a.smoke:
                json.dump(r, open(os.path.join(a.runs, tag, "p40.json"), "w"), indent=1)
            say(f"[{tag}] done in {(time.time() - t0) / 60:.0f} min")
            report(tag, r, say)
            for k_, v in r["holds"].items():
                tally[k_].append(v)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            say(f"[{tag}] FAILED: {e!r}\n{traceback.format_exc()}")
        open(os.path.join(a.runs, "circuitlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    say("\n== verdicts (each needs two of three models) ==")
    for k_, v in tally.items():
        say(f"  {k_}: {sum(v)} of {len(v)} -> {'HOLDS' if sum(v) >= 2 else 'DOES NOT HOLD'}")
    open(os.path.join(a.runs, "circuitlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
