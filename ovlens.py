"""P39: is the relay in the heads' weights? Weights only, no generation, about a minute per model.
Needs runs/<model>/slices.pt, steer.json and p37.json (offsetlens.py and nextlens.py done first).

    python ovlens.py
    python ovlens.py --smoke        # tiny random model on CPU

For each head at or after the push layer: how strongly does its value-output map pass on the "later" lens
direction (and the "now" one), compared with the same head on random directions? Are the 8 P37 relay heads
more selective for "later" than layer-matched random heads? Results: runs/ovlens_results.txt and
runs/<model>/p39.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import offsetlens as olz
import nextlens as nl
from ol import ov
from ol.analysis import mean_ci

N_DRAWS = 20

PREDICTIONS = """Written before any run (Dec 8 2026, after P37c was seen):
  P39  Weights only, direct path. For each head at or after the push layer: the norm of W_O,h W_V,h applied
       to the "later" lens direction at depth 0.33 (input-norm gain folded in where the model has one), divided
       by the same head's mean on random directions ("selectivity"). The 8 P37 heads have higher mean
       selectivity for "later" than 8 layer-matched random heads (mean of 20 draws); 95% interval (bootstrap over
       the held-out half of the words) of the difference above 0. In two of three models.
  P39b (descriptive) The same for the "now" direction; each P37 head's percentile among the heads of its own
       layer; and whether the P37 heads favour "later" over "now" more than random heads do.
  If P39 fails, the relay is more likely in where the heads look (query-key) than in what they pass on."""


def p39(model, layer, D, top, ev, Hn, say):
    L = model.config.num_hidden_layers
    layers = list(range(layer, L))
    S = {k: ov.selectivity(model, D[k][ev], layers).numpy() for k in ("later", "now")}   # (layers, Hn, N)
    li = {m: i for i, m in enumerate(layers)}

    def mean_over(hs, k):
        return np.mean([S[k][li[m], h] for m, h in hs], 0)                                # (N,)

    rng = np.random.default_rng(0)
    draws = [nl.matched_random(top, Hn, 200 + t) for t in range(N_DRAWS)]
    res = {"n_words": len(ev), "layers": [layer, L - 1]}
    for k in ("later", "now"):
        t = mean_over(top, k)
        r = np.mean([mean_over(dr, k) for dr in draws], 0)
        m, ci = mean_ci(t - r, rng)
        res[f"top8_{k}"] = float(t.mean())
        res[f"random8_{k}"] = float(r.mean())
        res[f"top_minus_random_{k}"] = [m, float(ci[0]), float(ci[1])]
    tr = mean_over(top, "later") / mean_over(top, "now")
    rr = np.mean([mean_over(dr, "later") / mean_over(dr, "now") for dr in draws], 0)
    m, ci = mean_ci(tr - rr, rng)
    res["ratio_later_now_top8"] = float(tr.mean())
    res["ratio_later_now_random8"] = float(rr.mean())
    res["ratio_top_minus_random"] = [m, float(ci[0]), float(ci[1])]
    per = []
    for m_, h in top:
        row = S["later"][li[m_]].mean(1)                                                   # mean over words, per head
        per.append([int(m_), int(h), float(row[h]), float((row < row[h]).sum() / (Hn - 1))])
    res["top8_heads"] = per
    res["mean_percentile_in_layer"] = float(np.mean([p[3] for p in per]))
    allm = S["later"].mean(2)
    best = np.dstack(np.unravel_index(np.argsort(-allm, axis=None)[:8], allm.shape))[0]
    res["most_selective_heads_later"] = [[int(layers[i]), int(h), float(allm[i, h])] for i, h in best]
    res["holds"] = bool(res["top_minus_random_later"][1] > 0)
    return res


def report(tag, r, say):
    say(f"\n== {tag} ==  ({r['n_words']} held-out words, heads in layers {r['layers'][0]}-{r['layers'][1]})")
    for k in ("later", "now"):
        m, lo, hi = r[f"top_minus_random_{k}"]
        say(f"  selectivity for {k:5s}: P37 top 8 {r[f'top8_{k}']:.2f}x, layer-matched random 8 {r[f'random8_{k}']:.2f}x "
            f"(difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}])")
    m, lo, hi = r["ratio_top_minus_random"]
    say(f"  later/now ratio: top 8 {r['ratio_later_now_top8']:.2f}, random 8 {r['ratio_later_now_random8']:.2f} "
        f"(difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}])")
    say("  P37 heads (later selectivity, percentile within their layer): "
        + ", ".join(f"L{m}H{h} {s:.2f}x {p:.0%}" for m, h, s, p in r["top8_heads"])
        + f"; mean percentile {r['mean_percentile_in_layer']:.0%} (chance 50%)")
    say("  most selective heads for later, any layer: "
        + ", ".join(f"L{m}H{h} {s:.2f}x" for m, h, s in r["most_selective_heads_later"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(olz.MODELS))
    ap.add_argument("--mqc2", default=os.path.join("..", "MathematicalQualiaClaude2"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
    os.makedirs(a.runs, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)
        with open(os.path.join(a.runs, "ovlens_log.txt"), "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say("P39, the relay heads' weights. " + time.strftime("%Y-%m-%d %H:%M"))
    say(PREDICTIONS)
    tally = []
    tags = [("smoke", "smoke0")] if a.smoke else [(m, olz.MODELS.get(m, m.split("/")[-1])) for m in a.models.split(",")]
    for mid, tag in tags:
        try:
            if a.smoke:
                model = olz.smoke_setup(0)[0]
                d, Hn = model.config.hidden_size, model.config.num_attention_heads
                g = torch.Generator().manual_seed(1)
                D = {k: torch.randn(40, d, generator=g) for k in ("later", "now")}
                layer, top, ev = 3, [(3, 0), (4, 1), (5, 2), (6, 3), (7, 0), (4, 2), (5, 1), (6, 0)], list(range(20, 40))
            else:
                from ol.model_io import load
                say(f"\n[{tag}] loading {mid}")
                model, tok = load(mid, a.device, a.dtype)
                out = os.path.join(a.runs, tag)
                sl = torch.load(os.path.join(out, "slices.pt"))
                sj = json.load(open(os.path.join(out, "steer.json")))
                p37 = json.load(open(os.path.join(out, "p37.json")))
                eval_words, anchors, idmap, _ = olz.mqc2_words(a.mqc2, tag)
                words = [w for w in sj["words"] if w in idmap]
                ids = [idmap[w] for w in words]
                layer, Hn = int(sj["layer"]), model.config.num_attention_heads
                D = nl.directions(model, sl, olz.STEER_DEPTH, ids)
                top = [(m, h) for m, h, _ in p37["top_heads"][:nl.K_MAIN]]
                ev = list(range(len(ids) // 2, len(ids)))                # the half P37 did not select heads on
            r = p39(model, layer, D, top, ev, Hn, say)
            if not a.smoke:
                json.dump(r, open(os.path.join(a.runs, tag, "p39.json"), "w"), indent=1)
            report(tag, r, say)
            tally.append(r["holds"])
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            say(f"[{tag}] FAILED: {e!r}\n{traceback.format_exc()}")
    say(f"\n== verdict (needs two of three models) ==\n  P39: {sum(tally)} of {len(tally)} -> "
        f"{'HOLDS' if sum(tally) >= 2 else 'DOES NOT HOLD'}")
    open(os.path.join(a.runs, "ovlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
