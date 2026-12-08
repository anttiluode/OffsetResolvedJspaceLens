"""Offset-resolved J-space lens: is the turn a changing mix of NOW and LATER? (P31-P34)

ONE command runs everything, for all three models, and can be stopped and restarted at any point
(the lens extraction checkpoints every 4 contexts; finished stages are skipped):

    python offsetlens.py                          # Qwen3-1.7B, SmolLM2-1.7B, OLMo-2-1B, then the cross-model test
    python offsetlens.py --models Qwen/Qwen3-1.7B # one model
    python offsetlens.py --smoke                  # tiny random model on CPU (plumbing)

Needs ../MathematicalQualiaClaude2 next to this repo (its word lists, passages, words_mid.csv, and the
broad lens for the sanity check). Results: runs/offsetlens_results.txt (+ runs/<model>/...).

Per model:
  1. extract    the J-lens split by token offset tau (0 | 1 | 2-4 | 5-16 | 17-48 | 49-95) at the 12 fingerprint
                depths, on the same 32 WikiText passages as the broad lens, two output positions each,
                halves = even / odd passages. The long part: 64 contexts x 128 backward passes.
  2. analyse    profiles (how much of the lens is now vs later at each depth, per position and in total;
                split-half reliability of every slice; agreement with the broad lens), P31, P32, fingerprints
  3. steer      P34 on held-out passages
Then P33 across the three models.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from ol.offsets import BINS, BIN_NAMES, TOUTS, extract
from ol import analysis as an
from ol import steer as st

MODELS = {"Qwen/Qwen3-1.7B": "Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
          "allenai/OLMo-2-0425-1B": "OLMo-2-1B"}
DEPTHS = np.round(np.linspace(0.10, 0.95, 12), 3)
STEER_DEPTH = 3                  # depth 0.332: layer 9 in Qwen, the source layer of the steering puzzle
MIN_GAIN = 0.02

PREDICTIONS = """Written before any real run (Dec 7 2026):
  P31a  A word's now/later angle (mean over the 12 depths, from half A of the passages) predicts how far
        its lens vector moves between depths (raw drift, from half B): partial Spearman > 0 with a 95%
        bootstrap interval above 0, controlling for token id (frequency), the later/now size ratio and the
        word's split-half reliability. In two of three models.
  P31b  The same for relational drift (how its cosines to 256 anchor words change between depths).
        Lap turn is reported, not scored.
  P32   A changing mix of two FIXED directions per word (its now- and later-directions averaged over 6
        training depths) predicts its lens vector at the 6 held-out depths better than (i) its single
        average direction and (ii) the same mix with another word's later-direction: mean cosine at least
        0.02 higher than both, 95% interval above 0. Mixing angle per depth fitted on the other half of
        the words. In two of three models.
  P33   Cross-model word identification from fingerprints rebuilt from that two-direction model keeps at
        least half the top-1 accuracy of the real journeys (change shape, mean over the six model pairs), and
        more than 1% top-1.
  P34   At depth 0.33, equal pushes: the now-direction beats the later-direction at the next token, AND the
        later-direction beats the now-direction 5-16 tokens later; both 95% intervals above 0. In two of
        three models."""


# ---------------------------------------------------------------------------------------------- inputs
def mqc2_words(mqc2, tag):
    fw = json.load(open(os.path.join(mqc2, "runs", "fingerprint_words.json")))
    ids, lap = {}, {}
    for r in csv.DictReader(open(os.path.join(mqc2, "runs", tag, "words_mid.csv"), encoding="utf-8")):
        w = r["word"].strip().lower()
        if w.isalpha() and w not in ids:
            ids[w] = int(r["token_id"])
            lap[w] = float(r["lap_turn_mid"])
    return fw["eval_words"], fw["anchors"], ids, lap


def lens_passages(mqc2, tok, n):
    texts = json.load(open(os.path.join(mqc2, "runs", "passages.json"), encoding="utf-8"))[:n]
    return texts, [tok.encode(t, add_special_tokens=False)[:max(TOUTS) + 1] for t in texts]


def steer_passages(tok, exclude, n, need):
    from datasets import load_dataset
    import random
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ex = set(exclude)
    paras = [t.strip() for t in ds["text"] if len(t.strip()) >= 1000 and not t.strip().startswith("=")
             and t.strip() not in ex]
    random.Random(7).shuffle(paras)
    out = []
    for t in paras:
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) >= need:
            out.append(ids)
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------------------------------------- stages
def stage_extract(model, ctx_ids, layers, a, out, tag, say):
    sp = os.path.join(out, "slices.pt")
    if os.path.exists(sp):
        say(f"[{tag}] offset lens already extracted: {sp}")
        return torch.load(sp)
    say(f"[{tag}] extracting the offset-resolved lens: {len(ctx_ids)} passages x {len(TOUTS)} output positions, "
        f"{model.config.hidden_size // a.rows} backward passes each, at layers {layers}")
    tot, A, n, nA = extract(model, ctx_ids, layers, rows=a.rows, ckpt=os.path.join(out, "extract_ckpt.pt"),
                            log=say)
    nb = len(BINS)
    nB = n - nA
    sl = {"JwA": (A[:, :nb] / nA).half(), "JwB": ((tot[:, :nb] - A[:, :nb]) / nB).half(),
          "Ju": (tot[:, nb:] / n).half(), "nA": nA, "nB": nB, "layers": layers}
    torch.save(sl, sp)
    ck = os.path.join(out, "extract_ckpt.pt")
    if os.path.exists(ck):
        os.remove(ck)
    say(f"[{tag}] saved {sp}")
    return sl


def stage_analyse(model, sl, tok_ids, n_eval, lap, broad, a, out, tag, say, eval_words):
    jp = os.path.join(out, "analysis.json")
    if os.path.exists(jp):
        say(f"[{tag}] analysis already done")
        return json.load(open(jp)), dict(np.load(os.path.join(out, "fingerprints_offset.npz")))
    from ol.model_io import readout_vectors
    U = readout_vectors(model, tok_ids)
    dev = next(model.parameters()).device
    say(f"[{tag}] word vectors for {n_eval} words + {len(tok_ids) - n_eval} anchors at 12 depths")
    W = an.word_vectors(sl, U, n_eval, dev, broad=broad, layers=sl["layers"], log=say)
    rng = np.random.default_rng(0)
    res = {"layers": list(map(int, sl["layers"]))}
    res["sanity_cos_with_broad_lens"] = W["sanity"].tolist() if len(W["sanity"]) else None
    res["split_half_per_bin"] = W["split_half"].tolist()
    res["share_of_lens_norm"] = (np.median(W["w_norm"] / W["w_norm"].sum(1, keepdims=True), 2)).tolist()
    res["strength_per_position"] = np.median(W["u_strength"], 2).tolist()
    res["median_angle_now_later_deg"] = np.degrees(np.median(W["theta_A"][:, :n_eval], 1)).tolist()
    res["median_log_ratio_later_now"] = np.median(W["ratio"][:, :n_eval], 1).tolist()
    freq = np.asarray(tok_ids[:n_eval], dtype=np.float64)
    lapv = np.array([lap.get(w, np.nan) for w in eval_words])
    r31 = an.p31(W, n_eval, freq, lapv, rng)
    for k in ("raw_drift", "rel_drift"):
        res[f"p31_{k}_rho"] = r31[k + "_rho"]
        res[f"p31_{k}_ci"] = list(map(float, r31[k + "_ci"]))
        res[f"p31_{k}_plain"] = r31[k + "_plain"]
    res["p31_lap_rho"] = r31.get("lap_rho")
    order = np.argsort(r31["theta"])
    res["smallest_angle_words"] = [eval_words[i] for i in order[:25]]
    res["largest_angle_words"] = [eval_words[i] for i in order[-25:][::-1]]
    scores, phis, still = an.p32(W, n_eval, rng)
    for k, v in scores.items():
        res[f"p32_{k}"] = float(v.mean())
    for other in ("single", "null_mixture", "neighbours"):
        m, ci = an.mean_ci(scores["mixture"] - scores[other], rng)
        res[f"p32_mixture_minus_{other}"] = [m, float(ci[0]), float(ci[1])]
    res["p32_phi_deg_per_depth"] = [float(np.degrees(phis[k])) for k in sorted(phis)]
    res["slice_stillness"] = still
    with open(os.path.join(out, "words_offset.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["word", "token_id", "angle_now_later_deg", "raw_drift_B", "relational_drift_B",
                     "log_later_now", "split_half", "lap_turn_mqc2", "p32_mixture", "p32_single"])
        for i, w in enumerate(eval_words):
            wr.writerow([w, tok_ids[i], f"{np.degrees(r31['theta'][i]):.2f}", f"{r31['raw_drift'][i]:.4f}",
                         f"{r31['rel_drift'][i]:.4f}", f"{W['ratio'][:, i].mean():.3f}",
                         f"{W['rel_full'][:, i].mean():.3f}", f"{lapv[i]:.4f}",
                         f"{scores['mixture'][i]:.4f}", f"{scores['single'][i]:.4f}"])
    say(f"[{tag}] fingerprints from the real, mixture, now and later journeys")
    F = an.fingerprints(W, n_eval)
    np.savez_compressed(os.path.join(out, "fingerprints_offset.npz"), **F)
    np.save(os.path.join(out, "now_later_unit_steerdepth.npy"),
            np.stack([W["now"][STEER_DEPTH], W["later"][STEER_DEPTH], W["full"][STEER_DEPTH]]).astype(np.float16))
    json.dump(res, open(jp, "w"), indent=1)
    return res, F


def stage_steer(model, tok_ids, eval_words, n_eval, sl, steer_ctx, a, out, tag, say):
    jp = os.path.join(out, "steer.json")
    if os.path.exists(jp):
        say(f"[{tag}] steering already done")
        return json.load(open(jp))
    dev = next(model.parameters()).device
    V3 = np.load(os.path.join(out, "now_later_unit_steerdepth.npy")).astype(np.float32)
    rng = np.random.default_rng(1)
    pick = rng.permutation(n_eval)
    calib, test = pick[:20], pick[20:20 + a.steer_words]
    layer = int(sl["layers"][STEER_DEPTH])
    ctx = [(ids, p) for ids in steer_ctx for p in (40, 80) if len(ids) >= p + st.LATE[1] + 1]
    say(f"[{tag}] steering at layer {layer}: {len(test)} words x {len(ctx)} contexts, directions {st.DIRS}")
    V = {"now": V3[0, test], "later": V3[1, test], "full": V3[2, test]}
    tids = np.array([tok_ids[i] for i in test])
    L, c, hn = st.run(model, ctx, layer, eval_words, tids, V, np.array([tok_ids[i] for i in calib]),
                      V3[2, calib], a.batch, dev, say)
    rng = np.random.default_rng(0)
    d0 = L["now"][:, 0] - L["later"][:, 0]
    dL = L["later"][:, 1] - L["now"][:, 1]
    r = {"layer": layer, "c": c, "h_norm": hn, "words": [eval_words[i] for i in test]}
    for name in st.DIRS:
        r[f"{name}_next"] = float(L[name][:, 0].mean())
        r[f"{name}_later"] = float(L[name][:, 1].mean())
    m0, ci0 = an.mean_ci(d0, rng)
    mL, ciL = an.mean_ci(dL, rng)
    r["now_minus_later_next"] = [m0, float(ci0[0]), float(ci0[1])]
    r["later_minus_now_5_16"] = [mL, float(ciL[0]), float(ciL[1])]
    np.savez_compressed(os.path.join(out, "steer_lifts.npz"), **{k: v for k, v in L.items()}, tids=tids)
    json.dump(r, open(jp, "w"), indent=1)
    return r


# ---------------------------------------------------------------------------------------------- report
def report_model(tag, res, sr, say):
    say(f"\n== {tag} ==")
    if res.get("sanity_cos_with_broad_lens"):
        say("  sum of the slices vs the broad lens (median cos per depth): "
            + " ".join(f"{x:.2f}" for x in res["sanity_cos_with_broad_lens"]))
    say("  split-half reliability per slice (median cos, mean over depths): "
        + "  ".join(f"{n} {x:.2f}" for n, x in zip(BIN_NAMES, np.mean(res["split_half_per_bin"], 0))))
    say("  depth  layer  share of the lens (|slice| / sum)                      pull per position (x1000)                "
        "angle now/later  mix angle")
    for k, d in enumerate(DEPTHS):
        sh = " ".join(f"{x:5.2f}" for x in res["share_of_lens_norm"][k])
        sp = " ".join(f"{1000 * x:6.2f}" for x in res["strength_per_position"][k])
        say(f"  {d:5.3f}  {res['layers'][k]:5d}  {sh}   {sp}   {res['median_angle_now_later_deg'][k]:6.1f}       "
            f"{res['p32_phi_deg_per_depth'][k]:6.1f}")
    say(f"     (slices: {', '.join(BIN_NAMES)}; mix angle 0 = all now, 90 = all later)")
    s = res["slice_stillness"]
    say("  how much each slice turns: mean cos between neighbouring depths / between the first and last depth: "
        + "   ".join(f"{k} {v[0]:.2f} / {v[1]:.2f}" for k, v in s.items()))
    for k, lab in (("raw_drift", "P31a raw drift"), ("rel_drift", "P31b relational drift")):
        ci = res[f"p31_{k}_ci"]
        say(f"  {lab}: partial rho {res[f'p31_{k}_rho']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  (plain {res[f'p31_{k}_plain']:+.3f})")
    if res.get("p31_lap_rho") is not None:
        say(f"  (lap turn, descriptive: partial rho {res['p31_lap_rho']:+.3f})")
    say("  smallest now/later angle: " + ", ".join(res["smallest_angle_words"][:20]))
    say("  largest now/later angle:  " + ", ".join(res["largest_angle_words"][:20]))
    say("  P32 mean cos at held-out depths: " + "  ".join(
        f"{k} {res['p32_' + k]:.3f}" for k in ("mixture", "single", "null_mixture", "neighbours", "now_only", "later_only")))
    for o in ("single", "null_mixture", "neighbours"):
        m, lo, hi = res[f"p32_mixture_minus_{o}"]
        say(f"     mixture - {o}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    if sr:
        say(f"  P34 steering at layer {sr['layer']} (dose c={sr['c']}): lift in nats, next token / mean of 5-16 later")
        for n in st.DIRS:
            say(f"     {n:7s} {sr[n + '_next']:+.3f} / {sr[n + '_later']:+.4f}")
        m, lo, hi = sr["now_minus_later_next"]
        say(f"     now - later at the next token: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        m, lo, hi = sr["later_minus_now_5_16"]
        say(f"     later - now 5-16 tokens later: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def verdicts(res, sr):
    v = {}
    for k, name in (("raw_drift", "P31a"), ("rel_drift", "P31b")):
        v[name] = res[f"p31_{k}_ci"][0] > 0
    a1, b1 = res["p32_mixture_minus_single"], res["p32_mixture_minus_null_mixture"]
    v["P32"] = a1[0] >= MIN_GAIN and a1[1] > 0 and b1[0] >= MIN_GAIN and b1[1] > 0
    if sr:
        v["P34"] = sr["now_minus_later_next"][1] > 0 and sr["later_minus_now_5_16"][1] > 0
    return v


def cross_model(F, say):
    from itertools import permutations
    tags = list(F)
    say("\n== P33: identify the exact word in another model (change shape, top-1 %) ==")
    kinds = {"real journey": lambda f: an.change_shape(f["real"]),
             "two-direction mixture": lambda f: an.change_shape(f["mixture"]),
             "now slice only": lambda f: an.change_shape(f["now"]),
             "later slice only": lambda f: an.change_shape(f["later"]),
             "now + later (timing)": lambda f: an.zfeat(np.concatenate([an.change_shape(f["now"]),
                                                                        an.change_shape(f["later"])], 1)),
             "one depth (0.564)": lambda f: an.zfeat(f["real"][:, 6].astype(np.float32))}
    X = {k: {t: fn(F[t]) for t in tags} for k, fn in kinds.items()}
    n = len(next(iter(F.values()))["real"])
    say(f"  {n} candidate words; chance {100 / n:.3f}%")
    res = {}
    for k in kinds:
        vals = [an.top1(X[k][A], X[k][B]) for A, B in permutations(tags, 2)]
        res[k] = float(np.mean(vals))
        say(f"  {k:24s} " + "  ".join(f"{x:5.1f}" for x in vals) + f"   mean {res[k]:.2f}")
    ok = res["two-direction mixture"] >= 0.5 * res["real journey"] and res["two-direction mixture"] > 1.0
    say(f"  P33: mixture {res['two-direction mixture']:.2f} vs half of real {0.5 * res['real journey']:.2f} (and > 1%) -> "
        f"{'HOLDS' if ok else 'DOES NOT HOLD'}")
    return ok


# ---------------------------------------------------------------------------------------------- main
def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if smoke:
        model, ctx_ids, eval_words, anchors, tok_ids, lap, steer_ctx, broad = smoke
    else:
        from ol.model_io import load
        say(f"\n[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        eval_words, anchors, ids, lap = mqc2_words(a.mqc2, tag)
        tok_ids = [ids[w] for w in eval_words + anchors]
        texts, ctx_ids = lens_passages(a.mqc2, tok, a.passages)
        say(f"[{tag}] {len(ctx_ids)} lens passages (MathematicalQualiaClaude2's, tokens min {min(map(len, ctx_ids))})")
        bl = [f for f in os.listdir(os.path.join(a.mqc2, "runs", tag)) if f.startswith(f"jlens_{tag}_broad") and f.endswith(".pt")]
        broad = torch.load(os.path.join(a.mqc2, "runs", tag, bl[0])) if bl else None
        if broad is None:
            say(f"[{tag}] (no broad lens in {a.mqc2}/runs/{tag}: the sanity check is skipped)")
        steer_ctx = None
    L = len(model.model.layers)
    layers = [int(round(f * (L - 1))) for f in DEPTHS]
    sl = stage_extract(model, ctx_ids, layers, a, out, tag, say)
    n_eval = len(eval_words)
    res, F = stage_analyse(model, sl, tok_ids, n_eval, lap, broad, a, out, tag, say, eval_words)
    del broad
    if steer_ctx is None and not a.no_steer:
        steer_ctx = steer_passages(tok, texts, a.steer_passages, 80 + st.LATE[1] + 1)
    sr = None if a.no_steer else stage_steer(model, tok_ids, eval_words, n_eval, sl, steer_ctx, a, out, tag, say)
    say(f"[{tag}] done in {(time.time() - t0) / 60:.0f} min")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res, sr, F


def smoke_setup(seed=0):
    import transformers
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                                   num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    g = np.random.default_rng(seed)
    ctx = [list(map(int, g.integers(0, 64, 144))) for _ in range(4)]
    words = [f"w{i}" for i in range(48)]
    anchors = [f"a{i}" for i in range(16)]
    tok_ids = list(range(64))
    lap = {w: float(g.random()) for w in words}
    steer_ctx = [list(map(int, g.integers(0, 64, 120))) for _ in range(2)]
    return model, ctx, words, anchors, tok_ids, lap, steer_ctx, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--mqc2", default=os.path.join("..", "MathematicalQualiaClaude2"))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--passages", type=int, default=32)
    ap.add_argument("--rows", type=int, default=16, help="identity rows per backward pass (memory)")
    ap.add_argument("--steer_words", type=int, default=200)
    ap.add_argument("--steer_passages", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no_steer", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    lines = []
    if a.smoke:
        a.runs = os.path.join(a.runs, "smoke")
    os.makedirs(a.runs, exist_ok=True)
    live = os.path.join(a.runs, "offsetlens_log.txt")

    def say(s=""):
        print(s, flush=True)
        lines.append(s)
        with open(live, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    say("Offset-resolved J-space lens. " + time.strftime("%Y-%m-%d %H:%M"))
    say(PREDICTIONS)
    if a.smoke:
        a.rows, a.steer_words, a.batch, a.dtype = 16, 20, 8, "float32"
        F = {}
        res_all = {}
        for s in (0, 1):
            tag = f"smoke{s}"
            res, sr, F[tag] = run_model("smoke", tag, a, say, smoke=smoke_setup(s))
            report_model(tag, res, sr, say)
            res_all[tag] = verdicts(res, sr)
        say(f"  smoke verdicts: {res_all}")
        cross_model(F, say)
        return
    missing = [p for p in [os.path.join(a.mqc2, "runs", "fingerprint_words.json"), os.path.join(a.mqc2, "runs", "passages.json")]
               if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Needs MathematicalQualiaClaude2 next to this repo (or --mqc2 path). Missing: {missing}")
    tally, F = {}, {}
    for mid in a.models.split(","):
        tag = MODELS.get(mid, mid.split("/")[-1])
        try:
            res, sr, F[tag] = run_model(mid, tag, a, say)
        except Exception as e:                      # keep going with the other models; rerun resumes
            import traceback
            say(f"[{tag}] FAILED: {e!r}\n{traceback.format_exc()}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        report_model(tag, res, sr, say)
        for k, v in verdicts(res, sr).items():
            tally.setdefault(k, []).append(v)
        os.makedirs(a.runs, exist_ok=True)
        open(os.path.join(a.runs, "offsetlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    say("\n== verdicts (each needs two of three models) ==")
    for k, v in tally.items():
        say(f"  {k}: {sum(v)} of {len(v)} -> {'HOLDS' if sum(v) >= 2 else 'DOES NOT HOLD'}")
    if len(F) > 1:
        cross_model(F, say)
    open(os.path.join(a.runs, "offsetlens_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(a.runs, "offsetlens_results.txt"))


if __name__ == "__main__":
    main()
