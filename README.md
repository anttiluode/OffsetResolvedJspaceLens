# Offset-resolved J-space lens

**Status: run on Qwen3-1.7B, SmolLM2-1.7B and OLMo-2-1B (Dec 7-8 2026). P31a and P34 hold, P31b and P32 fail, P33
passes by its rule but for the wrong reason. See Results.** The predictions below were written before the run.

## The question

In [MathematicalQualiaClaude2](https://github.com/anttiluode/MathematicalQualiaClaude2), things held still across
depth and "thought" words turned, and the way words turn identified them across models. The lens behind all of it
is

```
J_l = E_p  sum_{tau >= 0}  d h_{L, p+tau} / d h_{l, p}
```

It **adds up** a word's pull on the output *now* (tau = 0, the next token) and at *every later position*
(tau >= 1). So each word's lens vector is a mix:

```
v_w(l) = now_w(l) + later_w(l)
```

If the two point in different directions and their balance shifts with depth, the averaged vector swings between
them and looks like it turns. This repo splits the lens by offset and asks whether that mix explains the turn.

The slices: tau = 0 | 1 | 2–4 | 5–16 | 17–48 | 49–95, at the 12 fingerprint depths (0.10 … 0.95), on the same 32
WikiText passages as the broad lens. One backward pass from one output position gives every offset at once.
Each slice is kept two ways, as Sol asked:

- **weighted:** its share of the original broad lens (which has fewer sources at long offsets), so the six slices
  add up to the broad lens (offsets above 95, about 6% of its weight, are left out)
- **per position:** the average pull of one position at that offset, so "later dominates" can't come just from
  adding more terms

Halves A and B (even and odd passages) give independent estimates.

## Results (Dec 8 2026)

Full report: `runs/offsetlens_results.txt`. The summed slices match the broad lens closely from the middle of the
network on (cos 0.90-1.00), less well at the first depths (0.49-0.80: the dropped offsets above 95 and the two
output positions per passage). The real-journey fingerprints reproduce MathematicalQualiaClaude2's (change shape,
mean top-1 16.5% here vs 19.0% there; one depth 93.4% vs 93.7%).

**What held**

- **The lens is a now/later blend whose balance moves with depth, the same way in all three models.** The share of the
  lens that is "now" (the next token) rises from 0.19 / 0.25 / 0.27 at depth 0.10 to 0.85 / 0.80 / 0.72 at depth 0.95
  (Qwen / SmolLM2 / OLMo); the fitted mixing angle goes from 81 / 67 / 59 degrees (mostly later) to 10 / 17 / 17 (mostly
  now). Per position, the pull on far offsets collapses with depth (Qwen, offsets 49-95: about 150x weaker at the last
  depth than at the first), while the pull on the next token falls only about 3x. Early layers write for later; late
  layers write for now.
- **Now and later are nearly orthogonal early on** (median angle 87 / 90 / 88 degrees at depth 0.10) and converge
  deeper (60-70 / 48 / 58 degrees).
- **P34 holds, 3 of 3: the two directions do different things.** Equal pushes at depth 0.33 on held-out text: the
  now-direction wins at the next token by +3.17 / +1.22 / +1.39 nats; the later-direction wins 5-16 tokens later by
  +0.19 / +0.52 / +0.24 nats. The now-push barely persists (+0.04 nats later in SmolLM2 and OLMo); a random push does
  nothing. At this layer, "say it now" and "make it come up later" are separate directions. Fair caveat: each slice is
  the averaged gradient of its own target, so this is partly a validation of the decomposition at a real dose on new
  text, not a surprise.
- **Which words have different now and later directions:** the smallest angles are content words (kids, research,
  teachers, options, images, funding); the largest are *the, them, they, him, that, those*, numbers (*one, two, ten,
  eight*), code tokens (*elif, isinstance*) and word pieces (*dis, lik, beg, con*). Words whose appearance is decided by
  topic point the same way now and later; words decided by grammar or local form do not.

**What failed**

- **P32 fails (1 of 3): the turn is not a cross-fade of two fixed directions.** A changing mix of each word's fixed
  now- and later-directions beats its single direction by only +0.024 / +0.017 / +0.014 (needed 0.02), and simple
  interpolation between neighbouring depths beats the mix by 0.15-0.18. Each slice turns on its own: first-to-last-depth
  cosine is 0.16 / 0.09 / 0.11 for "now" alone and 0.06 / 0.03 / 0.04 for "later" alone, about as much as their sum.
  The depth rotation is real geometry inside each channel, not a mixing artefact. (A word's own later-direction does
  matter: swapping in another word's makes the mix 0.05-0.09 worse.)
- **P31: the now/later angle barely predicts which words turn.** Raw drift: partial rho +0.041 [+0.001, +0.077] /
  +0.102 / -0.003, so P31a "holds" 2 of 3 only by the letter, with tiny effects. Relational drift: -0.068 / +0.155 /
  +0.009, so P31b fails, with opposite signs in two models. The plain correlations (0.17-0.33 for raw drift) mostly vanish
  under the controls, most likely because noisy words have both large angles and large drift.

**P33: passes by its rule, but the test was wrong.** Fingerprints rebuilt from the two-direction model identify the
word in another model *better* than the real journeys (47.2% vs 16.5% top-1). That cannot mean the mixture captures the
journey; it predicts held-out depths poorly (above). In the mixture, every word's change between depths comes from
two *fixed* directions plus one mixing schedule shared by all words, so its "change shape" is static geometry in
disguise, and static geometry identifies words at 93%. The lesson cuts back into MathematicalQualiaClaude2's P19:
**cross-model identification from change shape can be reproduced, and exceeded, by words that do no word-specific
moving at all**, only two fixed directions each and a shared depth schedule. MathematicalQualiaClaude2 already found that
a word's own position explains 76-86% of the change variance. So P19 shows that models share a geometry and a schedule.
It is not, by itself, evidence that each word does its own computation across depth.

**Reading:** the lens has two channels, "now" and "later", with a depth schedule shared by all three models (early
layers write for later, late layers for now), and pushing them causally does different things. The 70-degree turn is
not explained by that schedule; both channels rotate on their own. Whether individual words do their own computation
across depth is still open, and the fingerprint result alone can't settle it. The test that can is the context-labelled
one: the same word in two matched scenes.

## Next tests on the same lenses: `nextlens.py` (P35-P38, pre-registered Dec 8 2026, before any run)

No lens is rebuilt: it reads each model's `slices.pt` and `steer.json` from last night's run. One command, about
1.5-2 hours for all three models (untimed); finished tests are skipped on a rerun.

```
python3.13 tests\test_next.py
python3.13 nextlens.py
```

- **P35, free generation (is "later" really "later"?).** One push at the last prompt token (depth 0.33, P34's dose),
  then 40 greedy tokens. The "later" push must make the word appear *only after the first 4 tokens* more often than a
  random push and than no push, and make it appear *within the first 4* less often than the "now" push. All three
  95% intervals (over words) above 0, in two of three models.
- **P36, depth as time horizon (the theta-sequence analogy).** The "later" direction pushed at each of the 12 depths,
  each at the same fraction of that layer's |h|. The centre of the lift over offsets 1-40 must move closer as the push
  gets deeper: Spearman(depth, centre) <= -0.6 and the slope's 95% interval below 0, in two of three models.
- **P37, the relay heads (Sol).** Which attention heads carry the "later" push from its position to later tokens?
  Heads are ranked on 100 words by gradient attribution, then tested on the other 100 by really restoring their
  no-push outputs at the positions after the push. Restoring the top 8 must remove at least 30% of the delayed lift
  (outputs 5-16 after the push), and more than 8 random heads from the same layers (95% interval above 0), in two of
  three models. Restoring every head after the pushed layer removes 100% by construction (MLPs act per position);
  that's checked in the tests and reported as the ceiling.
- **P38, matched scenes (the loom question).** 48 stories in pairs that differ only in the material of a thrown object
  (foam / stone, paper / steel, sponge / brick, ...). The material appears early; about 60 tokens later the story
  reaches "... and the window", scored as log p(" shattered into pieces.") - log p(" was not even scratched."). The P37
  heads' outputs are swapped between the two versions at every position after the material word. The swap must move
  the score at least 20% of the way to the other version, more than 8 layer-matched random heads (95% interval over
  pairs above 0). Only pairs the model already tells apart count (hard - soft > 0.5 nats). In two of three models.
  Swapping every head in every layer reproduces the other version exactly (tested).

**Added Dec 8, while the run above was going, before any of its results were seen (Neon and Sol):**

- **P35b, the pure "later" push.** The "later" direction with its "now" component projected out (`later_perp`,
  same dose). It must appear within the first 4 tokens less often than plain "later", and appear only after them more
  often than a random push; both 95% intervals above 0, in two of three models.
- **P37b (descriptive).** The top 8 heads and 8 layer-matched random heads restored *from the pushed position itself
  onward*, measuring both horizons. Restoring only after the push protects the next token by causality, so on its own
  it says nothing about whether the heads prefer the delayed horizon; this does.

These run as extra stages: after `git pull`, the same `python3.13 nextlens.py` skips P35-P38 and runs only these.

Tests (`tests/test_next.py`, all pass): restoring every head after the push removes the delayed effect exactly and
leaves the pushed position untouched; swapping every head reproduces the other scene exactly; gradient attribution
matches real single-head restoring (correlation 1.000 on a tiny model); a zero push leaves generation unchanged and
the push touches only the prompt pass; word matching works by token id or whole word.

## Predictions (written before any real run, Dec 7 2026)

- **P31a:** a word's now/later angle (mean over the 12 depths, from half A) predicts how far its lens vector moves
  between depths (**raw drift**, from half B, so noise can't make both look large together). Partial Spearman > 0,
  95% bootstrap interval above 0, controlling for token id (frequency), the later/now size ratio and the word's
  split-half reliability. In two of three models.
- **P31b:** the same for **relational drift** (how its cosines to 256 anchor words change). Lap turn is reported,
  not scored. The three turning measures stay separate.
- **P32:** the real test of the two-direction idea (fixing the tautology Neon and Sol pointed out: at one depth the
  sum lies in the plane of its parts by construction). Each word gets two **fixed** directions, its now- and
  later-directions averaged over 6 training depths. One mixing angle per held-out depth is fitted on the other half
  of the words. The mix must predict the word's lens vector at the 6 held-out depths at least 0.02 (mean cosine)
  better than (i) its single average direction and (ii) the same mix with **another word's** later-direction, with
  95% intervals above 0. In two of three models.
- **P33:** fingerprints rebuilt from that two-direction model identify the exact word in another model with at least
  half the top-1 accuracy of the real journeys (change shape, mean of the six model pairs) and more than 1%.
- **P34 (the behavioural check):** at depth 0.33 (Qwen layer 9, the layer of the steering puzzle), push with a
  word's now-direction or its later-direction, same size, at one position of held-out text. The now-direction must
  win at the next token **and** the later-direction must win 5–16 tokens later, both 95% intervals above 0. In two of
  three models.

Also reported: how much of the lens is now vs later at each depth (total and per position), the fitted mixing angle
at each depth (0° = all now, 90° = all later), how much each slice turns on its own compared with their sum
(Gemini's sharper version of the question), split-half reliability of every slice, agreement of the summed slices
with the broad lens, the words with the smallest and largest now/later angle, and fingerprints from the now and
later slices alone and together ("timing" fingerprints).

## Run it: one command

It needs MathematicalQualiaClaude2 next to it (word lists, the 32 passages, `words_mid.csv`, and the broad lens for
the sanity check). Otherwise pass `--mqc2 path`.

```
cd d:\anttiluode
git clone https://github.com/anttiluode/OffsetResolvedJspaceLens
cd OffsetResolvedJspaceLens
python3.13 tests\test_offsets.py
python3.13 offsetlens.py
```

The last line runs everything: Qwen3-1.7B, SmolLM2-1.7B, OLMo-2-1B, then the cross-model test. My estimate is 5–6
hours on the 3060, untimed. Most of it is the extraction, 64 contexts × 128 backward passes per model; the log prints
an ETA after every context.

- **Stop it any time and run the same command again.** The extraction checkpoints every 4 contexts, and finished
  stages are skipped. If one model fails, the run logs the error and goes on to the next.
- **Disk:** the checkpoint needs about 10 GB while a model extracts (deleted afterwards); each model keeps a 1.8 GB
  `slices.pt` (git-ignored). RAM: about 5 GB for the accumulators.
- **Output:** `runs\offsetlens_results.txt` (the report), `runs\offsetlens_log.txt` (live log), and per model
  `analysis.json`, `steer.json`, `words_offset.csv` (every word's angle, drifts, ratio, reliability, lap turn)
  and `fingerprints_offset.npz`.

## Tests (pass on CPU here)

- `tests/test_offsets.py`: every offset slice equals the true Jacobian, checked against finite differences (an
  independent method; worst error 0.14%); the weighting and the halves; the P32 mixture formula; partial Spearman;
  a steering push is a no-op at zero and never touches earlier positions; a stopped extraction resumes to the
  identical lens.
- `tests/test_pipeline.py`: the real-run path end to end on a fake MathematicalQualiaClaude2 folder, including the
  broad-lens sanity check (the summed slices match a reference broad lens at cos 0.96–0.99) and a rerun that skips
  finished stages.
- `python3.13 offsetlens.py --smoke`: the whole thing on two tiny random models.

## Known limits

- Each passage gives two output positions (111 and 143). The broad lens averaged over all of them, so the slices are
  noisier than the broad lens. The split-half table shows how much, slice by slice.
- The now-slice includes the residual skip path (the identity from layer l straight to the output at the same
  position). That is part of the mechanism being tested, not a nuisance, but it means a word can look still simply
  because the skip path dominates. The size ratio is a control in P31 for this reason.

Built by Claude (Opus 5.5) for Antti Luode, with the design fixes from Sol (ChatGPT) and Neon (Gemini), December 7
2026.
