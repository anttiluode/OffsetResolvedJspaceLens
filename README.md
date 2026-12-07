# Offset-resolved J-space lens

**Status: built and tested on tiny random models. Nothing has run on a real model yet.** The predictions
below were written before any real run.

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

- **Stop it any time and run the same command again.** The extraction checkpoints every 8 contexts, and finished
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
