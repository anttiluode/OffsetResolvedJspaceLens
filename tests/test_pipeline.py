"""The real-run code path (not --smoke) on a fake MathematicalQualiaClaude2 folder and a tiny model:
word lists, passages, broad-lens sanity check, all stages, the report, resume, the cross-model test.
    python tests/test_pipeline.py
"""
import csv
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import offsetlens  # noqa: E402
import ol.model_io  # noqa: E402
from ol.jlens_ref import broad_lens  # noqa: E402

root = tempfile.mkdtemp()
mq = os.path.join(root, "MathematicalQualiaClaude2")
words = [f"word{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(48)]
anchors = [f"anch{chr(97 + i)}" for i in range(16)]


class Tok:
    def encode(self, s, add_special_tokens=False):
        return [int(x) for x in s.split()]


rng = np.random.default_rng(0)
texts = [" ".join(map(str, rng.integers(0, 64, 150))) for _ in range(4)]
os.makedirs(os.path.join(mq, "runs"))
json.dump({"eval_words": words, "anchors": anchors}, open(os.path.join(mq, "runs", "fingerprint_words.json"), "w"))
json.dump(texts, open(os.path.join(mq, "runs", "passages.json"), "w"))


def fake_load(mid, device, dtype, seed=None):
    m, *_ = offsetlens.smoke_setup(seed if seed is not None else int(mid.endswith("B")))
    return m, Tok()


ol.model_io.load = fake_load
offsetlens.steer_passages = lambda tok, ex, n, need: [list(map(int, rng.integers(0, 64, 120))) for _ in range(2)]
tags = {}
for s, tag in enumerate(["Fake-A", "Fake-B"]):
    os.makedirs(os.path.join(mq, "runs", tag))
    with open(os.path.join(mq, "runs", tag, "words_mid.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "token_id", "cat", "lap_turn_mid"])
        for i, x in enumerate(words + anchors):
            w.writerow([x, i, "", rng.random()])
    m, tok = fake_load("x", "cpu", "float32", s)
    J = broad_lens(m, [tok.encode(t)[:144] for t in texts])
    torch.save(J.half(), os.path.join(mq, "runs", tag, f"jlens_{tag}_broad_n4.pt"))
    tags[f"fake/{tag}"] = tag
offsetlens.MODELS.update(tags)
a = SimpleNamespace(models=",".join(tags), mqc2=mq, runs=os.path.join(root, "runs"), passages=4, rows=16,
                    steer_words=20, steer_passages=2, batch=8, no_steer=False, device="cpu", dtype="float32", smoke=False)
lines = []
say = lambda s="": lines.append(s)  # noqa: E731
F = {}
for mid, tag in tags.items():
    res, sr, F[tag] = offsetlens.run_model(mid, tag, a, say)
    offsetlens.report_model(tag, res, sr, say)
    assert res["sanity_cos_with_broad_lens"] and min(res["sanity_cos_with_broad_lens"]) > 0.8, res["sanity_cos_with_broad_lens"]
ok = offsetlens.cross_model(F, say)
print("\n".join(l for l in lines if "sum of the slices" in l or "P33" in l or "P31a" in l))
print("1. real-run path: word lists, passages, sanity vs the broad lens, all stages, report, cross-model: ok")
again = offsetlens.run_model(list(tags)[0], tags[list(tags)[0]], a, say)
assert any("already" in l for l in lines[-6:])
print("2. a rerun skips finished stages: ok")
shutil.rmtree(root)
