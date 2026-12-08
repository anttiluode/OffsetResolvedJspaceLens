"""Checks for nextlens.py (CPU, seconds), on a tiny random Qwen3:
  1. restoring every head at and after the pushed layer, at positions after the push, removes the delayed
     effect exactly, and leaves the output at the pushed position exactly as pushed
  2. swapping every head in every layer after the differing token makes a scene score exactly like the other
     scene (MLPs work one position at a time, so attention is the only road)
  3. gradient attribution ranks single heads like real restoring does
  4. a pushed greedy generation with a zero push equals the plain one; the push touches only the prompt pass
  5. first_hit finds a word by token id or as a whole word in the decoded text
    python tests/test_next.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import offsetlens  # noqa: E402
import nextlens  # noqa: E402
from ol import heads as H  # noqa: E402

model, ctx, *_ = offsetlens.smoke_setup()
model = model.double()
d, L, Hn = model.config.hidden_size, model.config.num_hidden_layers, H.n_heads(model)
layer, p = 3, 20
X = torch.tensor([ctx[0][:p + 17]]).expand(3, -1)
tids = torch.tensor([5, 9, 30])
g = torch.Generator().manual_seed(0)
vec = torch.randn(3, d, generator=g, dtype=torch.float64) * 2
layers = list(range(layer, L))

with torch.no_grad():
    b0 = H.logp_profile(model, X, p, tids, 16)
    with H.push(model, layer, p, vec):
        b1 = H.logp_profile(model, X, p, tids, 16)
    with H.capture(model, layers) as clean:
        model(input_ids=X[:1], use_cache=False)
    with H.push(model, layer, p, vec), H.patch(model, [(m, h) for m in layers for h in range(Hn)], clean, p + 1):
        b2 = H.logp_profile(model, X, p, tids, 16)
assert (b1 - b0)[:, 1:].abs().max() > 1e-4
assert torch.allclose(b2[:, 1:], b0[:, 1:], atol=1e-9) and torch.allclose(b2[:, 0], b1[:, 0], atol=1e-12)
print("1. restoring all heads after the push removes the delayed effect exactly; the pushed position keeps its push: ok")

item = nextlens.smoke_pairs()[0]
with torch.no_grad():
    sa = [float(H.seq_logp(model, torch.tensor([item[k][0]]), item["break"][2])) for k in ("break", "intact")]
    sb = [float(H.seq_logp(model, torch.tensor([item[k][1]]), item["break"][2])) for k in ("break", "intact")]
    src = {}
    for k in ("break", "intact"):
        with H.capture(model, list(range(L))) as c:
            model(input_ids=torch.tensor([item[k][1]]), use_cache=False)
        src[k] = dict(c)
    sw = []
    for k in ("break", "intact"):
        with H.patch(model, [(m, h) for m in range(L) for h in range(Hn)], src[k], item["q"] + 1):
            sw.append(float(H.seq_logp(model, torch.tensor([item[k][0]]), item["break"][2])))
assert abs(sa[0] - sb[0]) > 1e-6 and np.allclose(sw, sb, atol=1e-9), (sa, sb, sw)
print("2. swapping every head after the differing token reproduces the other scene exactly: ok")

# 3. attribution vs real restoring, single heads
small = vec * 0.05
with H.push(model, layer, p, small), H.grad_taps(model, layers) as taps:
    D = nextlens.delayed(H.logp_profile(model, X, p, tids, 16)).sum()
    gs = torch.autograd.grad(D, [taps[m][1] for m in layers])
dh = H.head_dim(model)
est, real = [], []
with torch.no_grad():
    with H.push(model, layer, p, small):
        D1 = nextlens.delayed(H.logp_profile(model, X, p, tids, 16)).sum()
    for m, gr in zip(layers, gs):
        diff = (clean[m] - taps[m][0])[:, p + 1:]
        per = (diff * gr[:, p + 1:]).reshape(3, -1, Hn, dh).sum((0, 1, 3))
        for h in range(Hn):
            est.append(float(per[h]))
            with H.push(model, layer, p, small), H.patch(model, [(m, h)], clean, p + 1):
                real.append(float(nextlens.delayed(H.logp_profile(model, X, p, tids, 16)).sum() - D1))
r = np.corrcoef(est, real)[0, 1]
assert r > 0.9, r
print(f"3. gradient attribution vs real single-head restoring: correlation {r:.3f}: ok")

X1 = torch.tensor([ctx[0][:p + 1]])
base = H.greedy(model, X1, 10)
with H.push(model, layer, p, torch.zeros(1, d, dtype=torch.float64)):
    z = H.greedy(model, X1, 10)
calls = []
with H.push(model, layer, p, vec[:1]):
    hk = model.model.layers[layer - 1].register_forward_hook(lambda m, i, o: calls.append(o[0].shape[1] if isinstance(o, tuple) else o.shape[1]))
    H.greedy(model, X1, 5)
    hk.remove()
assert torch.equal(base, z) and calls[0] == p + 1 and all(c == 1 for c in calls[1:])
print("4. zero push = plain generation; only the prompt pass reaches the pushed position: ok")


class Tok:
    def decode(self, ids):
        return " ".join({1: "The", 2: "Cat", 3: "sat", 4: "cats"}.get(i, "x") for i in ids)


assert nextlens.first_hit(Tok(), [1, 3, 2, 3], "cat", 99) == 3
assert nextlens.first_hit(Tok(), [1, 4, 3], "cat", 99) == 0
assert nextlens.first_hit(None, [1, 7, 3], "cat", 7) == 2
print("5. first_hit: token id or whole word, not inside another word: ok")
