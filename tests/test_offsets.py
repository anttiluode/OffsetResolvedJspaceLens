"""Checks (CPU, about a minute):
  1. every offset slice equals the true Jacobian d h_L[t] / d h_l[t - tau], checked against finite
     differences on a tiny random Qwen3 (an independent method; the model's norms run in float32,
     so the step is 1e-4 and the tolerance 0.5%)
  2. weighted slices = (128 - tau) / 128 x the unweighted ones; half A holds only even passages
  3. the mixture cosine formula used by P32 equals the direct cosine
  4. partial Spearman: finds a planted relation and removes a controlled one
  5. a zero push changes nothing; a push at position p does not change outputs before p
    python tests/test_offsets.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import offsetlens  # noqa: E402
from ol.offsets import extract, BINS, broad_weight  # noqa: E402
from ol import analysis as an  # noqa: E402
from ol import steer as st  # noqa: E402
from ol.model_io import parts, out_tensor, replace_out  # noqa: E402

model, ctx, *_ = offsetlens.smoke_setup()
model = model.double()
d = model.config.hidden_size
layers = [2, 5]
tout = 111
tot, A, n, nA = extract(model, ctx[:2], layers, rows=8, touts=(tout,), log=lambda s: None)
nb = len(BINS)


def fd_column(layer, s, j, eps=1e-4):
    """Finite-difference column j of d h_L[tout] / d h_layer[s] (h_layer = input to block `layer`)."""
    base, lays, emb, _, _ = parts(model)
    ids = torch.tensor([ctx[0][:tout + 1]])
    res = []
    for sign in (1, -1):
        outs = []

        def push(m, i, o):
            h = out_tensor(o).clone()
            h[0, s, j] += sign * eps
            return replace_out(o, h)
        hk = lays[layer - 1].register_forward_hook(push) if layer > 0 else None
        hk2 = lays[-1].register_forward_hook(lambda m, i, o: outs.append(out_tensor(o)[0, tout].clone()))
        with torch.no_grad():
            base(input_ids=ids, use_cache=False)
        hk2.remove()
        if hk:
            hk.remove()
        res.append(outs[0])
    return (res[0] - res[1]) / (2 * eps)


# passage 0 alone (half A, n_A = 1): its slices are acc_A
worst = 0.0
for k, l in enumerate(layers):
    for b, (lo, hi) in enumerate(BINS[:3]):
        for j in (0, 7, 19):
            col = sum(fd_column(l, tout - tau, j) for tau in range(lo, hi + 1))
            got = A[k, nb + b, :, j].double()
            worst = max(worst, float((got - col).abs().max() / (col.abs().max() + 1e-12)))
assert worst < 5e-3, worst
print(f"1. offset slices match finite differences (worst relative error {worst:.1e}): ok")

for k in range(len(layers)):
    assert torch.allclose(A[k, 0], broad_weight(0) * A[k, nb + 0])
    assert torch.allclose(A[k, 1], broad_weight(1) * A[k, nb + 1])
assert n == 2 and nA == 1 and not torch.allclose(tot, A)
print("2. weighted = (128 - tau)/128 x unweighted; half A = even passages only: ok")

rng = np.random.default_rng(0)
nv, rv, vv = (an.unit(rng.standard_normal((50, 16))) for _ in range(3))
for phi in (0.3, 1.2, -2.0):
    direct = (an.unit(np.cos(phi) * nv + np.sin(phi) * rv) * vv).sum(1)
    formula = an._mix_cos((nv * vv).sum(1), (rv * vv).sum(1), (nv * rv).sum(1), phi)
    assert np.allclose(direct, formula, atol=1e-6)
print("3. P32 mixture cosine formula: ok")

x = rng.standard_normal(2000)
y = x + 0.5 * rng.standard_normal(2000)
assert an.partial_spearman(x, y, []) > 0.8
z = rng.standard_normal(2000)
y2 = z + 0.1 * rng.standard_normal(2000)
x2 = z + 0.1 * rng.standard_normal(2000)
assert an.partial_spearman(x2, y2, []) > 0.9 and abs(an.partial_spearman(x2, y2, [z])) < 0.1
print("4. partial Spearman: ok")

m32, *_ = offsetlens.smoke_setup()
ids = ctx[0]
p = 40
X = torch.tensor([ids[:p + 17]])
tid = torch.tensor([5])
base = st._logp(m32, X, p, tid)
zero = st._logp(m32, X, p, tid, 2, torch.zeros(1, d))
assert torch.allclose(base, zero)
seen = {}
h = m32.model.layers[-1].register_forward_hook(lambda m, i, o: seen.__setitem__("h", out_tensor(o).clone()))
st._logp(m32, X, p, tid)
h0 = seen["h"]
st._logp(m32, X, p, tid, 2, torch.ones(1, d))
h1 = seen["h"]
h.remove()
assert torch.allclose(h0[:, :p], h1[:, :p]) and not torch.allclose(h0[:, p:], h1[:, p:])
print("5. steering: zero push is a no-op, a push at p leaves earlier positions untouched: ok")

# 6. resume: a run that dies after 4 contexts and is restarted gives the same lens as an unbroken run
import tempfile  # noqa: E402
m6, ctx6, *_ = offsetlens.smoke_setup()
ck = os.path.join(tempfile.mkdtemp(), "ck.pt")
ref = extract(m6, ctx6, [3], rows=16, log=lambda s: None)


def dies(s):
    if "context 4/" in s:
        raise KeyboardInterrupt


try:
    extract(m6, ctx6, [3], rows=16, ckpt=ck, log=dies, save_every=2)
except KeyboardInterrupt:
    pass
again = extract(m6, ctx6, [3], rows=16, ckpt=ck, log=lambda s: None, save_every=2)
assert torch.allclose(ref[0], again[0], atol=1e-6) and ref[2:] == again[2:]
print("6. a stopped extraction resumes from its checkpoint and gives the same lens: ok")
