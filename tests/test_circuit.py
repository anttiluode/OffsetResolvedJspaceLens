"""Checks for ol/circuit.py (CPU, seconds), on a tiny random Qwen3 with grouped value heads:
  1. eager attention rows sum to 1; a zero push changes neither the values nor the attention
  2. the exact head writes add up: summed over heads, W_O applied to the value change equals the change of the
     o_proj input pushed through o_proj, for a one-token step where attention to p is exactly 1
  3. away from the push layer, the exact writes are close to the direct-path ones (ol/ov.py) for a tiny push
    python tests/test_circuit.py
"""
import os
import sys

import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ol import circuit as C  # noqa: E402
from ol import heads as H  # noqa: E402

torch.manual_seed(0)
cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                               num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, head_dim=8)
model = transformers.Qwen3ForCausalLM(cfg).double().eval()
for p in model.parameters():
    p.requires_grad_(False)
C.use_eager(model)
layer, p = 2, 10
layers = list(range(layer, 5))
X = torch.randint(0, 64, (2, p + 17))

V0, A0 = C.run(model, X, p, layer, None, layers)
Vz, Az = C.run(model, X, p, layer, torch.zeros(2, 32, dtype=torch.float64), layers)
o = model(input_ids=X, use_cache=False, output_attentions=True)
assert torch.allclose(o.attentions[3].sum(-1), torch.ones_like(o.attentions[3].sum(-1)))
assert all(torch.equal(V0[m], Vz[m]) for m in layers) and torch.equal(A0, Az)
print("1. attention rows sum to 1; a zero push changes nothing: ok")

vec = torch.randn(2, 32, dtype=torch.float64)
V1, _ = C.run(model, X, p, layer, vec, layers)
W = C.head_writes(model, layers, {m: V1[m] - V0[m] for m in layers})            # (B, layers, H, d)
X1 = X[:, :p + 1]
with torch.no_grad(), H.capture(model, layers) as c0:
    model(input_ids=X1[:, :1], use_cache=False)
# one-token sequence at position 0: attention to itself is exactly 1, so o_proj input = values
with torch.no_grad(), H.capture(model, [layer]) as ca, C.capture_v(model, [layer], 0) as va:
    model(input_ids=X1[:, :1], use_cache=False)
Wo = model.model.layers[layer].self_attn.o_proj.weight
z = ca[layer][:, 0]
v = va[layer]
full = z @ Wo.T
per = C.head_writes(model, [layer], {layer: v})[:, 0].sum(1)
assert torch.allclose(full, per, atol=1e-10)
print("2. per-head writes sum to the real o_proj output when attention is 1 (grouped value heads): ok")

from ol import ov  # noqa: E402
small = vec[:1] * 1e-6
Vs, _ = C.run(model, X[:1], p, layer, small, [layer])
V0s, _ = C.run(model, X[:1], p, layer, None, [layer])
ex = C.head_writes(model, [layer], {layer: Vs[layer] - V0s[layer]})[0, 0].norm(dim=-1).double()
# direct path at the push layer itself, with this position's RMS
with torch.no_grad():
    st = {}
    hk = model.model.layers[layer - 1].register_forward_hook(lambda m, i, o: st.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    model(input_ids=X[:1, :p + 1], use_cache=False)
    hk.remove()
h = st["h"][0, p]
rms = h.pow(2).mean().add(cfg.rms_norm_eps).sqrt()
# linearised RMSNorm: d(norm) = g * (u - h (h.u)/(d rms^2)) / rms
u = small[0] - h * (h @ small[0]) / (32 * rms ** 2)
dp = ov.head_gains(model, u[None], [layer])[0, :, 0].double() / rms
assert torch.allclose(ex, dp, rtol=1e-3), (ex, dp)
print("3. exact writes for a tiny push at the push layer equal the linearised direct path: ok")

# 4. identity scoring: rows = writes, columns = readouts; the registered ranking is per row
W = torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]])
U = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.05, 0.0], [0.0, 0.0, 1.0]])
reg, rev = C.identity_ranks(W, U)
# write 1 points almost at readout 0 and 1; its own readout (1) wins its row only if cos(w1,u1) > cos(w1,u0)
Cm = torch.nn.functional.normalize(W, dim=1) @ torch.nn.functional.normalize(U, dim=1).T
assert abs(reg[1] - float((Cm[1] < Cm[1, 1]).sum()) / 2) < 1e-9 and abs(rev[1] - float((Cm[:, 1] < Cm[1, 1]).sum()) / 2) < 1e-9
assert not (reg == rev).all(), (reg, rev)
print(f"4. identity is ranked along rows (write -> readouts) as registered; the reverse ranking differs here ({reg} vs {rev}): ok")
