"""Checks for ol/ov.py (CPU, seconds):
  1. head_gains equals each head's real write for a one-token input (attention weight 1), divided by the
     input RMS, including grouped key-value heads
  2. a head whose value map is built to read one direction is the most selective for it
    python tests/test_ov.py
"""
import os
import sys

import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ol import ov  # noqa: E402
from ol import heads as H  # noqa: E402

torch.manual_seed(0)
cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                               num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, head_dim=8)
model = transformers.Qwen3ForCausalLM(cfg).double().eval()
for p in model.parameters():
    p.requires_grad_(False)
lay = model.model.layers[0]
lay.input_layernorm.weight.copy_(torch.rand(32, dtype=torch.float64) + 0.5)

u = torch.randn(1, 32, dtype=torch.float64)
with torch.no_grad(), H.capture(model, [0]) as c:
    model(inputs_embeds=u[None], use_cache=False)
z = c[0][0, 0]                                            # o_proj input, head-major, one token
Wo = lay.self_attn.o_proj.weight
real = torch.stack([(Wo[:, h * 8:(h + 1) * 8] @ z[h * 8:(h + 1) * 8]).norm() for h in range(4)])
rms = u.pow(2).mean().add(cfg.rms_norm_eps).sqrt()
est = ov.head_gains(model, u, [0])[0, :, 0].double() / rms
assert torch.allclose(est, real, rtol=1e-4), (est, real)
print("1. direct-path gains match the real head writes (norm gain folded in, grouped value heads): ok")

d = torch.randn(32, dtype=torch.float64)
d = d / d.norm()
Wv = model.model.layers[2].self_attn.v_proj.weight
Wv[8:16] = torch.outer(torch.randn(8, dtype=torch.float64), d / model.model.layers[2].input_layernorm.weight) * 3
S = ov.selectivity(model, d[None].float(), [1, 2, 3])[:, :, 0]
best = divmod(int(S.argmax()), 4)
assert best[0] == 1 and best[1] in (2, 3), (best, S)
print(f"2. a head built to read one direction is the most selective for it ({float(S.max()):.1f}x): ok")
