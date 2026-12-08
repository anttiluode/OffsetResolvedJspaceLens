"""Figures for the paper, from the run files in ../runs (python paper/figures.py from the repo root)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "runs"
OUT = os.path.join("paper", "fig")
os.makedirs(OUT, exist_ok=True)
M = ["Qwen3-1.7B", "SmolLM2-1.7B", "OLMo-2-1B"]
SHORT = {"Qwen3-1.7B": "Qwen3", "SmolLM2-1.7B": "SmolLM2", "OLMo-2-1B": "OLMo-2"}
COL = {"Qwen3-1.7B": "#d97b0f", "SmolLM2-1.7B": "#2f6fae", "OLMo-2-1B": "#3a8f3a"}
NOW, LATER, GREY = "#d97b0f", "#2f6fae", "#9a9a9a"
DEPTHS = np.round(np.linspace(0.10, 0.95, 12), 3)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def J(m, f):
    return json.load(open(os.path.join(R, m, f + ".json")))


# 1. the schedule
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for m in M:
    a = J(m, "analysis")
    share = np.array(a["share_of_lens_norm"])[:, 0]
    ax[0].plot(DEPTHS, share, "o-", ms=3, color=COL[m], label=SHORT[m])
    ax[1].plot(DEPTHS, a["p32_phi_deg_per_depth"], "o-", ms=3, color=COL[m])
ax[0].set(xlabel="relative depth", ylabel="share of the lens at $\\tau=0$", ylim=(0, 1))
ax[0].legend(frameon=False)
ax[1].set(xlabel="relative depth", ylabel="fitted mixing angle (deg)", ylim=(0, 90))
ax[1].text(0.97, 0.95, "90 = all later\n0 = all now", transform=ax[1].transAxes, ha="right", va="top", fontsize=7, color="#555")
fig.subplots_adjust(wspace=0.35)
fig.savefig(os.path.join(OUT, "schedule.pdf"))

# 2. P34 steering
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
x = np.arange(3)
for k, (lab, key) in enumerate((("next token", "next"), ("5-16 tokens later", "later"))):
    for i, (cond, c) in enumerate((("now", NOW), ("later", LATER), ("random", GREY))):
        v = [J(m, "steer")[f"{cond}_{key}"] for m in M]
        ax[k].bar(x + (i - 1) * 0.26, v, 0.25, color=c, label=cond if k == 0 else None)
    ax[k].set_xticks(x, [SHORT[m] for m in M])
    ax[k].set(title=lab, ylabel="lift (nats)")
ax[0].set_ylim(0, 6.8)
ax[0].legend(frameon=False, ncol=3, loc="upper right")
fig.subplots_adjust(wspace=0.35)
fig.savefig(os.path.join(OUT, "steer.pdf"))

# 3. P36 reach
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
P = np.array(J("Qwen3-1.7B", "p36")["profile_later"])
off = np.arange(1, 41)
for idx, c, lab in ((0, LATER, "push at depth 0.10"), (11, NOW, "push at depth 0.95")):
    y = P[idx, 1:41] / P[idx, 1:5].mean()
    ys = np.convolve(y, np.ones(5) / 5, mode="same")
    ax[0].plot(off[2:-2], ys[2:-2], color=c, label=lab)
ax[0].set(xlabel="tokens after the push", ylabel="lift / mean lift at 1-4", title="Qwen3, 'later' push (5-token average)", ylim=(0, 1.3))
ax[0].legend(frameon=False)
for m in M:
    Q = np.array(J(m, "p36")["profile_later"])
    ax[1].plot(DEPTHS, Q[:, 29:41].mean(1) / Q[:, 1:5].mean(1), "o-", ms=3, color=COL[m], label=SHORT[m])
ax[1].set(xlabel="push depth", ylabel="lift at 29-40 / lift at 1-4", ylim=(0, 1), title="reach")
ax[1].legend(frameon=False)
fig.subplots_adjust(wspace=0.35)
fig.savefig(os.path.join(OUT, "reach.pdf"))

# 4. P37 relay
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
ks = [1, 2, 4, 8, 16, 32]
for m in M:
    q = J(m, "p37")
    ax[0].plot(ks, [100 * q[f"top{k}_removed"] for k in ks], "o-", ms=3, color=COL[m], label=SHORT[m])
    ax[0].plot([8], [100 * q["random8_removed"]], "x", ms=6, color=COL[m])
ax[0].set_xscale("log", base=2)
ax[0].set_xticks(ks, [str(k) for k in ks])
ax[0].set(xlabel="heads restored (top $k$)", ylabel="% of delayed lift removed", ylim=(-5, 100))
ax[0].text(9.5, 5, "x: 8 random heads,\nsame layers", fontsize=7, color="#555")
ax[0].legend(frameon=False, loc="upper left")
nx = [100 * J(m, "p37c")["top8_share_of_attention_next_token"] for m in M]
dl = [100 * J(m, "p37b")["top8_removed_delayed"] for m in M]
ax[1].bar(x - 0.18, nx, 0.34, color=NOW, label="next token (attention part)")
ax[1].bar(x + 0.18, dl, 0.34, color=LATER, label="5-16 tokens later")
for i in range(3):
    ax[1].text(i - 0.18, nx[i] + 2, f"{nx[i]:.0f}", ha="center", fontsize=7)
    ax[1].text(i + 0.18, dl[i] + 2, f"{dl[i]:.0f}", ha="center", fontsize=7)
ax[1].set_xticks(x, [SHORT[m] for m in M])
ax[1].set(ylabel="% removed by the top 8", ylim=(0, 100))
ax[1].legend(frameon=False, loc="upper left", fontsize=7)
fig.subplots_adjust(wspace=0.4)
fig.savefig(os.path.join(OUT, "relay.pdf"))

# 5. P39/P40 weights and exact writes
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
for k, (lab, key) in enumerate((("'later' push", "exact_sel_later"), ("'now' push", "exact_sel_now"))):
    t = [J(m, "p40")[key]["top8"] for m in M]
    r = [J(m, "p40")[key]["random8"] for m in M]
    ax[k].bar(x - 0.18, t, 0.34, color=LATER if k == 0 else NOW, label="relay heads")
    ax[k].bar(x + 0.18, r, 0.34, color=GREY, label="random heads")
    ax[k].axhline(1, color="#555", lw=0.6, ls=":")
    ax[k].set_xticks(x, [SHORT[m] for m in M])
    ax[k].set(title=lab, ylim=(0, 2.9))
ax[0].set_ylabel("value change vs random push")
ax[0].legend(frameon=False, loc="upper left", fontsize=7)
key = "identity_percentile_reverse" if "identity_percentile_reverse" in J(M[0], "p40") else "identity_percentile"
t = [100 * J(m, "p40")[key]["top8"] for m in M]
r = [100 * J(m, "p40")[key]["random8"] for m in M]
ax[2].bar(x - 0.18, t, 0.34, color=LATER)
ax[2].bar(x + 0.18, r, 0.34, color=GREY)
ax[2].axhline(50, color="#555", lw=0.6, ls=":")
ax[2].set_xticks(x, [SHORT[m] for m in M])
ax[2].set(title="reverse ranking (first run)", ylabel="percentile", ylim=(0, 100))
for a_ in ax:
    a_.tick_params(axis="x", labelsize=7)
fig.subplots_adjust(wspace=0.45)
fig.savefig(os.path.join(OUT, "weights.pdf"))
print("figures written to", OUT)
