"""Build every paper figure from committed results. Run from repo root: PYTHONPATH=. python paper/make_figs.py"""
import json, os, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results/souls_sim"; F = "paper/figs"; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})
C_B, C_A, C_C, C_G = "#C8551F", "#3F6FB0", "#8A6FB0", "#888888"
rng = np.random.default_rng(0)

def W(name):  # (bosses, fights)
    return np.array(json.load(open(f"{R}/eval_{name}.json"))["wins"], dtype=float).T

def boot(x, n=10000):  # CI over bosses of the mean
    i = rng.integers(0, x.shape[0], (n, x.shape[0])); m = x[i].mean(axis=(1, 2)) if x.ndim == 2 else x[i].mean(1)
    return np.percentile(m, [2.5, 97.5])

C_M = "#2E8B57"
arms = [("final_b_hybrid", "Final\nhybrid", C_B), ("final_b_instinct", "Final\ninstinct", C_B),
        ("final_a_hybrid", "Stage A\nhybrid", C_A), ("final_a_instinct", "Stage A\ninstinct", C_A)]
if os.path.exists(f"{R}/eval_final_c_instinct.json"):
    arms.insert(2, ("final_c_instinct", "+punish\ninstinct", C_C))
if os.path.exists(f"{R}/eval_final_m_instinct.json"):
    arms.insert(3, ("final_m_instinct", "Matched,\nno Bayes", C_M))
C_B2 = "#6E6E6E"
if os.path.exists(f"{R}/eval_final_b2_instinct.json"):
    arms.insert(2, ("final_b2_hybrid", "Seed 2\nhybrid", C_B2)); arms.insert(3, ("final_b2_instinct", "Seed 2\ninstinct", C_B2))

# Fig 2: win rate with CIs + per-fight curves
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})
for j, (k, lab, c) in enumerate(arms):
    x = W(k); m = x.mean(); lo, hi = boot(x)
    ax[0].bar(j, m, color=c, alpha=1.0 if "instinct" not in k else 0.55, width=0.7)
    ax[0].errorbar(j, m, yerr=[[m - lo], [hi - m]], color="k", capsize=3, lw=1)
    ax[0].text(j, hi + 0.03, f"{m:.2f}", ha="center", fontsize=8)
ax[0].set_xticks(range(len(arms))); ax[0].set_xticklabels([a[1].replace("\n", " ") for a in arms], fontsize=6, rotation=35, ha="right")
ax[0].set_ylabel("Win rate (48 unseen bosses)"); ax[0].set_ylim(0, 1); ax[0].set_title("(a) Win rate, 95% bootstrap CI")
curves = [("final_b_hybrid", "Final, hybrid", C_B, "-"), ("final_b_instinct", "Final, instinct", C_B, "--"),
          ("final_a_hybrid", "Stage A, hybrid", C_A, "-"), ("final_a_instinct", "Stage A, instinct", C_A, "--")]
if os.path.exists(f"{R}/eval_final_m_instinct.json"): curves.append(("final_m_instinct", "Matched no-Bayes, instinct", C_M, ":"))
for k, lab, c, ls in curves:
    x = W(k); m = x.mean(0); se = x.std(0) / np.sqrt(x.shape[0])
    f = np.arange(1, x.shape[1] + 1); ax[1].plot(f, m, ls, color=c, label=lab, marker="o", ms=2.5); ax[1].fill_between(f, m - se, m + se, color=c, alpha=0.12)
ax[1].set_xlabel("Fight number against the same boss"); ax[1].set_ylabel("Win rate"); ax[1].set_ylim(0, 1); ax[1].set_xticks(range(1, 9))
ax[1].set_title("(b) Across repeated fights (±1 s.e.)"); ax[1].legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
fig.savefig(f"{F}/winrates.pdf"); plt.close(fig)

# Fig 3: training curves
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2))
off = 0
for name, c, lab in [("final_a", C_A, "Stage A (40M)"), ("final_b", C_B, "Stage B (+40M, + Bayesian input)"), ("final_b2", C_B2, "Stage B$'$ (second seed)"), ("final_m", C_M, "Stage M (no Bayesian input)")]:
    if not os.path.exists(f"{R}/{name}.jsonl"): continue
    L = [json.loads(l) for l in open(f"{R}/{name}.jsonl") if l.startswith("{")]
    if name == "final_a": off0 = None
    s = np.array([d["steps"] for d in L]) / 1e6 + (0 if name == "final_a" else offA); hw = np.array([d["heldout_win"] for d in L]); dm = np.array([d["heldout_dmg"] for d in L])
    k = 5; sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
    ax[0].plot(s, hw, color=c, alpha=0.25, lw=0.7); ax[0].plot(s[k - 1:], sm(hw), color=c, label=lab)
    ax[1].plot(s, [d.get("diff", 0.7) for d in L], color=c)
    if name == "final_a": offA = s[-1]
ax[0].set_xlabel("Environment steps (M)"); ax[0].set_ylabel("Held-out win rate\n(stochastic policy)"); ax[0].legend(fontsize=6); ax[0].set_title("(a) Learning curves")
ax[1].set_xlabel("Environment steps (M)"); ax[1].set_ylabel("Boss difficulty"); ax[1].set_title("(b) Automatic curriculum")
fig.savefig(f"{F}/training.pdf"); plt.close(fig)

# Fig 4: Bayesian time-to-hit prior (population) and posterior after a read
sys.path.insert(0, "."); import torch
from souls_sim.sim import SoulsSim
s = SoulsSim(4, rules="v3", difficulty=0.8); s._gt_tables(); G = s._gt
e = np.arange(0, 60); Wm, Ws = G["Wm"].numpy()[:60], G["Ws"].numpy()[:60]
g = torch.Generator(); g.manual_seed(1234); P = s._boss_params(4096, g); Wd = P["wind"].flatten().numpy()
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2)); fig.subplots_adjust(wspace=0.35)
ax[0].hist(Wd[Wd < 90], bins=45, color=C_G, alpha=0.8, density=True); ax[0].set_xlabel("Wind-up length $d$ (frames, 30 Hz)"); ax[0].set_ylabel("$p(d)$")
ax[0].set_title("(a) Population prior $p(d)$, 4,096 bosses")
ax[1].plot(e, Wm, color=C_A, label="Unread move: $\\mathbb{E}[d-e\\mid d>e]$"); ax[1].fill_between(e, np.maximum(Wm - Ws, 0), Wm + Ws, color=C_A, alpha=0.15)
w_read = 24; ax[1].plot(e[:w_read + 1], w_read - e[:w_read + 1], color=C_B, label=f"Read move ($d={w_read}$): posterior mean")
ax[1].fill_between(e[:w_read + 1], np.maximum(w_read - e[:w_read + 1] - 1, 0), w_read - e[:w_read + 1] + 1, color=C_B, alpha=0.25)
ax[1].set_xlabel("Elapsed wind-up time $e$ (frames)"); ax[1].set_ylabel("Frames to release"); ax[1].legend(fontsize=6.5)
ax[1].set_title("(b) Predicted time to release (±1 SD)")
fig.savefig(f"{F}/prior.pdf"); plt.close(fig)

# Fig 5: timing accuracy + swing outcomes
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.1), gridspec_kw={"width_ratios": [1, 1.2]}); fig.subplots_adjust(wspace=0.45)
lab = ["Posterior,\nmove read", "Network aux.\nestimate", "Prior,\nmove unread"]; v = [1.4, 8.0, 8.5]
ax[0].barh(range(3), v, color=[C_B, C_A, C_G]); ax[0].set_yticks(range(3)); ax[0].set_yticklabels(lab, fontsize=7); ax[0].invert_yaxis()
for i, x in enumerate(v): ax[0].text(x + 0.2, i, f"{x:g}", va="center", fontsize=8)

ax[0].set_xlim(0, 11); ax[0].set_xlabel("Time-to-hit MAE (frames)"); ax[0].set_title("(a) When will the hit land?")
def swings(path):
    t = open(path).read().strip().splitlines()[-1]; import re
    return [float(re.search(k + r" ([0-9.]+)", t).group(1)) for k in ["hit", "rolled", "blocked", "whiff"]]
rows = [("Earlier\n(9 Dec)", [0.89, 0.04, 0.0, 0.0, 0.07])]
for nm, l in [("final_b_instinct", "Final\ninstinct"), ("final_b_hybrid", "Final\nhybrid")]:
    rows.append((l, swings(f"{R}/swings_{nm}.txt") + [0.0]))
cols = ["#B33A3A", C_B, C_A, "#BBBBBB", "#DDDDDD"]; names = ["hit", "rolled", "blocked", "out of reach", "not split"]
for i, (l, v) in enumerate(rows):
    left = 0
    for j, x in enumerate(v):
        ax[1].barh(i, x, left=left, color=cols[j], label=names[j] if i == 0 else None, edgecolor="white", lw=0.8); left += x
ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r[0] for r in rows], fontsize=7); ax[1].invert_yaxis(); ax[1].set_xlim(0, 1)
ax[1].set_xlabel("Share of boss swings"); ax[1].legend(fontsize=6, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02)); ax[1].set_title("(b) Outcome of each boss swing", pad=16)
fig.savefig(f"{F}/timing_swings.pdf"); plt.close(fig)

# Fig 6: human-likeness profile (log ratio agent / human)
sys.path.insert(0, "scripts"); from human_gap import feats, FEATS
H = feats(json.load(open("results/hl/footage_stats.json")))
lab = {"rolls_per_strike": "rolls\nper strike", "attacks_per_strike": "attacks\nper strike", "roll_lead_s": "roll\nlead", "punish_delay_s": "punish\ndelay",
       "attacks_per_opening": "attacks\nper opening", "idle_openings": "openings\nunused", "idle_frac": "time\nidle"}
fig, ax = plt.subplots(figsize=(6.6, 1.9))
for off_, (m, c) in zip([-0.2, 0.2], [("instinct", C_A), ("hybrid", C_B)]):
    d = [json.loads(l) for l in open(f"{R}/audit_final_b_{m}.txt") if l.startswith('{"mode"')][-1]
    A = dict(rolls_per_strike=d["rolls_per_strike"], attacks_per_strike=d["attacks_per_strike"], roll_lead_s=d["roll_lead_s"], punish_delay_s=d["punish_delay_s"],
             attacks_per_opening=d["attacks_per_opening"], idle_openings=d["openings_left"], idle_frac=d["idle_share"])
    r = [np.log(max(A[k], 1e-3) / H[k]) for k in FEATS]; gap = np.mean(np.abs(r))
    ax.bar(np.arange(len(FEATS)) + off_, r, width=0.38, color=c, label=f"final, {m} (gap {gap:.2f})")
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(FEATS))); ax.set_xticklabels([lab[k] for k in FEATS], fontsize=7)
ax.set_ylabel("log(agent / human)"); ax.legend(fontsize=7); ax.set_title("Play statistics relative to Elden Ring footage (0 = human)")
fig.savefig(f"{F}/human.pdf"); plt.close(fig)

# Deaths: reader saturation (a) and rehearsal between deaths (b, when run)
if os.path.exists(f"{R}/read_saturation.json"):
    S = json.load(open(f"{R}/read_saturation.json")); have = all(os.path.exists(f"{R}/eval_reh_{k}.json") for k in ("rehearse", "generic"))
    fig, ax = plt.subplots(1, 2 if have else 1, figsize=(6.6 if have else 3.4, 2.3)); ax = np.atleast_1d(ax)
    for f, c in ((1, C_B), (2, C_A), (3, C_M)):
        z = [x for x in S if x["fight"] == f]; xs = np.arange(30)
        ax[0].plot(xs + 1, [np.mean([x["known"] for x in z if x["swing"] == k]) for k in xs], "-", color=c, lw=1.3, label=f"fight {f} ({100 * np.mean([x['known'] for x in z]):.1f}%)")
    ax[0].set_xlabel("boss swing within the fight"); ax[0].set_ylabel("swings from moves already read"); ax[0].set_ylim(0, 1.03); ax[0].legend(fontsize=7, loc="lower right")
    ax[0].set_title("(a) Reader saturation")
    if have:
        for k, lab, c, ls in (("final_b_instinct", "no update", C_G, "--"), ("reh_generic", "practice, random bosses", C_A, "-"), ("reh_rehearse", "rehearse imagined boss", C_B, "-")):
            x = W(k); m = x.mean(0); se = x.std(0, ddof=1) / np.sqrt(len(x)); f = np.arange(1, 9)
            ax[1].plot(f, m, ls, color=c, marker="o", ms=2.5, lw=1.3, label=lab); ax[1].fill_between(f, m - se, m + se, color=c, alpha=0.15, lw=0)
        ax[1].set_xlabel("fight against the same boss"); ax[1].set_ylabel("win rate (instinct)"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=7, loc="lower right")
        ax[1].set_title("(b) Policy learning between deaths")
    fig.tight_layout(); fig.savefig(f"{F}/deaths.pdf"); plt.close(fig)
print("figures written")
