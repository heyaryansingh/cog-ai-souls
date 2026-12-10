"""Publication-style figures for the talk (one panel each, sans-serif, labelled axes with units, 95% CIs, n stated).
Run from repo root: PYTHONPATH=. python paper/talk/make_slide_figs.py  -> paper/talk/sfig/*.png"""
import json, os, io, re, sys, contextlib, runpy
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path("paper/analysis.py")
plt.rcdefaults()
R = "results/souls_sim"; O = "paper/talk/sfig"; os.makedirs(O, exist_ok=True); rng = np.random.default_rng(0)
INK, MUT, GRID = "#222222", "#666666", "#E5E5E5"
C_F, C_F2, C_A, C_M, C_G, C_R = "#D55E00", "#F0A672", "#0072B2", "#009E73", "#8C8C8C", "#B33A3A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.linewidth": 0.9,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 11,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2.0, "errorbar.capsize": 4})


def W(name): return np.array(json.load(open(f"{R}/{name}.json"))["wins"], float).T


def ci(v, n=10000):
    i = rng.integers(0, len(v), (n, len(v))); return np.percentile(v[i].mean(1), [2.5, 97.5])


def save(fig, name): fig.savefig(f"{O}/{name}.png"); plt.close(fig); print("wrote", name)


def note(ax, t, x=0.99, y=0.97, ha="right"): ax.text(x, y, t, transform=ax.transAxes, ha=ha, va="top", fontsize=10.5, color=MUT)


# ---- win rates with 95% CI
arms = [("eval_final_b_hybrid", "Final\nhybrid", C_F), ("eval_final_b_instinct", "Final\ninstinct", C_F2)]
if os.path.exists(f"{R}/eval_final_m_instinct.json"): arms.append(("eval_final_m_instinct", "Matched ctrl.\ninstinct", C_M))
arms += [("eval_final_c_instinct", "Punish\nfine-tune", "#B9A0D0"), ("eval_final_a_hybrid", "Stage A\nhybrid", C_A), ("eval_final_a_instinct", "Stage A\ninstinct", "#7FB3D9")]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for j, (k, lab, c) in enumerate(arms):
    v = W(k).mean(1); m = v.mean(); lo, hi = ci(v)
    ax.bar(j, m, 0.66, color=c, edgecolor="none"); ax.errorbar(j, m, yerr=[[m - lo], [hi - m]], color=INK, lw=1.3, capthick=1.3)
    ax.text(j, hi + 0.025, f"{m:.2f}", ha="center", fontsize=11)
ax.set_xticks(range(len(arms))); ax.set_xticklabels([a[1] for a in arms]); ax.set_ylim(0, 1); ax.set_ylabel("Win rate (fraction of fights)")
ax.xaxis.grid(False); note(ax, "n = 48 unseen bosses × 8 fights\nerror bars: 95% bootstrap CI over bosses"); save(fig, "win")

# ---- per-fight curves
fig, ax = plt.subplots(figsize=(6.0, 3.8))
cur = [("eval_final_b_hybrid", "Final, hybrid", C_F, "-"), ("eval_final_b_instinct", "Final, instinct", C_F, "--"),
       ("eval_final_a_hybrid", "Stage A, hybrid", C_A, "-"), ("eval_final_a_instinct", "Stage A, instinct", C_A, "--")]
if os.path.exists(f"{R}/eval_final_m_instinct.json"): cur.insert(2, ("eval_final_m_instinct", "Matched ctrl., instinct", C_M, ":"))
for k, lab, c, ls in cur:
    x = W(k); m = x.mean(0); se = x.std(0, ddof=1) / np.sqrt(x.shape[0]); f = np.arange(1, x.shape[1] + 1)
    ax.plot(f, m, ls, color=c, marker="o", ms=4, label=lab); ax.fill_between(f, m - se, m + se, color=c, alpha=0.12, lw=0)
ax.set_xlabel("Fight number against the same boss"); ax.set_ylabel("Win rate"); ax.set_ylim(0, 1); ax.set_xticks(range(1, 9))
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=10.5); ax.set_title("bands: ±1 s.e. over n = 48 bosses", fontsize=10.5, color=MUT, loc="left"); save(fig, "fights")

# ---- ablations: dot + CI
A = json.load(open("paper/analysis.json"))["ablations"]
rows = [("full (no ablation)", "None (final policy)"), ("Bayesian inputs zeroed", r"Bayesian input $(\hat\tau,\hat\sigma)$ zeroed"),
        ("Bayes only for read moves", "Bayesian input only for read moves"), ("noise SD 16 frames", r"Noise on $\hat\tau$, SD 16 frames (0.53 s)"),
        ("Bayes channel set to prior (as if unread)", "Bayesian input set to prior (as if unread)"),
        ("population prior only (reader zeroed)", "Prior only (reader zeroed)"),
        ("reader time-to-hit zeroed", r"Reader countdown $\tau^R$ zeroed"), ("reader features zeroed", "All reader features zeroed")]
rows = [r for r in rows if r[0] in A]
fig, ax = plt.subplots(figsize=(6.3, 3.9))
for j, (k, lab) in enumerate(rows):
    e = A[k]; c = C_F if j == 0 else (C_A if e["perm_p"] > 0.05 else C_G)
    ax.plot(e["ci"], [j, j], color=c, lw=2.4, solid_capstyle="butt"); ax.plot(e["win"], j, "o", color=c, ms=7)
    ax.text(1.02, j, f"{e['win']:.3f}" + ("" if j == 0 else ("   p<1e-4" if e["perm_p"] < 1e-4 else f"   p={e['perm_p']:.2f}")), va="center", fontsize=10.5,
            transform=ax.get_yaxis_transform(), color=INK)
ax.axvline(A["full (no ablation)"]["win"], color=C_F, ls=":", lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows])
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Win rate, frozen final policy (instinct), 95% CI"); ax.yaxis.grid(False)
ax.set_title("n = 48 unseen bosses × 4 fights; p: paired permutation test vs. none", fontsize=10.5, color=MUT, loc="left"); save(fig, "abl")

# ---- noise dose-response
nz = [k for k in A if k.startswith("noise")]; xs = [0] + [int(k.split()[2]) for k in nz]
m_ = np.array([A["full (no ablation)"]["win"]] + [A[k]["win"] for k in nz]); lo = np.array([A["full (no ablation)"]["ci"][0]] + [A[k]["ci"][0] for k in nz])
hi = np.array([A["full (no ablation)"]["ci"][1]] + [A[k]["ci"][1] for k in nz])
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.errorbar(xs, m_, yerr=[m_ - lo, hi - m_], marker="o", color=C_A, ms=6); ax.set_ylim(0, 1); ax.set_xticks(xs)
ax.set_xlabel(r"Gaussian noise SD added to $\hat\tau$ (frames)"); ax.set_ylabel("Win rate (95% CI)"); note(ax, "all p ≥ 0.21 vs. no noise", y=0.12); save(fig, "noise")

# ---- prior: histogram and predicted time-to-release
import torch
from souls_sim.sim import SoulsSim
s = SoulsSim(4, rules="v3", difficulty=0.8); s._gt_tables(); GT = s._gt
e = np.arange(0, 60); Wm, Ws = GT["Wm"].numpy()[:60], GT["Ws"].numpy()[:60]
g = torch.Generator(); g.manual_seed(1234); P = s._boss_params(4096, g); Wd = P["wind"].flatten().numpy(); Wd = Wd[(Wd > 0) & (Wd < 90)]
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.hist(Wd, bins=40, color=C_G, density=True, edgecolor="white", lw=0.4); ax.set_xlabel("Wind-up length W (frames, 30 Hz)"); ax.set_ylabel("Density p(W)")
ax.set_title(f"{len(Wd):,} moves from 4,096 sampled bosses (δ = 0.8)", fontsize=10.5, color=MUT, loc="left"); save(fig, "prior_hist")
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.plot(e, Wm, color=C_A, label=r"unread: $\mathbb{E}[W-e\mid W>e]$"); ax.fill_between(e, np.maximum(Wm - Ws, 0), Wm + Ws, color=C_A, alpha=0.15, lw=0)
wr = 24; ax.plot(e[:wr + 1], wr - e[:wr + 1], color=C_F, label=r"read ($w_m=24$): $(w_m-e)_+$")
ax.fill_between(e[:wr + 1], np.maximum(wr - e[:wr + 1] - 1, 0), wr - e[:wr + 1] + 1, color=C_F, alpha=0.25, lw=0)
ax.set_xlabel("Elapsed wind-up e (frames)"); ax.set_ylabel("Predicted frames to release"); ax.legend(loc="upper right"); ax.set_ylim(0, None)
ax.set_title("bands: ±1 predictive SD", fontsize=10.5, color=MUT, loc="left"); save(fig, "tau_curve")

# ---- timing MAE
fig, ax = plt.subplots(figsize=(5.0, 2.8))
lab = ["Posterior, move read", "Network auxiliary head", "Prior, move unread"]; v = [1.4, 8.0, 8.5]
ax.barh(range(3), v, 0.6, color=[C_F, C_G, C_A]); ax.set_yticks(range(3)); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.yaxis.grid(False)
for i, x in enumerate(v): ax.text(x + 0.15, i, f"{x:g} fr = {x/30*1000:.0f} ms", va="center", fontsize=11)
ax.set_xlim(0, 13); ax.set_xlabel("Mean absolute error of time-to-hit (frames)"); save(fig, "timing")

# ---- swing outcomes
def swings(path):
    t = open(path).read().strip().splitlines()[-1]; return [float(re.search(k + r" ([0-9.]+)", t).group(1)) for k in ["hit", "rolled", "blocked", "whiff"]]
rows_s = [("Earlier agent\n(9 Dec)", [0.89, 0.04, 0.0, 0.0, 0.07]), ("Final, instinct", swings(f"{R}/swings_final_b_instinct.txt") + [0]),
          ("Final, hybrid", swings(f"{R}/swings_final_b_hybrid.txt") + [0])]
cols = [C_R, C_F, C_A, "#BBBBBB", "#E0E0E0"]; names = ["hit agent", "rolled through", "blocked", "out of reach", "not split"]
fig, ax = plt.subplots(figsize=(6.2, 2.6))
for i, (l, v) in enumerate(rows_s):
    left = 0
    for j, x in enumerate(v):
        ax.barh(i, x, left=left, color=cols[j], label=names[j] if i == 0 else None, edgecolor="white", lw=0.8)
        if x > 0.08: ax.text(left + x / 2, i, f"{x:.0%}", ha="center", va="center", fontsize=10.5, color="white" if j < 3 else INK)
        left += x
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows_s]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.yaxis.grid(False)
ax.set_xlabel("Share of boss swings (≈2,000 swings, 48 bosses)"); ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=9.5, handlelength=1.2)
save(fig, "swings")

# ---- per-boss scatter
v = np.array(G["feat"]["mean wind-up (s)"]); wb = np.array(G["wb"]); rho = [r for r in G["rows"] if r[0] == "mean wind-up (s)"][0]
fig, ax = plt.subplots(figsize=(5.0, 3.6))
ax.scatter(v, wb, s=34, color=C_A, alpha=0.85, edgecolor="white", lw=0.6)
qs = np.quantile(v, [0, .25, .5, .75, 1]); bx, bm, bl, bh = [], [], [], []
for a, b in zip(qs[:-1], qs[1:]):
    sel = (v >= a) & (v <= b); bx.append(v[sel].mean()); bm.append(wb[sel].mean()); lo_, hi_ = ci(wb[sel]); bl.append(bm[-1] - lo_); bh.append(hi_ - bm[-1])
ax.errorbar(bx, bm, yerr=[bl, bh], color=C_F, marker="s", ms=7, lw=2, label="quartile means, 95% CI")
ax.set_xlabel("Boss mean wind-up (s)"); ax.set_ylabel("Win rate vs. boss (8 fights)"); ax.set_ylim(-0.05, 1.05); ax.legend(loc="lower right")
ax.set_title(f"Spearman ρ = {rho[1]:.2f}, p = {rho[2]:.0e} (n = 48; Holm-significant)", fontsize=10.5, color=MUT, loc="left"); save(fig, "perboss")

# ---- coach per fight
fig, ax = plt.subplots(figsize=(5.0, 3.6))
for c, lab, col, mk in [("none", "No coach", C_G, "o"), ("rule", "Rule-based coach", C_A, "s"), ("llm", "LLM coach (Claude Sonnet 5.5)", C_F, "D")]:
    x = np.array(json.load(open(f"{R}/coach_{c}.json"))["wins"], float).T; m = x.mean(0); se = x.std(0, ddof=1) / np.sqrt(len(x))
    ax.errorbar(np.arange(1, 5) + {"none": -0.08, "rule": 0, "llm": 0.08}[c], m, yerr=se, marker=mk, color=col, ms=6, label=lab)
ax.axvspan(0.6, 1.4, color="#F3F3F3", zorder=0); ax.text(1, 0.33, "uncoached", ha="center", fontsize=10, color=MUT)
ax.set_xticks(range(1, 5)); ax.set_xlabel("Fight against the same boss"); ax.set_ylabel("Win rate (hybrid), ±1 s.e."); ax.set_ylim(0.3, 1.0)
ax.legend(loc="lower right", fontsize=10); save(fig, "coach")

# ---- human profile (log ratio)
sys.path.insert(0, "scripts"); from human_gap import feats, FEATS
H = feats(json.load(open("results/hl/footage_stats.json")))
lab = {"rolls_per_strike": "rolls /\nstrike", "attacks_per_strike": "attacks /\nstrike", "roll_lead_s": "roll\nlead", "punish_delay_s": "punish\ndelay",
       "attacks_per_opening": "attacks /\nopening", "idle_openings": "openings\nunused", "idle_frac": "time\nidle"}
fig, ax = plt.subplots(figsize=(7.4, 3.2))
for off_, (m, c) in zip([-0.2, 0.2], [("instinct", C_F2), ("hybrid", C_F)]):
    d = [json.loads(l) for l in open(f"{R}/audit_final_b_{m}.txt") if l.startswith('{"mode"')][-1]
    Ad = dict(rolls_per_strike=d["rolls_per_strike"], attacks_per_strike=d["attacks_per_strike"], roll_lead_s=d["roll_lead_s"], punish_delay_s=d["punish_delay_s"],
              attacks_per_opening=d["attacks_per_opening"], idle_openings=d["openings_left"], idle_frac=d["idle_share"])
    r = [np.log(max(Ad[k], 1e-3) / H[k]) for k in FEATS]
    ax.bar(np.arange(len(FEATS)) + off_, r, 0.38, color=c, label=f"final, {m} (gap {np.mean(np.abs(r)):.2f})")
ax.axhline(0, color=INK, lw=1); ax.set_xticks(range(len(FEATS))); ax.set_xticklabels([lab[k] for k in FEATS]); ax.xaxis.grid(False)
ax.set_ylabel("log(agent / human)"); ax.legend(loc="lower left"); note(ax, "0 = human (Elden Ring footage)"); save(fig, "human")

# ---- training curves
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.2), gridspec_kw={"wspace": 0.3})
off = 0; runs = [("final_a", C_A, "Stage A"), ("final_b", C_F, "Stage B (final)")]
if os.path.exists(f"{R}/final_m.jsonl"): runs.append(("final_m", C_M, "Stage M (matched ctrl.)"))
for name, c, lab in runs:
    L = [json.loads(l) for l in open(f"{R}/{name}.jsonl")]
    o = 0 if name == "final_a" else off_a
    st = np.array([d["steps"] for d in L]) / 1e6 + o; hw = np.array([d["heldout_win"] for d in L]); k = 5
    ax[0].plot(st, hw, color=c, alpha=0.2, lw=0.8); ax[0].plot(st[k - 1:], np.convolve(hw, np.ones(k) / k, "valid"), color=c, label=lab)
    ax[1].plot(st, [d.get("diff", 0.7) for d in L], color=c)
    if name == "final_a": off_a = st[-1]
ax[0].set_xlabel("Environment steps (millions)"); ax[0].set_ylabel("Held-out win rate\n(stochastic policy)"); ax[0].legend(loc="upper left")
ax[1].set_xlabel("Environment steps (millions)"); ax[1].set_ylabel("Boss difficulty δ"); save(fig, "training")
