"""Per-boss error analysis and statistical tests for the paper. Run from repo root:
PYTHONPATH=. READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0 python paper/analysis.py"""
import json, os, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from souls_sim.sim import SoulsSim

R = "results/souls_sim"; F = "paper/figs"; out = {}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})
rng = np.random.default_rng(0)
W = lambda k: np.array(json.load(open(f"{R}/{k}.json"))["wins"], dtype=float).T   # (bosses, fights)

# ---- boss features for the 48 held-out bosses
n = 48; ids = torch.arange(10**6 + 500, 10**6 + 500 + n)
s = SoulsSim(n, seed=11, rules="v3", difficulty=0.8, boss_seed=lambda m: ids[:m]); s.reset(torch.arange(n))
wind = s.bp_wind.numpy(); hold = s.bp_hold.numpy()
feat = {"min wind-up (s)": wind.min(1) / 30, "mean wind-up (s)": wind.mean(1) / 30, "delayed-release moves": (hold > 0).sum(1),
        "max delay (s)": hold.max(1) / 30, "mean lunge (m)": s.bp_lunge.numpy().mean(1), "mean reach (m)": s.bp_reach.numpy().mean(1),
        "think time (frames)": s.bp_think.numpy(), "walk speed": s.bp_walk.numpy(), "boss HP": s.bp_hp.numpy(), "combo length": s.bp_combo.numpy().reshape(n, -1).mean(1)}
wb = W("eval_final_b_instinct").mean(1); wh = W("eval_final_b_hybrid").mean(1)
rows = []
for k, v in feat.items():
    rho, p = stats.spearmanr(v, wb); rows.append((k, float(rho), float(p)))
rows.sort(key=lambda r: r[2]); out["spearman_instinct"] = rows
# Holm correction
m = len(rows); out["holm_significant"] = [r[0] for i, r in enumerate(rows) if r[2] < 0.05 / (m - i) and all(rows[j][2] < 0.05 / (m - j) for j in range(i))]
# logistic regression on boss-level wins (fights pooled), standardised features
X = np.stack([(v - v.mean()) / (v.std() + 1e-9) for v in feat.values()], 1)
Y = W("eval_final_b_instinct")
import numpy.linalg as la
def logit_fit(X, y, l2=1.0, it=200):
    Xb = np.c_[np.ones(len(X)), X]; b = np.zeros(Xb.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Xb @ b)); g = Xb.T @ (y - p) - l2 * np.r_[0, b[1:]]; H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[0, np.ones(len(b) - 1)])
        b = b + la.solve(H, g)
    return b
Xr = np.repeat(X, Y.shape[1], 0); yr = Y.reshape(-1)
b = logit_fit(Xr, yr); B = []
for _ in range(500):
    i = rng.integers(0, n, n); B.append(logit_fit(np.repeat(X[i], Y.shape[1], 0), Y[i].reshape(-1)))
B = np.array(B); ci = np.percentile(B, [2.5, 97.5], 0)
out["logit"] = {k: dict(coef=round(float(b[j + 1]), 3), ci=[round(float(ci[0, j + 1]), 3), round(float(ci[1, j + 1]), 3)]) for j, k in enumerate(feat)}

# ---- statistical tests on the main comparisons (paired over bosses)
def perm_paired(a, b, n_=20000):
    d = a - b; obs = d.mean(); sg = rng.choice([-1, 1], (n_, len(d))); null = (sg * d).mean(1); return float(obs), float((np.abs(null) >= abs(obs)).mean())
tests = {}
for na, nb in [("eval_final_b_instinct", "eval_final_a_instinct"), ("eval_final_b_hybrid", "eval_final_b_instinct"), ("eval_final_a_hybrid", "eval_final_a_instinct"),
               ("eval_final_b_instinct", "eval_final_c_instinct")]:
    a, b2 = W(na), W(nb); f = min(a.shape[1], b2.shape[1]); d, p = perm_paired(a[:, :f].mean(1), b2[:, :f].mean(1))
    w = stats.wilcoxon(a[:, :f].mean(1), b2[:, :f].mean(1), zero_method="zsplit"); tests[f"{na} - {nb}"] = dict(diff=round(d, 3), perm_p=p, wilcoxon_p=float(w.pvalue))
# learning across fights: per-boss slope of win vs fight index
for k in ["eval_final_b_instinct", "eval_final_b_hybrid"]:
    x = W(k); sl = np.array([np.polyfit(np.arange(x.shape[1]), r, 1)[0] for r in x]); tests[f"{k} slope/fight"] = dict(mean=round(float(sl.mean()), 4), perm_p=perm_paired(sl, np.zeros_like(sl))[1])
out["tests"] = tests

# ---- test-time ablations (fights 1-4, instinct)
abl = {}
base = W("eval_final_b_instinct")[:, :4]; abl["full (no ablation)"] = base
for a_, lab in [("zero", "Bayesian inputs zeroed"), ("readonly", "Bayes only for read moves"), ("prior", "Bayes channel set to prior (as if unread)"), ("prior_only", "population prior only (reader zeroed)"),
                ("reader_zero", "reader features zeroed"), ("reader_tta_zero", "reader time-to-hit zeroed"), ("tta_all_zero", "all explicit time-to-hit zeroed"),
                ("all_zero", "reader + Bayes zeroed"), ("noise2", "noise SD 2 frames"), ("noise4", "noise SD 4 frames"), ("noise8", "noise SD 8 frames"), ("noise16", "noise SD 16 frames")]:
    if os.path.exists(f"{R}/abl_{a_}.json"): abl[lab] = W(f"abl_{a_}")
def bci(x):
    i = rng.integers(0, x.shape[0], (10000, x.shape[0])); mm = x.mean(1)[i].mean(1); return np.percentile(mm, [2.5, 97.5])
out["ablations"] = {}
for k, x in abl.items():
    lo, hi = bci(x); d, p = perm_paired(x.mean(1), base.mean(1)) if k != "full (no ablation)" else (0.0, 1.0)
    out["ablations"][k] = dict(win=round(float(x.mean()), 3), ci=[round(float(lo), 3), round(float(hi), 3)], diff=round(d, 3), perm_p=round(p, 4))

# ---- figure: ablations + per-boss
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1.3, 1]}); fig.subplots_adjust(wspace=0.9)
ks = [k for k in out["ablations"] if not k.startswith("noise")]; ys = np.arange(len(ks))
for j, k in enumerate(ks):
    e = out["ablations"][k]; c = "#C8551F" if k.startswith("full") else ("#3F6FB0" if e["perm_p"] > 0.05 else "#888888")
    ax[0].plot([e["ci"][0], e["ci"][1]], [j, j], color=c, lw=2); ax[0].plot(e["win"], j, "o", color=c, ms=4)
ax[0].set_yticks(ys); ax[0].set_yticklabels(ks, fontsize=7); ax[0].invert_yaxis(); ax[0].set_xlim(0, 1); ax[0].axvline(out["ablations"]["full (no ablation)"]["win"], color="#C8551F", ls=":", lw=0.8)
ax[0].set_xlabel("Win rate, instinct, fights 1–4"); ax[0].set_title("(a) Test-time input ablations (95% CI)", fontsize=9)
top = rows[0][0]; v = feat[top]
ax[1].scatter(v, wb, s=12, color="#3F6FB0", alpha=0.8); ax[1].set_xlabel(top); ax[1].set_ylabel("Win rate per boss (8 fights)")
ax[1].set_title(f"(b) Per-boss difficulty: Spearman ρ={rows[0][1]:.2f}", fontsize=9)
fig.savefig(f"{F}/ablations_perboss.pdf"); plt.close(fig)
nz = [k for k in out["ablations"] if k.startswith("noise")]
if nz:
    fig, ax = plt.subplots(figsize=(3.2, 2.2)); xs = [0] + [int(k.split()[2]) for k in nz]; m_ = [out["ablations"]["full (no ablation)"]["win"]] + [out["ablations"][k]["win"] for k in nz]
    lo = [out["ablations"]["full (no ablation)"]["ci"][0]] + [out["ablations"][k]["ci"][0] for k in nz]; hi = [out["ablations"]["full (no ablation)"]["ci"][1]] + [out["ablations"][k]["ci"][1] for k in nz]
    ax.errorbar(xs, m_, yerr=[np.array(m_) - lo, np.array(hi) - m_], marker="o", color="#C8551F", capsize=3); ax.set_xlabel("Noise SD added to Bayesian time-to-hit (frames)"); ax.set_ylabel("Win rate"); ax.set_ylim(0, 1)
    ax.set_title("Dose-response to prediction noise", fontsize=9); fig.savefig(f"{F}/noise.pdf"); plt.close(fig)
json.dump(out, open("paper/analysis.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["spearman_instinct", "holm_significant", "tests", "ablations"]}, indent=1, default=float)[:4000])
