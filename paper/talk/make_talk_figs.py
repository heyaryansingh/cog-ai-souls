"""Deck figures (white academic style, large type). Run from repo root: PYTHONPATH=. python paper/talk/make_talk_figs.py"""
import json, os, io, contextlib, runpy
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("paper/analysis.py")
plt.rcdefaults()
D = os.path.dirname(os.path.abspath(__file__)); R = "results/souls_sim"; rng = np.random.default_rng(0)
INK, MUT, GRID = "#1A1A1A", "#5F6368", "#E6E6E6"
BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#A0A4AA"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": MUT, "axes.labelcolor": INK, "xtick.color": MUT,
                     "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight",
                     "legend.frameon": False})


def W(name): return np.array(json.load(open(f"{R}/{name}.json"))["wins"], float).T


def ci(x, n=10000):
    i = rng.integers(0, x.shape[0], (n, x.shape[0])); m = x.mean(1)[i].mean(1); return np.percentile(m, [2.5, 97.5])


def save(fig, name): fig.savefig(os.path.join(D, name)); plt.close(fig); print("wrote", name)


# 1. main win rates
arms = [("eval_final_b_hybrid", "Final\nhybrid", VERM, 1.0), ("eval_final_b_instinct", "Final\ninstinct", VERM, 0.6)]
if os.path.exists(f"{R}/eval_final_m_instinct.json"): arms.append(("eval_final_m_instinct", "Matched ctrl.\nno Bayes input", GREEN, 0.8))
arms += [("eval_final_a_hybrid", "Stage A\nhybrid", BLUE, 1.0), ("eval_final_a_instinct", "Stage A\ninstinct", BLUE, 0.6)]
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for j, (k, lab, c, al) in enumerate(arms):
    x = W(k); m = x.mean(); lo, hi = ci(x)
    ax.bar(j, m, 0.62, color=c, alpha=al); ax.plot([j, j], [lo, hi], color=INK, lw=1.6)
    ax.text(j, hi + 0.03, f"{m*100:.0f}%", ha="center", fontsize=16, color=INK)
ax.set_xticks(range(len(arms))); ax.set_xticklabels([a[1] for a in arms], fontsize=13); ax.set_ylim(0, 1); ax.set_ylabel("Win rate, 48 unseen bosses")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); save(fig, "fig_win.png")

# 2. ablations
A = json.load(open("paper/analysis.json"))["ablations"]
rows = [("full (no ablation)", "Full agent (no change)"), ("Bayesian inputs zeroed", "Bayesian input removed"),
        ("noise SD 16 frames", "Noise on Bayesian input (SD 0.53 s)"),
        ("Bayes channel set to prior (as if unread)", "Bayesian input says 'move unread'"),
        ("reader time-to-hit zeroed", "Reader countdown removed"), ("reader features zeroed", "Whole reader removed")]
rows = [(k, l) for k, l in rows if k in A]
fig, ax = plt.subplots(figsize=(9.6, 0.62 * len(rows) + 1.1))
for j, (k, l) in enumerate(rows):
    e = A[k]; c = VERM if j == 0 else (BLUE if e["perm_p"] > 0.05 else GREY)
    ax.barh(j, max(e["win"], 0.004), 0.58, color=c); ax.plot(e["ci"], [j, j], color=INK, lw=1.4)
    ax.text(max(e["ci"][1], e["win"]) + 0.02, j, f"{e['win']*100:.1f}%" if e["win"] < 0.05 else f"{e['win']*100:.0f}%", va="center", fontsize=15)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows]); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.set_xlabel("Win rate (frozen policy, inputs changed at test time; 95% CI)"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "fig_ablations.png")

# 3. timing error
fig, ax = plt.subplots(figsize=(6.4, 3.0))
lab = ["Posterior after\none read", "Network's own\nlearned estimate", "Population prior\n(move unread)"]; v = [1.4, 8.0, 8.5]
ax.barh(range(3), v, 0.55, color=[VERM, GREY, BLUE]); ax.invert_yaxis(); ax.set_yticks(range(3)); ax.set_yticklabels(lab, fontsize=14)
for j, x in enumerate(v): ax.text(x + 0.2, j, f"{x:g} fr ({x/30*1000:.0f} ms)", va="center", fontsize=14)
ax.set_xlim(0, 14); ax.set_xlabel("Error predicting when the hit lands (frames, 30 Hz)"); save(fig, "fig_timing.png")

# 4. per-boss difficulty
v = np.array(g["feat"]["mean wind-up (s)"]); wb = np.array(g["wb"]); rho = [r for r in g["rows"] if r[0] == "mean wind-up (s)"][0][1]
fig, ax = plt.subplots(figsize=(5.8, 4.1))
ax.scatter(v, wb + rng.uniform(-0.012, 0.012, len(wb)), s=46, color=BLUE, alpha=0.8, edgecolor="white", lw=0.8)
ax.axvline(0.8, color=MUT, ls=":", lw=1.2); ax.text(0.795, 1.06, "fast bosses", ha="right", fontsize=13, color=MUT)
ax.set_xlabel("Boss's mean wind-up (s)"); ax.set_ylabel("Agent win rate vs. this boss"); ax.set_ylim(-0.05, 1.14)
ax.set_title(f"Spearman ρ = {rho:.2f}, p = 2·10⁻⁷ (48 bosses)", fontsize=14, color=INK, loc="left"); save(fig, "fig_perboss.png")

# 5. coach
C = {c: json.load(open(f"{R}/coach_{c}.json"))["per_fight"] for c in ["none", "rule", "llm"]}
fig, ax = plt.subplots(figsize=(5.8, 4.1))
for c, lab, col, mk in [("none", "No coach", GREY, "o"), ("rule", "Rule-based coach", BLUE, "s"), ("llm", "LLM coach (Claude)", VERM, "D")]:
    ax.plot(range(1, 5), C[c], marker=mk, color=col, lw=2, ms=7, label=lab)
ax.axvspan(0.7, 1.3, color="#F2F2F2", zorder=0); ax.text(1, 0.43, "before any\ncoaching", ha="center", fontsize=12, color=MUT)
ax.set_xticks(range(1, 5)); ax.set_xlabel("Fight against the same boss"); ax.set_ylabel("Win rate (hybrid, 48 bosses)"); ax.set_ylim(0.4, 0.92)
ax.set_title("Fights 2–4 vs. no coach: −0.01, p = 1.0", fontsize=14, color=INK, loc="left")
ax.legend(fontsize=12, loc="upper right"); save(fig, "fig_coach.png")

# 6. problem timeline: one boss attack and the quantity to predict
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off")
segs = [("wind-up  W", 0, 24, "#BFD7EA"), ("hold  H", 24, 36, "#F6D3B5"), ("strike", 36, 42, VERM), ("recovery = opening", 42, 66, "#CDEBDD")]
for lab, a, b, c in segs:
    ax.add_patch(plt.Rectangle((a, 0), b - a, 1, color=c, ec="white", lw=2))
    ax.text((a + b) / 2 if a else 6.5, 0.5, lab, ha="center", va="center", fontsize=14 if b - a > 8 else 12, color="white" if c == VERM else INK)
ax.plot([14, 14], [-0.15, 1.55], color=INK, lw=2); ax.text(14, 1.65, "now: elapsed e", ha="center", fontsize=13)
ax.add_patch(FancyArrowPatch((14.3, 1.22), (36, 1.22), arrowstyle="<->", mutation_scale=16, color=VERM, lw=2))
ax.text(25.2, 1.34, "τ = (W − e) + H", ha="center", fontsize=15, color=VERM)
ax.add_patch(plt.Rectangle((31, -0.48), 11, 0.3, color=BLUE)); ax.text(43, -0.33, "the roll's invulnerability must cover the strike", va="center", fontsize=13, color=BLUE)
ax.set_xlim(-1, 70); ax.set_ylim(-0.65, 1.95); save(fig, "fig_timeline.png")
