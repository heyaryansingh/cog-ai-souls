"""Deck figures: one message per plot, large type. Run from repo root: PYTHONPATH=. python paper/talk/make_talk_figs.py"""
import json, os, io, sys, contextlib, runpy
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("paper/analysis.py")
plt.rcdefaults()
D = os.path.dirname(os.path.abspath(__file__)); R = "results/souls_sim"; rng = np.random.default_rng(0)
INK, MUT, GRID = "#1A1A1A", "#5F6368", "#E9E9E9"
BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#B4B8BE"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.edgecolor": MUT, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False, "ytick.left": False})


def W(name): return np.array(json.load(open(f"{R}/{name}.json"))["wins"], float).T


def ci(v, n=10000):
    i = rng.integers(0, len(v), (n, len(v))); return np.percentile(v[i].mean(1), [2.5, 97.5])


def save(fig, name): fig.savefig(os.path.join(D, name)); plt.close(fig); print("wrote", name)


def bars(ax, labels, vals, cis, colors, fmt="{:.0f}%", scale=100, ymax=1.0):
    for j, (v, c, col) in enumerate(zip(vals, cis, colors)):
        ax.bar(j, v, 0.6, color=col)
        if c is not None: ax.plot([j, j], c, color=INK, lw=1.8)
        top = c[1] if c is not None else v
        ax.text(j, top + ymax * 0.03, fmt.format(v * scale), ha="center", fontsize=22, fontweight="bold", color=INK)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_ylim(0, ymax); ax.set_yticks([])
    ax.tick_params(axis="x", length=0)


def pb(name, f=None):
    x = W(name); x = x[:, :f] if f else x; v = x.mean(1); return v.mean(), ci(v)


# 1. main result: one message, 71% on unseen bosses
arms = [("eval_final_b_hybrid", "Full agent", VERM), ("eval_final_b_instinct", "Policy only\n(no planner)", "#EE9A66")]
if os.path.exists(f"{R}/eval_final_m_instinct.json"): arms.append(("eval_final_m_instinct", "Policy only,\nno Bayes input", GREEN))
arms.append(("eval_final_a_instinct", "Policy after\nhalf the training", GREY))
fig, ax = plt.subplots(figsize=(8.5, 4.8)); vs = [pb(k) for k, _, _ in arms]
bars(ax, [a[1] for a in arms], [v for v, _ in vs], [c for _, c in vs], [a[2] for a in arms])
ax.set_title("Win rate against 48 bosses never seen in training", fontsize=18, color=MUT, loc="left", pad=12); save(fig, "fig_win.png")

# 2. ablation: one input carries everything
A = json.load(open("paper/analysis.json"))["ablations"]
rows = [("full (no ablation)", "Nothing\nremoved", VERM), ("Bayesian inputs zeroed", "Bayes input\nremoved", BLUE),
        ("reader time-to-hit zeroed", "Countdown\nremoved", GREY)]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
bars(ax, [r[1] for r in rows], [A[k]["win"] for k, _, _ in rows], [A[k]["ci"] for k, _, _ in rows], [r[2] for r in rows])
ax.texts[-1].set_text("0.5%")
ax.set_title("Win rate of the trained agent, input removed at test time", fontsize=18, color=MUT, loc="left", pad=12); save(fig, "fig_ablations.png")

# 3. timing accuracy
fig, ax = plt.subplots(figsize=(8.2, 4.4))
lab = ["Reader\n(seen once)", "Network's\nown guess", "Population\naverage"]; v = [47, 267, 283]
bars(ax, lab, [x / 300 for x in v], [None] * 3, [VERM, GREY, BLUE], fmt="{:.0f} ms", scale=300, ymax=1.12)
ax.set_title("Error in predicting when the hit lands (lower is better)", fontsize=18, color=MUT, loc="left", pad=12); save(fig, "fig_timing.png")

# 4. fast bosses
wd = np.array(g["feat"]["mean wind-up (s)"]); wb = np.array(g["wb"]); fast = wd < 0.8
fig, ax = plt.subplots(figsize=(6.2, 4.8))
bars(ax, [f"Fast bosses\n(wind-up < 0.8 s, n={fast.sum()})", f"Other bosses\n(n={(~fast).sum()})"], [wb[fast].mean(), wb[~fast].mean()],
     [ci(wb[fast]), ci(wb[~fast])], [GREY, VERM])
ax.set_title("Win rate by boss speed", fontsize=18, color=MUT, loc="left", pad=12); save(fig, "fig_fast.png")

# 5. coach: fights 2-4 by arm
C = {c: np.array(json.load(open(f"{R}/coach_{c}.json"))["wins"], float).T[:, 1:].mean(1) for c in ["none", "rule", "llm"]}
fig, ax = plt.subplots(figsize=(6.2, 4.8))
bars(ax, ["No coach", "Hand-written\ncoach", "LLM coach\n(Claude)"], [C[c].mean() for c in C], [ci(C[c]) for c in C], [GREY, BLUE, VERM])
ax.set_title("Win rate in fights 2–4 after coaching", fontsize=18, color=MUT, loc="left", pad=12); save(fig, "fig_coach.png")

# 6. human comparison: three statistics, agent vs human
sys.path.insert(0, "scripts"); from human_gap import feats
H = feats(json.load(open("results/hl/footage_stats.json")))
d = [json.loads(l) for l in open(f"{R}/audit_final_b_instinct.txt") if l.startswith('{"mode"')][-1]
stats = [("Roll lead before\nthe hit (s)", d["roll_lead_s"], H["roll_lead_s"], "{:.2f}"), ("Rolls per\nboss attack", d["rolls_per_strike"], H["rolls_per_strike"], "{:.2f}"),
         ("Attacks per\nopening", d["attacks_per_opening"], H["attacks_per_opening"], "{:.2f}")]
fig, axs = plt.subplots(1, 3, figsize=(11, 4.4))
for ax, (lab, a, h, f) in zip(axs, stats):
    ax.bar([0, 1], [a, h], 0.6, color=[VERM, GREY]); m = max(a, h)
    for j, v in enumerate([a, h]): ax.text(j, v + m * 0.04, f.format(v), ha="center", fontsize=20, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Agent", "Humans"]); ax.set_ylim(0, m * 1.25); ax.set_yticks([]); ax.tick_params(axis="x", length=0)
    ax.set_title(lab, fontsize=17, color=INK)
fig.tight_layout(w_pad=3); save(fig, "fig_human.png")
print(json.dumps({k: [round(a, 3), round(h, 3)] for k, a, h, _ in stats}))

# 7. problem timeline
fig, ax = plt.subplots(figsize=(11.5, 2.9)); ax.axis("off")
segs = [("wind-up", 0, 24, "#BFD7EA"), ("delay", 24, 34, "#F6D3B5"), ("hit", 34, 40, VERM), ("opening to punish", 40, 66, "#CDEBDD")]
for lab, a, b, c in segs:
    ax.add_patch(plt.Rectangle((a, 0), b - a, 1, color=c, ec="white", lw=3))
    ax.text((a + b) / 2 if lab != "wind-up" else 6, 0.5, lab, ha="center", va="center", fontsize=18, color="white" if c == VERM else INK)
ax.plot([13, 13], [-0.1, 1.6], color=INK, lw=2.5); ax.text(13, 1.7, "now", ha="center", fontsize=17)
ax.add_patch(FancyArrowPatch((13.3, 1.28), (34, 1.28), arrowstyle="<->", mutation_scale=20, color=VERM, lw=2.5))
ax.text(23.6, 1.42, "time until the hit  τ", ha="center", fontsize=18, color=VERM, fontweight="bold")
ax.add_patch(plt.Rectangle((30, -0.5), 11, 0.32, color=BLUE)); ax.text(42, -0.34, "roll must be invulnerable here", va="center", fontsize=16, color=BLUE)
ax.set_xlim(-1, 67); ax.set_ylim(-0.65, 2.0); save(fig, "fig_timeline.png")
