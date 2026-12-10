"""Extra talk figures: boss generator, reader saturation, per-boss outcome distribution, rehearsal (if run).
Run from repo root with the v3 env vars: READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0 PYTHONPATH=. python paper/talk/make_slide_figs2.py"""
import json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from souls_sim.sim import SoulsSim
R = "results/souls_sim"; O = "paper/talk/sfig"; rng = np.random.default_rng(0)
INK, MUT, GRID = "#222222", "#666666", "#E5E5E5"
C_F, C_F2, C_A, C_M, C_G = "#D55E00", "#F0A672", "#0072B2", "#009E73", "#8C8C8C"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.linewidth": 0.9,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 11,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2.0, "errorbar.capsize": 4})
def save(fig, name): fig.savefig(f"{O}/{name}.png"); plt.close(fig); print("wrote", name)
def note(ax, t, x=0.99, y=0.97, ha="right"): ax.text(x, y, t, transform=ax.transAxes, ha=ha, va="top", fontsize=10.5, color=MUT)
def W(name): return np.array(json.load(open(f"{R}/{name}.json"))["wins"], float).T
def ci(v, n=10000):
    i = rng.integers(0, len(v), (n, len(v))); return np.percentile(v[i].mean(1), [2.5, 97.5])

# ---- boss generator: the 48 held-out bosses at delta = 0.8
ids = torch.arange(10**6 + 500, 10**6 + 548)
sim = SoulsSim(48, seed=11, rules="v3", difficulty=0.8, boss_seed=lambda m: ids[:m])
wind = sim.bp_wind.numpy().ravel() / 30; rec = sim.bp_rec.numpy().ravel() / 30; hold = sim.bp_hold.numpy().ravel() / 30
cm = sim.bp_combo.numpy(); clen = (cm >= 0).sum(2).ravel()
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.0))
ax[0].hist(wind, bins=np.arange(0.3, 1.45, 0.05), color=C_A, edgecolor="white", lw=0.6); ax[0].set_xlabel("Wind-up W (s)"); ax[0].set_ylabel("Moves")
ax[0].axvline(0.8, color=C_F, lw=1.3, ls="--"); ax[0].text(0.81, ax[0].get_ylim()[1] * 0.92, "fast < 0.8 s", color=C_F, fontsize=10.5)
hz = hold[hold > 0]; ax[1].hist(hz, bins=np.arange(0, 1.05, 0.05), color=C_A, edgecolor="white", lw=0.6); ax[1].set_xlabel("Delayed release H (s)")
note(ax[1], f"{100 * (hold > 0).mean():.0f}% of moves delay")
ax[2].hist(rec, bins=np.arange(0.8, 2.6, 0.1), color=C_A, edgecolor="white", lw=0.6); ax[2].set_xlabel("Punish window: recovery (s)")
for a in ax: a.xaxis.grid(False)
fig.suptitle(f"48 held-out bosses × 6 moves (δ = 0.8); combos of 1–4 moves, mean length {clen.mean():.1f}", fontsize=11, color=MUT, x=0.01, ha="left", y=1.02)
fig.tight_layout(); save(fig, "env_gen")

# ---- reader saturation
S = json.load(open(f"{R}/read_saturation.json"))
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for f, c, lab in ((1, C_F, "Fight 1"), (2, C_A, "Fight 2"), (3, C_M, "Fight 3")):
    z = [x for x in S if x["fight"] == f]; mx = 30
    xs = np.arange(mx); ys = [np.mean([x["known"] for x in z if x["swing"] == k]) for k in xs]
    ax.plot(xs + 1, ys, "-o", ms=3, color=c, label=f"{lab}: {100 * np.mean([x['known'] for x in z]):.1f}% of swings read")
ax.set_xlabel("Boss swing number within the fight"); ax.set_ylabel("Fraction of swings whose move\nwas already read"); ax.set_ylim(0, 1.03)
ax.legend(loc="lower right"); ax.set_title("final agent, instinct; n = 48 bosses (~40 swings per fight)", fontsize=10.5, color=MUT, loc="left"); save(fig, "saturation")

# ---- per-boss outcomes: wins out of 8, and first winning fight
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.4))
for j, (k, lab, c) in enumerate((("eval_final_b_hybrid", "Final, hybrid", C_F), ("eval_final_b_instinct", "Final, instinct", C_F2), ("eval_final_a_hybrid", "Stage A, hybrid", C_A))):
    x = W(k); wins = x.sum(1).astype(int); cnt = np.bincount(wins, minlength=9)
    ax[0].bar(np.arange(9) + (j - 1) * 0.27, cnt, 0.27, color=c, label=lab)
    first = np.array([np.argmax(r) + 1 if r.any() else 9 for r in x]); xs = np.arange(1, 10)
    ax[1].step(xs, [(first <= v).mean() for v in xs], where="post", color=c, label=lab)
ax[0].set_xlabel("Fights won out of 8"); ax[0].set_ylabel("Bosses"); ax[0].set_xticks(range(9)); ax[0].xaxis.grid(False); ax[0].legend(loc="upper center")
ax[1].set_xlabel("Fight number"); ax[1].set_ylabel("Bosses beaten at least once"); ax[1].set_xlim(0.8, 8.2); ax[1].set_ylim(0, 1); ax[1].set_xticks(range(1, 9))
note(ax[1], "n = 48 bosses", y=0.12)
fig.tight_layout(); save(fig, "perboss_dist")

# ---- rehearsal between deaths
arms = [("eval_final_b_instinct", "No update (published)", C_G, "--"), ("eval_reh_generic", "Practice on random bosses", C_A, "-"), ("eval_reh_rehearse", "Rehearse imagined boss", C_F, "-")]
if all(os.path.exists(f"{R}/{k}.json") for k, *_ in arms[1:]):
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    for k, lab, c, ls in arms:
        x = W(k); m = x.mean(0); se = x.std(0, ddof=1) / np.sqrt(len(x)); f = np.arange(1, 9)
        ax.plot(f, m, ls, color=c, marker="o", ms=4, label=lab); ax.fill_between(f, m - se, m + se, color=c, alpha=0.12, lw=0)
    ax.set_xlabel("Fight number against the same boss"); ax.set_ylabel("Win rate (instinct)"); ax.set_ylim(0, 1); ax.set_xticks(range(1, 9)); ax.legend(loc="lower right", fontsize=10.5)
    ax.set_title("bands: ±1 s.e. over n = 48 bosses; update between fights only", fontsize=10.5, color=MUT, loc="left"); save(fig, "rehearsal")
