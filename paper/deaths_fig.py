"""Learning across deaths, high-power eval (48 bosses x 4 replicates, seed 21): reader kept vs reset, + per-boss adapter practice.
Writes paper/figs/deaths.pdf (with reader saturation) and paper/talk/sfig/deaths2.png. Run from repo root."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "results/souls_sim"
def W(k):
    d = json.load(open(f"{R}/eval_{k}.json")); x = np.array(d["wins"], float).T; return x.reshape(-1, d.get("erep", 1), 8).mean(1)
ARMS = [("ad4_none_reset", "reader reset every fight", "#8C8C8C", "--"), ("ad4_none", "reader kept (published agent)", "#0072B2", "-"),
        ("ad4_rehearse", "+ adapter, rehearse imagined boss", "#E69F00", "-"), ("ad4_oracle", "+ adapter, practise true boss (bound)", "#D55E00", ":")]
S = json.load(open(f"{R}/read_saturation.json"))
for style, out in (("paper", "paper/figs/deaths.pdf"), ("talk", "paper/talk/sfig/deaths2.png")):
    plt.rcdefaults()
    if style == "paper": plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    else: plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.grid": True, "grid.color": "#E5E5E5", "savefig.dpi": 300})
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5) if style == "paper" else (12, 4.0))
    for f, c in ((1, "#D55E00"), (2, "#0072B2"), (3, "#009E73")):
        z = [x for x in S if x["fight"] == f]; xs = np.arange(30)
        ax[0].plot(xs + 1, [np.mean([x["known"] for x in z if x["swing"] == k]) for k in xs], color=c, lw=1.4, label=f"fight {f} ({100 * np.mean([x['known'] for x in z]):.1f}% read)")
    ax[0].set_xlabel("boss swing within the fight"); ax[0].set_ylabel("share of swings already read"); ax[0].set_ylim(0, 1.03); ax[0].legend(loc="lower right", fontsize=7 if style == "paper" else 11)
    ax[0].set_title("(a) The reader's posterior saturates in fight 1", loc="left", fontsize=9 if style == "paper" else 12)
    for k, lab, c, ls in ARMS:
        x = W(k); m = x.mean(0); se = x.std(0, ddof=1) / np.sqrt(len(x)); f = np.arange(1, 9)
        ax[1].plot(f, m, ls, color=c, marker="o", ms=2.5 if style == "paper" else 4, lw=1.4, label=lab); ax[1].fill_between(f, m - se, m + se, color=c, alpha=0.13, lw=0)
    ax[1].set_xlabel("fight against the same boss"); ax[1].set_ylabel("win rate (instinct)"); ax[1].set_ylim(0.3, 0.9); ax[1].set_xticks(range(1, 9))
    ax[1].legend(loc="lower right", fontsize=7 if style == "paper" else 10.5)
    ax[1].set_title("(b) Learning across deaths (48 bosses x 4 runs, +-1 s.e.)", loc="left", fontsize=9 if style == "paper" else 12)
    fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
print("ok")
