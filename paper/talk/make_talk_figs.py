"""Deck-only figure: test-time ablations of the frozen agent (reads paper/analysis.json)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__)); A = json.load(open(os.path.join(D, "..", "analysis.json")))["ablations"]
rows = [("full (no ablation)", "Full agent"), ("Bayesian inputs zeroed", "Bayesian input removed"),
        ("Bayes channel set to prior (as if unread)", "Bayesian input told 'move unread'"),
        ("population prior only (reader zeroed)", "Population prior only (no reader)"),
        ("reader time-to-hit zeroed", "Reader's countdown removed"),
        ("reader features zeroed", "Reader removed")]
rows = [(k, l) for k, l in rows if k in A]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
fig, ax = plt.subplots(figsize=(10.5, 0.75 * len(rows) + 1.2))
for j, (k, l) in enumerate(rows):
    e = A[k]; c = "#C8551F" if j == 0 else ("#3F6FB0" if e["perm_p"] > 0.05 else "#9AA0AA")
    ax.barh(j, e["win"], height=0.55, color=c)
    ax.plot(e["ci"], [j, j], color="#15171D", lw=1.5)
    ax.text(max(e["ci"][1], e["win"]) + 0.02, j, f"{e['win']*100:.0f}%", va="center", fontsize=15, color="#15171D")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, l in rows]); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.set_xlabel("Win rate on 48 unseen bosses (instinct, fights 1-4, 95% CI)")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color="#E2E2E2", lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(D, "ablations.png"), dpi=200); print("wrote ablations.png", [l for _, l in rows])
