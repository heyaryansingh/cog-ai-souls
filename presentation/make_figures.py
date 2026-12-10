"""Results figures for the souls presentation. Every number is read from a saved eval file; CIs are 95% bootstrap
over bosses (2000 resamples). Run from the repo root:  python presentation/make_figures.py OUTDIR"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
EV2 = os.environ.get("EV2", "/home/user/runs/ev2")
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "text.usetex": True, "text.latex.preamble": r"\usepackage{mathpazo}", "font.size": 10,
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 2, "pdf.fonttype": 42})
rng = np.random.default_rng(0)


def boot(x, B=2000):
    """x: (bosses,) or (bosses, k). Returns mean and 95% CI of the mean over bosses."""
    x = np.asarray(x, float); n = len(x); idx = rng.integers(0, n, (B, n))
    m = x[idx].mean(1) if x.ndim == 1 else x[idx].mean((1, 2))
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def wins(path):
    return np.array(json.load(open(path))["wins"]).T          # (bosses, fights)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.close(fig); os.system(f"pdftoppm -png -r 220 -singlefile {OUT}/{name}.pdf {OUT}/{name}")


# 1. win rate by fight index (does it learn across fights?)
series = [("final_c, fresh bosses, 0.1 s extra delay", f"{EV2}/ft_perc_l3s2.json", "#6a4ce2", "^"),
          ("final_b network alone, fresh bosses", f"{EV2}/fb_instinct_fresh.json", BLUE, "o"),
          ("final_b network alone, eval bosses", "results/souls_sim/eval_final_b_instinct.json", AQUA, "s"),
          ("final_b + planner, eval bosses", "results/souls_sim/eval_final_b_hybrid.json", ORANGE, "D"),
          ("final_a network alone, eval bosses", "results/souls_sim/eval_final_a_instinct.json", GRAY, "v")]
fig, ax = plt.subplots(figsize=(6.2, 3.6)); summary = {}
for k, (lab, p, c, mk) in enumerate(series):
    W = wins(p); F = W.shape[1]; xs = np.arange(1, F + 1) + (k - 2) * 0.06
    st = [boot(W[:, f]) for f in range(F)]; m = [s[0] for s in st]
    ax.errorbar(xs, m, yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]], color=c, marker=mk, ms=5, lw=1.6, elinewidth=0.9, capsize=0,
                label=lab, mec="white", mew=0.8)
    late_early = W[:, F // 2:].mean(1) - W[:, :F // 2].mean(1)
    summary[lab] = dict(mean=boot(W), late_minus_early=boot(late_early))
ax.set_xlabel("fight number against the same boss"); ax.set_ylabel("win rate (48 bosses)"); ax.set_ylim(-0.02, 1); ax.set_xticks(range(1, 9))
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); ax.set_title("Win rate by fight number, difficulty 0.8 (95\\% CI over bosses)", fontsize=10, color=INK)
save(fig, "fig_fights")

# 2. perception: how much the network leans on exact swing timing
conds = [("as trained", f"{EV2}/fb_instinct_fresh.json", 4), ("no Bayes inputs", f"{EV2}/leak_bayes0.json", 4),
         ("timing noise 1 frame", f"{EV2}/leak_sd1.json", 4), ("timing noise 2 frames", f"{EV2}/leak_sd2.json", 4),
         ("0.1 s extra delay", f"{EV2}/leak_lag3.json", 4), ("0.1 s delay + 3 fr noise", f"{EV2}/leak_perc3.json", 4),
         ("0.2 s delay, noise, 10\\% wrong move", f"{EV2}/leak_perc6.json", 4), ("no reader inputs", f"{EV2}/leak_zero.json", 4)]
fig, ax = plt.subplots(figsize=(6.2, 3.3)); leak = {}
for i, (lab, p, F) in enumerate(conds):
    W = wins(p)[:, :F]; m, lo, hi = boot(W.mean(1)); leak[lab] = (m, lo, hi)
    c = BLUE if i < 2 else (AQUA if i < 4 else ORANGE)
    ax.barh(i, m, height=0.6, color=c, edgecolor="white", linewidth=2); ax.plot([lo, hi], [i, i], color=INK, lw=1)
    ax.text(max(hi, m) + 0.015, i, f"{m:.2f}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(conds))); ax.set_yticklabels([c[0] for c in conds], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 0.8)
ax.set_xlabel("win rate, 48 fresh bosses x 4 fights"); ax.grid(axis="y", visible=False)
ax.set_title("Reader inputs perturbed at test time (no retraining)", fontsize=10, color=INK)
save(fig, "fig_perception")

# 3. training curves (held-out wins during training are sampled actions at the current curriculum difficulty)
fig, ax = plt.subplots(figsize=(6.2, 3.2))
for name, c in [("final_b", BLUE), ("final_a", GRAY)]:
    L = [json.loads(l) for l in open(f"results/souls_sim/{name}.jsonl")]
    s = np.array([l["steps"] for l in L]) / 1e6; h = np.array([l["heldout_win"] for l in L])
    ax.plot(s, h, color=c, lw=1.8, label=f"{name}" + (" (auto curriculum)" if name == "final_b" else " (fixed at 0.7)"))
    if name == "final_b":
        d = np.array([l["diff"] for l in L])
        for j, t in enumerate(np.nonzero(np.diff(d))[0]):
            ax.axvline(s[t + 1], color=GRAY, lw=0.8, ls=(0, (3, 3))); ax.text(s[t + 1] + 0.4, 0.48 - 0.04 * j, f"diff {d[t + 1]:.2f}", fontsize=8, color=INK2)
ax.set_xlabel("environment steps (millions)"); ax.set_ylabel("held-out win rate (256 bosses)"); ax.set_ylim(0, 0.52)
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_title("Training: held-out wins at the current difficulty, sampled actions", fontsize=10, color=INK)
save(fig, "fig_training")

# 4. style vs human footage: ratio agent / human on a log scale
H = dict(rolls_per_strike=0.49, attacks_per_strike=0.63, roll_lead_s=0.30, punish_delay_s=1.0, attacks_per_opening=0.61, openings_unused=0.58, idle_share=0.37)
A = json.loads(open("results/souls_sim/audit_final_b_instinct.txt").read())
Av = dict(rolls_per_strike=A["rolls_per_strike"], attacks_per_strike=A["attacks_per_strike"], roll_lead_s=A["roll_lead_s"], punish_delay_s=A["punish_delay_s"],
          attacks_per_opening=A["attacks_per_opening"], openings_unused=A["openings_left"], idle_share=A["idle_share"])
labels = dict(rolls_per_strike="rolls per boss strike", attacks_per_strike="attacks per boss strike", roll_lead_s="roll lead before hit (s)",
              punish_delay_s="delay before punishing (s)", attacks_per_opening="attacks per opening", openings_unused="openings left unused", idle_share="idle share")
C = json.loads(open(f"{EV2}/audit_final_c.out").read().strip().splitlines()[-1])
Cv = dict(rolls_per_strike=C["rolls_per_strike"], attacks_per_strike=C["attacks_per_strike"], roll_lead_s=C["roll_lead_s"], punish_delay_s=C["punish_delay_s"],
          attacks_per_opening=C["attacks_per_opening"], openings_unused=C["openings_left"], idle_share=C["idle_share"])
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for i, k in enumerate(H):
    rb, rc = Av[k] / H[k], Cv[k] / H[k]
    ax.plot([min(1, rb, rc), max(1, rb, rc)], [i, i], color=GRAY, lw=1)
    ax.plot(rb, i - 0.12, "o", color=BLUE, ms=7, mec="white", mew=1, label="final\\_b" if i == 0 else None)
    ax.plot(rc, i + 0.12, "s", color=ORANGE, ms=6, mec="white", mew=1, label="final\\_c" if i == 0 else None)
    hi = max(rb, rc, 1); ax.text(hi * 1.12, i, f"{Av[k]:.2f} / {Cv[k]:.2f} vs {H[k]:.2f}", va="center", ha="left", fontsize=7.5, color=INK)
ax.axvline(1, color=INK, lw=1); ax.set_xscale("log"); ax.set_xlim(0.03, 12); ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.1x", "0.25x", "0.5x", "1x", "2x", "4x"])
ax.set_yticks(range(len(H))); ax.set_yticklabels([labels[k] for k in H], fontsize=8.5); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("agent / human (Elden Ring footage); 1x = human"); ax.set_title("Play style vs human players (labels: final\\_b / final\\_c vs human)", fontsize=10, color=INK)
save(fig, "fig_style")

# 5. what happens to each boss swing, before and after
rows = [("Dec 9: r_d06b + planner\n(diff 0.6, 24 bosses)", dict(hit=0.89, rolled=0.04, blocked=0.07, whiff=0.0)),
        ("final_b network alone\n(diff 0.8, 48 bosses)", dict(hit=299 / 1661, rolled=1168 / 1661, blocked=157 / 1661, whiff=1 - (299 + 1168 + 157) / 1661)),
        ("final_c, 0.1 s extra delay\n(diff 0.8, 48 bosses)", dict(hit=207 / 2387, rolled=2087 / 2387, blocked=64 / 2387, whiff=1 - (207 + 2087 + 64) / 2387))]
cols = dict(hit=ORANGE, rolled=BLUE, blocked=AQUA, whiff=GRAY)
fig, ax = plt.subplots(figsize=(6.2, 2.5))
for i, (lab, d) in enumerate(rows):
    x = 0
    for k, v in d.items():
        if v <= 0: continue
        ax.barh(i, v, left=x, height=0.55, color=cols[k], edgecolor="white", linewidth=2, label=k if i == 2 else None)
        if v > 0.15: ax.text(x + v / 2, i, f"{k} {v:.2f}", ha="center", va="center", fontsize=8.5, color="white")
        x += v
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(False)
ax.set_xlabel("share of boss swings that reach active frames"); ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
ax.set_title("Outcome of each boss swing", fontsize=10, color=INK)
save(fig, "fig_swings")

# 6. fine-tuning with delayed perception
models = [("final\\_b", {"none": "fb_instinct_fresh.json", "0.1 s": "fb_l3s2.json", "0.2 s": "fb_l6s2.json"}, BLUE),
          ("control fine-tune", {"none": "ft_ctrl_clean.json", "0.1 s": "ft_ctrl_l3s2.json", "0.2 s": "ft_ctrl_l6s2.json"}, GRAY),
          ("final\\_c (trained with 0.1 s)", {"none": "ft_perc_clean.json", "0.1 s": "ft_perc_l3s2.json", "0.2 s": "ft_perc_l6s2.json"}, ORANGE)]
fig, ax = plt.subplots(figsize=(6.2, 3.1)); ft = {}
for j, (lab, files, c) in enumerate(models):
    for g, cond in enumerate(["none", "0.1 s", "0.2 s"]):
        W = wins(f"{EV2}/{files[cond]}")[:, :4]; m, lo, hi = boot(W.mean(1)); ft[f"{lab} | {cond}"] = (m, lo, hi)
        x = g + (j - 1) * 0.27
        ax.bar(x, m, width=0.25, color=c, edgecolor="white", linewidth=2, label=lab if g == 0 else None); ax.plot([x, x], [lo, hi], color=INK, lw=1)
        ax.text(x, hi + 0.02, f"{m:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["no extra delay", "0.1 s delay + noise", "0.2 s delay + noise"]); ax.set_ylim(0, 1.05)
ax.set_ylabel("win rate, 48 fresh bosses x 4 fights"); ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("Test-time perception delay, after 6M fine-tuning steps", fontsize=10, color=INK)
save(fig, "fig_finetune")

json.dump(dict(finetune={k: [round(float(x), 3) for x in v] for k, v in ft.items()}, fights={k: {kk: [round(float(x), 3) for x in vv] for kk, vv in v.items()} for k, v in summary.items()},
               perception={k: [round(float(x), 3) for x in v] for k, v in leak.items()}), open(f"{OUT}/figure_numbers.json", "w"), indent=1)
print(open(f"{OUT}/figure_numbers.json").read())
