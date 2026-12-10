"""Compare eval arms (instinct, 48 bosses x 8 fights): mean, diff vs final_b, per-boss slope, paired slope vs a control."""
import json, sys, numpy as np
rng = np.random.default_rng(0); f = np.arange(1, 9)
W = lambda k: np.array(json.load(open(f"results/souls_sim/eval_{k}.json"))["wins"], float).T
sl = lambda x: np.array([np.polyfit(f, r, 1)[0] for r in x])
def boot(d): bs = rng.integers(0, len(d), (10000, len(d))); return np.percentile(d[bs].mean(1), [2.5, 97.5]).round(3)
def perm(d): return float((np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
b = W("final_b_instinct")
pairs = [a.split(":") for a in sys.argv[1:]]
for arm, ctl in pairs:
    x, c = W(arm), W(ctl)
    print(arm, "mean", x.mean().round(3), "per fight", x.mean(0).round(2), "| vs final_b", (x.mean(1) - b.mean(1)).mean().round(3), boot(x.mean(1) - b.mean(1)),
          "| slope", sl(x).mean().round(4), boot(sl(x)), "| vs", ctl, "mean", (x.mean(1) - c.mean(1)).mean().round(3), "p", round(perm(x.mean(1) - c.mean(1)), 3),
          "slope diff", (sl(x) - sl(c)).mean().round(4), "p", round(perm(sl(x) - sl(c)), 3))
