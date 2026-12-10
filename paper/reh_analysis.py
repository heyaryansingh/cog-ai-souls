"""Stats for rehearsal between deaths: fights 2-8 per boss, paired vs. no update and rehearse vs. generic. Writes paper/talk/reh_*.json."""
import json, numpy as np
R = "results/souls_sim"; rng = np.random.default_rng(0)
W = lambda k: np.array(json.load(open(f"{R}/eval_{k}.json"))["wins"], float).T
base = W("final_b_instinct")[:, 1:].mean(1); arms = {k: W(f"reh_{k}")[:, 1:].mean(1) for k in ("rehearse", "generic")}
def stat(d):
    bs = rng.integers(0, len(d), (10000, len(d))); ci = np.percentile(d[bs].mean(1), [2.5, 97.5])
    perm = np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12
    return float(d.mean()), [float(ci[0]), float(ci[1])], float(perm.mean())
out = {}
for k, v in arms.items():
    d, ci, p = stat(v - base); out[k] = dict(late=float(v.mean()), base_late=float(base.mean()), d=d, ci=ci, p=p, per_fight=W(f"reh_{k}").mean(0).round(3).tolist())
d, ci, p = stat(arms["rehearse"] - arms["generic"]); out["rehearse"].update(vs_g=d, vs_g_ci=ci, p_vs_g=p)
for k in out: json.dump(out[k], open(f"paper/talk/reh_{k}.json", "w"))
print(json.dumps(out, indent=1))
