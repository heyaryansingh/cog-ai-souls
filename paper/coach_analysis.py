"""Analyse the LLM-coach experiment (results/souls_sim/coach_{none,rule,llm}.json). Run from repo root."""
import json, numpy as np
R = "results/souls_sim"; rng = np.random.default_rng(0)
A = {c: json.load(open(f"{R}/coach_{c}.json")) for c in ["none", "rule", "llm"]}
W = {c: np.array(a["wins"], float).T for c, a in A.items()}  # (bosses, fights)


def boot(d, n=10000):
    i = rng.integers(0, len(d), (n, len(d))); m = d[i].mean(1); return np.percentile(m, [2.5, 97.5])


def perm(d, n=20000):
    s = rng.choice([-1, 1], (n, len(d))); null = np.abs((s * d).mean(1)); return float((null >= abs(d.mean()) - 1e-12).mean())


out = {"per_fight": {c: a["per_fight"] for c, a in A.items()}}
for c in ["rule", "llm"]:
    d = W[c][:, 1:].mean(1) - W["none"][:, 1:].mean(1)
    out[f"{c}_vs_none_f2-4"] = dict(diff=round(float(d.mean()), 3), ci=[round(float(x), 3) for x in boot(d)], perm_p=round(perm(d), 4))
for c in W:
    d = W[c][:, 1:].mean(1) - W[c][:, 0]
    out[f"{c}_f2-4_minus_f1"] = dict(diff=round(float(d.mean()), 3), ci=[round(float(x), 3) for x in boot(d)], perm_p=round(perm(d), 4))
# what the LLM chose
ks = [k for L in A["llm"]["log"] for k in L["knobs"]]
dflt = sum(1 for k in ks if "no valid answer" in str(k.get("why", "")))
out["llm_knobs"] = dict(n=len(ks), fallback_defaults=dflt,
                        no_attack_nonempty=round(np.mean([len(k.get("no_attack_moves", [])) > 0 for k in ks]), 3),
                        plan_restricted=round(np.mean([k.get("plan_moves", "all") != "all" for k in ks]), 3),
                        punish_bias_mean=round(float(np.mean([float(k.get("punish_bias", 0)) for k in ks])), 2),
                        heal_below_mean=round(float(np.mean([float(k.get("heal_below", 1)) for k in ks])), 2),
                        examples=[k.get("why", "")[:300] for k in ks[:4]])
rk = [k for L in A["rule"]["log"] for k in L["knobs"]]
out["rule_knobs"] = dict(no_attack_nonempty=round(np.mean([len(k.get("no_attack_moves", [])) > 0 for k in rk]), 3),
                         punish_bias_mean=round(float(np.mean([float(k.get("punish_bias", 0)) for k in rk])), 2))
json.dump(out, open("paper/coach.json", "w"), indent=1)
print(json.dumps(out, indent=1))
