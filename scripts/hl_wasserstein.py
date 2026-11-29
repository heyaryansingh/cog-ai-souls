"""Distance of each player's behaviour distributions from a reference player (human, or the scripted expert as a stand-in).

usage: python scripts/hl_wasserstein.py --ref human base r5 r6 expert random
For each feature: 1-D Wasserstein distance (in the feature's units) between pooled traces; for the action mix, total
variation distance. Lower = more like the reference. Bootstrap over fights gives a 90% interval for the summary score.
"""
import argparse, json, glob
import numpy as np
from scipy.stats import wasserstein_distance

ATK = ("light", "heavy")


def load(tag):
    rows = []
    for fn in sorted(glob.glob(f"results/hl/{tag}_s[0-9].trace.jsonl")):
        s = fn.split("_s")[-1].split(".")[0]
        for l in open(fn):
            r = json.loads(l)
            if r.get("summary"): continue
            r["fight"] = (s, r["fight"]); rows.append(r)
    return rows


def kind(act):
    if act.endswith("roll"): return "roll"
    if act.endswith(ATK): return "attack"
    if act.endswith("guard"): return "guard"
    if act.endswith("heal"): return "heal"
    if act == "none": return "idle"
    if any(x in act for x in ("left", "right")) and not act.startswith(("fwd+", "back+")): return "lateral"
    if act.startswith(("back", )): return "back"
    if "left" in act or "right" in act: return "lateral"
    return "fwd"


KINDS = ["idle", "fwd", "back", "lateral", "roll", "attack", "guard", "heal"]


def features(rows):
    free = [r for r in rows if r["free"] and r["act"] != "-"]
    f = {"dist": [r["d"] for r in free],
         "dist_at_attack": [r["d"] for r in free if r["act"].endswith(ATK)],
         "dist_at_roll": [r["d"] for r in free if r["act"].endswith("roll")],
         "roll_time_in_boss_move": [r["boss_t"] for r in free if r["act"].endswith("roll") and r["boss"] not in ("idle", "walk", "strafe", "stunned")],
         "attack_time_in_boss_move": [r["boss_t"] for r in free if r["act"].endswith(ATK) and r["boss"] not in ("idle", "walk", "strafe", "stunned")]}
    gaps, runs = [], []
    by = {}
    for r in free: by.setdefault(r["fight"], []).append(r)
    for fr in by.values():
        ta = [r["t"] for r in fr if r["act"].endswith(ATK)]
        gaps += list(np.diff(ta) / 30.0)
        k0, n = None, 0
        for r in fr:
            k = kind(r["act"])
            if k == k0: n += 1
            else:
                if k0 is not None: runs.append(n * 0.1)
                k0, n = k, 1
    f["attack_gap_s"] = gaps; f["action_run_s"] = runs
    c = np.array([sum(kind(r["act"]) == k for r in free) for k in KINDS], float)
    f["_mix"] = c / max(1, c.sum())
    return f


def dist(fa, fb):
    out = {}
    for k in fa:
        if k == "_mix": out["action_mix_tv"] = 0.5 * float(np.abs(fa[k] - fb[k]).sum())
        elif len(fa[k]) and len(fb[k]): out[k] = wasserstein_distance(fa[k], fb[k])
        else: out[k] = float("nan")
    return out


def score(d, scale):
    return float(np.nanmean([d[k] / scale[k] for k in d]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", default="human"); ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("tags", nargs="+"); a = ap.parse_args()
    ref = load(a.ref); fr = features(ref)
    # scale: the reference's own spread (std) for each continuous feature, 0.5 for the mix, so features are comparable
    scale = {k: (np.std(v) if len(v) > 1 else 1.0) for k, v in fr.items() if k != "_mix"}; scale["action_mix_tv"] = 0.5
    rng = np.random.default_rng(0); res = {}
    for tag in a.tags:
        rows = load(tag); d = dist(features(rows), fr); s = score(d, scale)
        fights = sorted({r["fight"] for r in rows}); byf = {f: [r for r in rows if r["fight"] == f] for f in fights}
        bs = []
        for _ in range(a.boot):
            pick = rng.choice(len(fights), len(fights))
            bs.append(score(dist(features([r for i in pick for r in byf[fights[i]]]), fr), scale))
        res[tag] = dict(score=round(s, 3), ci90=[round(float(np.percentile(bs, 5)), 3), round(float(np.percentile(bs, 95)), 3)],
                        **{k: round(v, 3) for k, v in d.items()})
        print(tag, json.dumps(res[tag]))
    json.dump(res, open(f"results/hl/wass_vs_{a.ref}.json", "w"), indent=1)
