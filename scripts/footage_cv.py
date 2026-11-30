"""Footage reliability: is the human reference stable across bosses and clips?

1. Margit-only vs Godrick-only feature vectors and the human-vs-human gap (same formula as human_gap.py).
2. Block bootstrap (blocks of B sheets ~ 24 s, resampled within each boss) -> 95% CIs per feature and for the gap
   of each sim tag to the pooled human.
usage: python scripts/footage_cv.py [sim tags ...]
"""
import os, sys, json, glob, tempfile, shutil
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from footage_player import stats
from human_gap import FEATS, feats, idle_frac
from footage_player import sim_stats

ROOT = "results/hl/footage_annotations"
B = 10


def blocks():
    out = []
    for d in sorted(glob.glob(f"{ROOT}/*")):
        sh = sorted(glob.glob(f"{d}/sheet_*.json"))
        for i in range(0, len(sh), B):
            out.append((os.path.basename(d).split("_")[0], d, sh[i:i + B]))
    return out


def block_stat(d, sh):
    t = tempfile.mkdtemp()
    shutil.copy(f"{d}/meta.json", t)
    if os.path.exists(f"{d}/bossbar.json"): shutil.copy(f"{d}/bossbar.json", t)
    for f in sh: os.symlink(os.path.abspath(f), os.path.join(t, os.path.basename(f)))
    S = stats([t]); shutil.rmtree(t)
    return S


def pool(Ss):
    """Aggregate block stats into the 7 human_gap features."""
    c = dict(minutes=0, rolls=0, attacks=0, strikes=0); P = {}; lead = []; pun = []; apo = []
    for S in Ss:
        for k in c: c[k] += S["counts"][k]
        for k, v in S["counts"]["player"].items(): P[k] = P.get(k, 0) + v
        lead += S["raw"]["roll_lead"]; pun += S["raw"]["punish_delay"]; apo += S["raw"]["attacks_per_opening"]
    ps = {k: v for k, v in P.items() if k not in ("unknown", "menu_or_cutscene", "dead")}
    st = max(c["strikes"], 1)
    return dict(rolls_per_strike=c["rolls"] / st, attacks_per_strike=c["attacks"] / st,
                roll_lead_s=float(np.median(lead)) if lead else 0.0, punish_delay_s=float(np.median(pun)) if pun else 0.0,
                attacks_per_opening=float(np.mean(apo)) if apo else 0.0, idle_openings=float(np.mean([x == 0 for x in apo])) if apo else 0.0,
                idle_frac=(ps.get("idle", 0) + ps.get("guard", 0)) / max(1, sum(ps.values())))


def gap(f, h):
    return float(np.mean([abs(np.log(max(f[k], 0.02) / max(h[k], 0.02))) for k in FEATS]))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    BL = [(b, block_stat(d, sh)) for b, d, sh in blocks()]
    by = {}
    for b, S in BL: by.setdefault(b, []).append(S)
    H = pool([S for _, S in BL]); M = pool(by["margit"]); G = pool(by["godrick"])
    out = dict(pooled=H, margit=M, godrick=G, gap_margit_vs_godrick=gap(M, G), n_blocks={k: len(v) for k, v in by.items()})
    sims = {t: feats(sim_stats(t), idle=idle_frac(t)) for t in sys.argv[1:]}
    boot = {k: [] for k in FEATS}; bg = {t: [] for t in sims}; bmg = []
    for _ in range(1000):
        rs = {b: [v[i] for i in rng.integers(0, len(v), len(v))] for b, v in by.items()}
        h = pool(rs["margit"] + rs["godrick"])
        for k in FEATS: boot[k].append(h[k])
        bmg.append(gap(pool(rs["margit"]), pool(rs["godrick"])))
        for t, f in sims.items(): bg[t].append(gap(f, h))
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    out["ci95"] = {k: ci(v) for k, v in boot.items()}
    out["gap_margit_vs_godrick_ci95"] = ci(bmg)
    out["sim_gap"] = {t: dict(gap=round(gap(f, H), 3), ci95=ci(bg[t]), vs_margit=round(gap(f, M), 3), vs_godrick=round(gap(f, G), 3))
                      for t, f in sims.items()}
    json.dump(out, open("results/hl/footage_cv.json", "w"), indent=1)
    r = lambda d: {k: round(v, 2) for k, v in d.items()}
    print("pooled ", r(H)); print("margit ", r(M)); print("godrick", r(G))
    print("blocks", out["n_blocks"], "gap M vs G", round(out["gap_margit_vs_godrick"], 3), out["gap_margit_vs_godrick_ci95"])
    print("ci95", out["ci95"])
    for t, v in out["sim_gap"].items(): print(t, v)
