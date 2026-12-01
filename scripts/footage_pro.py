"""H16: pros (RL1 no-hit runs) vs regular players vs agents, on the 7 human-gap features (boss-bar filtered).
Block bootstrap within each set. usage: python scripts/footage_pro.py [sim tags ...]"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import footage_cv as CV
from human_gap import FEATS, feats, idle_frac
from footage_player import sim_stats


def blocks(root):
    out = []
    for d in sorted(glob.glob(f"{root}/*")):
        sh = sorted(glob.glob(f"{d}/sheet_*.json"))
        for i in range(0, len(sh), CV.B): out.append(CV.block_stat(d, sh[i:i + CV.B]))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R = blocks("results/hl/footage_annotations"); P = blocks("results/hl/footage_annotations_pro")
    hR, hP = CV.pool(R), CV.pool(P)
    sims = {t: feats(sim_stats(t), idle=idle_frac(t)) for t in sys.argv[1:]}
    bp = {k: [] for k in FEATS}; bg = []; bs = {t: ([], []) for t in sims}
    for _ in range(1000):
        r = CV.pool([R[i] for i in rng.integers(0, len(R), len(R))]); p = CV.pool([P[i] for i in rng.integers(0, len(P), len(P))])
        for k in FEATS: bp[k].append(p[k])
        bg.append(CV.gap(r, p))
        for t, f in sims.items(): bs[t][0].append(CV.gap(f, p)); bs[t][1].append(CV.gap(f, r))
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    out = dict(regular=hR, pro=hP, pro_ci={k: ci(v) for k, v in bp.items()}, gap_pro_vs_regular=CV.gap(hR, hP), gap_pro_vs_regular_ci=ci(bg),
               n_blocks=dict(regular=len(R), pro=len(P)),
               sims={t: dict(feats=f, gap_pro=round(CV.gap(f, hP), 3), gap_pro_ci=ci(bs[t][0]), gap_regular=round(CV.gap(f, hR), 3), gap_regular_ci=ci(bs[t][1])) for t, f in sims.items()})
    json.dump(out, open("results/hl/footage_pro.json", "w"), indent=1)
    r = lambda d: {k: round(v, 2) for k, v in d.items()}
    print("regular", r(hR)); print("pro    ", r(hP)); print("pro ci", out["pro_ci"])
    print("blocks", out["n_blocks"], "gap pro vs regular", round(out["gap_pro_vs_regular"], 3), out["gap_pro_vs_regular_ci"])
    for t, v in out["sims"].items(): print(t, "vs pro", v["gap_pro"], v["gap_pro_ci"], "vs regular", v["gap_regular"], v["gap_regular_ci"], r(v["feats"]))
