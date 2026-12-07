"""Per-boss statistics from souls_reader_eval --dump files: win rate with a bootstrap CI over bosses (rliable-style,
Agarwal et al. 2021), paired difference between two methods on the same bosses, fight 1 vs last fight, and deaths
before the first win. usage: python scripts/souls_stats.py A.json [B.json ...]  (pairs compare each file to the first)"""
import json, sys
import numpy as np


def load(f):
    d = json.load(open(f)); return np.array(d["wins"], dtype=float).T        # (bosses, fights)


def boot(x, fn=np.mean, n=5000, seed=0):
    r = np.random.default_rng(seed); i = r.integers(0, len(x), (n, len(x)))
    v = np.array([fn(x[j]) for j in i]); return float(fn(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def summary(W):
    per = W.mean(1); first = np.array([np.argmax(r) if r.any() else len(r) for r in W])
    return dict(win=boot(per), fight1=boot(W[:, 0]), last=boot(W[:, -1]), learn=boot(W[:, -1] - W[:, 0]),
                late_minus_early=boot(W[:, len(W[0]) // 2:].mean(1) - W[:, :len(W[0]) // 2].mean(1)),
                deaths_to_first_win_median=float(np.median(first)), never_won=float((first == len(W[0])).mean()))


if __name__ == "__main__":
    fs = sys.argv[1:]; W0 = load(fs[0])
    for f in fs:
        W = load(f); S = summary(W)
        print(f, json.dumps({k: (tuple(round(x, 3) for x in v) if isinstance(v, tuple) else round(v, 3)) for k, v in S.items()}))
        if f != fs[0] and W.shape == W0.shape:
            print("  paired diff vs", fs[0], tuple(round(x, 3) for x in boot(W.mean(1) - W0.mean(1))))
