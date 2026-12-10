"""Kept vs wiped move memory for final_c (0.1 s delay): per-boss paired bootstrap over seeds."""
import json, glob, numpy as np, sys
D = sys.argv[1] if len(sys.argv) > 1 else "presentation/results/xfight"
def load(k):
    fs = sorted(glob.glob(f"{D}/c_s*_k{k}.json")); return np.array([json.load(open(f))["wins"] for f in fs]), fs  # seeds x fights x bosses
K, fk = load(1); W, fw = load(0); print("runs", len(fk), len(fw))
for name, A in (("kept", K), ("wiped", W)): print(name, "per fight", A.mean(axis=(0, 2)).round(3))
kb, wb = K.mean(0), W.mean(0)                     # fights x bosses
d_late = kb[1:].mean(0) - wb[1:].mean(0)          # fights 2-4, per boss
jump_k = kb[1:].mean(0) - kb[0]; jump_w = wb[1:].mean(0) - wb[0]
rng = np.random.default_rng(0)
def ci(x):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)]; return x.mean(), *np.percentile(bs, [2.5, 97.5]), (np.array(bs) <= 0).mean()
for n, x in (("kept-wiped fights2-4", d_late), ("kept jump f1->f2-4", jump_k), ("wiped jump f1->f2-4", jump_w)):
    m, lo, hi, p = ci(x); print(f"{n}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] one-sided p~{p:.3f}")
