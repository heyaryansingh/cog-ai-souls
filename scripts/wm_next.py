"""H15: predict the boss's NEXT move (the one after the current move ends): recurrent world model vs the planner's
transition counts (previous move, distance band, my action class), scored at the last step of each boss move (the
moment the planner samples its next move in imagination). Train seeds 1-2, test seed 3.
usage: WMX_OUT=results/wm_next_b6.pt python scripts/wm_next.py TAG [TAG ...]
"""
import sys, os, json, collections
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_neural import load, featurise, MOVES, ME

torch.set_num_threads(2); torch.manual_seed(0)
UC = {"idle": 0, "move": 0, "roll": 1, "light": 2, "heavy": 2, "guard": 3, "hitstun": 4, "heal": 5}


def targets(F):
    Y, E, CTX = [], [], []
    for f in F:
        n = len(f); y = np.full(n, -100, np.int64); end = np.zeros(n, bool); ctx = [None] * n
        seg_start = 0
        for i in range(n):
            if i == n - 1 or f[i + 1]["boss"] != f[i]["boss"]:
                if i < n - 1:
                    nxt = f[i + 1]["boss"]; y[seg_start:i + 1] = MOVES.index(nxt) if nxt in MOVES else 0
                    end[i] = True
                seg_start = i + 1
            d = f[i]["d"]; ctx[i] = (f[i]["boss"], int(d > 2.5) + int(d > 5.0), UC.get(f[i]["me"], 0))
        Y.append(y); E.append(end); CTX.append(ctx)
    return Y, E, CTX


def counts(trY, trE, trC, teY, teE, teC):
    t = collections.defaultdict(collections.Counter); t2 = collections.defaultdict(collections.Counter)
    for y, e, c in zip(trY, trE, trC):
        for i in np.nonzero(e)[0]: t[c[i]][y[i]] += 1; t2[c[i][:2]][y[i]] += 1
    L = []
    for y, e, c in zip(teY, teE, teC):
        for i in np.nonzero(e)[0]:
            a = t[c[i]]; b = t2[c[i][:2]]
            p = np.array([a[k] + 0.3 * b[k] + 0.2 for k in range(len(MOVES))], float)
            L.append(-np.log(p[y[i]] / p.sum()))
    return float(np.mean(L))


class Net(nn.Module):
    def __init__(self, d, h=128):
        super().__init__(); self.enc = nn.Sequential(nn.Linear(d, h), nn.ELU()); self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, len(MOVES))

    def forward(self, x, h0=None):
        z, h = self.gru(self.enc(x), h0); return self.out(z), h


def train(trX, trY, teX, teY, teE, epochs=12, L=96):
    net = Net(trX[0].shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3); ce = nn.CrossEntropyLoss(ignore_index=-100)
    ch = [(x[s:s + L], y[s:s + L]) for x, y in zip(trX, trY) for s in range(0, len(x), L)]
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        rng.shuffle(ch)
        for b in range(0, len(ch), 32):
            B = ch[b:b + 32]; T = max(len(c[0]) for c in B)
            X = torch.zeros(len(B), T, trX[0].shape[1]); Y = torch.full((len(B), T), -100, dtype=torch.long)
            for i, (x, y) in enumerate(B): X[i, :len(x)] = torch.from_numpy(x); Y[i, :len(x)] = torch.from_numpy(y)
            lo, _ = net(X); loss = ce(lo.reshape(-1, len(MOVES)), Y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    L_ = []
    with torch.no_grad():
        for x, y, e in zip(teX, teY, teE):
            lo, _ = net(torch.from_numpy(x)[None]); lp = torch.log_softmax(lo[0], -1).numpy()
            for i in np.nonzero(e)[0]: L_.append(-lp[i, y[i]])
    return float(np.mean(L_)), net


if __name__ == "__main__":
    tags = sys.argv[1:]
    trF, a1 = load(tags, [1, 2]); teF, a2 = load(tags, [3]); ACTS = sorted(a1 | a2)
    trX = featurise(trF, ACTS)[0]; teX = featurise(teF, ACTS)[0]
    trY, trE, trC = targets(trF); teY, teE, teC = targets(teF)
    n_end = int(sum(e.sum() for e in teE))
    c = counts(trY, trE, trC, teY, teE, teC); print(f"test move transitions {n_end}; count tables next-move LL {c:.3f}")
    g, net = train(trX, trY, teX, teY, teE); print(f"GRU world model next-move LL {g:.3f}")
    torch.save(dict(state=net.state_dict(), acts=ACTS, d_in=trX[0].shape[1]), os.environ.get("WMX_OUT", "results/wm_next.pt"))
    json.dump(dict(tags=tags, n=n_end, counts=c, gru=g), open(os.environ.get("WMX_OUT", "results/wm_next.pt").replace(".pt", ".json"), "w"))
