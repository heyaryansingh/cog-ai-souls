"""H14: does a learned neural world model (recurrent latent state, Dreamer/RSSM-style, and a memoryless MLP) predict the
boss better than the planner's count tables?

Data: per-step fight traces (results/hl/*_sN.trace.jsonl; 0.1 s steps). Train on seeds 1-2, test on seed 3 (different
fights). Targets at step t: the boss's move at t+1 (what it does next, incl. continuing) and whether I take damage in
t+1..t+3 (the hit model). Baseline = smoothed count tables on the same discretised context the planner uses
(move, time-in-move bin, distance bin [, my state]). Metrics: test log-loss (lower = better) and hit AUC.
usage: python scripts/wm_neural.py TAG [TAG ...]   (e.g. all boss-3 sets)
"""
import sys, json, glob, os, collections
import numpy as np
import torch, torch.nn as nn

torch.set_num_threads(2); torch.manual_seed(0)
MOVES = ["idle", "walk", "strafe", "stunned", "slice", "chop", "spin", "stab", "leap", "whirl"]
ME = ["idle", "move", "roll", "light", "heavy", "guard", "hitstun", "heal"]


def load(tags, seeds):
    acts = set(); F = []
    for t in tags:
        for s in seeds:
            for fn in glob.glob(f"results/hl/{t}_s{s}.trace.jsonl"):
                cur, fid = [], None
                for l in open(fn):
                    r = json.loads(l)
                    if r["fight"] != fid:
                        if len(cur) > 10: F.append(cur)
                        cur, fid = [], r["fight"]
                    cur.append(r); acts.add(r["act"])
                if len(cur) > 10: F.append(cur)
    return F, acts


def featurise(F, ACTS):
    X, YM, YH, CT = [], [], [], []
    for f in F:
        n = len(f); x = np.zeros((n, len(MOVES) + len(ME) + len(ACTS) + 5), np.float32)
        ym = np.zeros(n, np.int64); yh = np.zeros(n, np.float32); ct = []
        for i, r in enumerate(f):
            m = MOVES.index(r["boss"]) if r["boss"] in MOVES else 0
            me = ME.index(r["me"]) if r["me"] in ME else 0
            x[i, m] = 1; x[i, len(MOVES) + me] = 1; x[i, len(MOVES) + len(ME) + ACTS.index(r["act"])] = 1
            j = len(MOVES) + len(ME) + len(ACTS)
            # only what is known at step t: the damage I took on the *previous* step (row t's "took" happens after t)
            x[i, j:j + 5] = [min(r["boss_t"], 3) / 3, min(r["d"], 12) / 12, r.get("side", 0) / 180.0, r["hp"] / 100,
                             float(i > 0 and f[i - 1]["took"] > 0)]
            nxt = f[min(i + 1, n - 1)]["boss"]; ym[i] = MOVES.index(nxt) if nxt in MOVES else 0
            yh[i] = float(any(f[k]["took"] > 0 for k in range(i + 1, min(i + 4, n))))
            ct.append((m, min(int(r["boss_t"] / 0.2), 15), min(int(r["d"] / 0.5), 17), me))
        X.append(x); YM.append(ym); YH.append(yh); CT.append(ct)
    return X, YM, YH, CT


def counts_eval(trCT, trYM, trYH, teCT, teYM, teYH):
    nm = collections.defaultdict(lambda: np.zeros(len(MOVES))); nm2 = collections.defaultdict(lambda: np.zeros(len(MOVES)))
    hh = collections.defaultdict(lambda: [0.0, 0.0]); hh2 = collections.defaultdict(lambda: [0.0, 0.0])
    for ct, ym, yh in zip(trCT, trYM, trYH):
        for (m, tb, db, me), a, h in zip(ct, ym, yh):
            nm[(m, tb, db)][a] += 1; nm2[(m, tb)][a] += 1
            q = hh[(m, tb, db, me)]; q[0] += 1; q[1] += h; q2 = hh2[(m, tb, db)]; q2[0] += 1; q2[1] += h
    lm, lh, P, Y = [], [], [], []
    for ct, ym, yh in zip(teCT, teYM, teYH):
        for (m, tb, db, me), a, h in zip(ct, ym, yh):
            back = nm2[(m, tb)]; c = nm[(m, tb, db)] + 2.0 * (back + 0.1) / (back.sum() + 0.1 * len(MOVES))
            lm.append(-np.log(c[a] / c.sum()))
            q2 = hh2[(m, tb, db)]; pb = (q2[1] + 0.05) / (q2[0] + 1); q = hh[(m, tb, db, me)]
            p = (q[1] + 2 * pb) / (q[0] + 2); p = min(max(p, 1e-3), 1 - 1e-3)
            lh.append(-(h * np.log(p) + (1 - h) * np.log(1 - p))); P.append(p); Y.append(h)
    return float(np.mean(lm)), float(np.mean(lh)), auc(np.array(Y), np.array(P))


def auc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


class Net(nn.Module):
    def __init__(self, d_in, rec, h=128):
        super().__init__()
        self.rec = rec
        self.enc = nn.Sequential(nn.Linear(d_in, h), nn.ELU())
        self.core = nn.GRU(h, h, batch_first=True) if rec else nn.Sequential(nn.Linear(h, h), nn.ELU())
        self.hm = nn.Linear(h, len(MOVES)); self.hh = nn.Linear(h, 1)

    def forward(self, x):
        z = self.enc(x)
        z = self.core(z)[0] if self.rec else self.core(z)
        return self.hm(z), self.hh(z).squeeze(-1)


def train_eval(trX, trYM, trYH, teX, teYM, teYH, rec, epochs=12, L=64):
    net = Net(trX[0].shape[1], rec); opt = torch.optim.Adam(net.parameters(), 1e-3)
    chunks = []
    for x, ym, yh in zip(trX, trYM, trYH):
        for s in range(0, len(x), L): chunks.append((x[s:s + L], ym[s:s + L], yh[s:s + L]))
    rng = np.random.default_rng(0); ce = nn.CrossEntropyLoss(); bce = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        rng.shuffle(chunks)
        for b in range(0, len(chunks), 32):
            B = chunks[b:b + 32]; T = max(len(c[0]) for c in B)
            X = torch.zeros(len(B), T, trX[0].shape[1]); YM = torch.full((len(B), T), -100, dtype=torch.long); YH = torch.zeros(len(B), T); M = torch.zeros(len(B), T)
            for i, (x, ym, yh) in enumerate(B):
                X[i, :len(x)] = torch.from_numpy(x); YM[i, :len(x)] = torch.from_numpy(ym); YH[i, :len(x)] = torch.from_numpy(yh); M[i, :len(x)] = 1
            lm, lh = net(X)
            loss = ce(lm.reshape(-1, len(MOVES)), YM.reshape(-1)) + (bce(lh, YH) * 0 + (nn.functional.binary_cross_entropy_with_logits(lh, YH, reduction="none") * M).sum() / M.sum())
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); lm_, lh_, P, Y = [], [], [], []
    with torch.no_grad():
        for x, ym, yh in zip(teX, teYM, teYH):
            a, h = net(torch.from_numpy(x)[None])
            lm_.append(nn.functional.cross_entropy(a[0], torch.from_numpy(ym), reduction="none").numpy())
            p = torch.sigmoid(h[0]).clamp(1e-3, 1 - 1e-3).numpy(); P.append(p); Y.append(yh)
            lh_.append(-(yh * np.log(p) + (1 - yh) * np.log(1 - p)))
    P = np.concatenate(P); Y = np.concatenate(Y)
    return float(np.concatenate(lm_).mean()), float(np.concatenate(lh_).mean()), auc(Y, P), net


if __name__ == "__main__":
    tags = sys.argv[1:]
    trF, a1 = load(tags, [1, 2]); teF, a2 = load(tags, [3]); ACTS = sorted(a1 | a2)
    tr = featurise(trF, ACTS); te = featurise(teF, ACTS)
    print("train fights", len(trF), "steps", sum(len(f) for f in trF), "| test fights", len(teF), "steps", sum(len(f) for f in teF))
    out = {}
    out["counts"] = counts_eval(tr[3], tr[1], tr[2], te[3], te[1], te[2]); print("count tables  next-move LL %.3f  hit LL %.3f  hit AUC %.3f" % out["counts"])
    r = train_eval(tr[0], tr[1], tr[2], te[0], te[1], te[2], rec=False); out["mlp"] = r[:3]; print("MLP (no memory) next-move LL %.3f  hit LL %.3f  hit AUC %.3f" % r[:3])
    r = train_eval(tr[0], tr[1], tr[2], te[0], te[1], te[2], rec=True); out["gru"] = r[:3]; print("GRU world model next-move LL %.3f  hit LL %.3f  hit AUC %.3f" % r[:3])
    torch.save(dict(state=r[3].state_dict(), acts=ACTS, d_in=tr[0][0].shape[1]), os.environ.get("WMN_OUT", "results/wm_neural_gru.pt"))
    json.dump(dict(tags=tags, **out), open(os.environ.get("WMN_JSON", "results/wm_neural.json"), "w"), indent=1)
