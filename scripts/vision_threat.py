"""H17b: a fast pixels-to-situation network: from the last 3 frames (grayscale 160x90, 0.2 s apart) predict the boss's
move, time into it, distance, my bearing in the boss's frame, and THREAT (I get hit within 0.3 s). This is what the
planner is currently told by the engine; the question is how much of it pixels recover, and how fast.
Train seed 1, test seed 2 (unseen fights). Baselines: majority class / mean / threat base rate.
usage: python scripts/vision_threat.py data/vision/b6_s1 data/vision/b6_s2 [--epochs 15]"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
from PIL import Image

torch.set_num_threads(2); torch.manual_seed(0)
MOVES = ["idle", "walk", "strafe", "stunned", "slice", "chop", "spin", "stab", "leap", "whirl"]
EP = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 15


def load(src):
    R = [json.loads(l) for l in open(os.path.join(src, "labels.jsonl"))]
    R = [r for r in R if os.path.exists(os.path.join(src, r["img"]))]
    by = {(r["fight"], r["step"]): r for r in R}; ev = 2 if len(R) > 1 and R[1]["step"] - R[0]["step"] == 2 else 1
    X, Y = [], []
    for r in R:
        seq = [by.get((r["fight"], r["step"] - j * ev)) for j in (2, 1, 0)]
        if any(s is None for s in seq): continue
        X.append(np.stack([np.asarray(Image.open(os.path.join(src, s["img"])).convert("L").resize((160, 90)), np.uint8) for s in seq]))
        Y.append((MOVES.index(r["boss"]) if r["boss"] in MOVES else 0, min(r["boss_t"], 3) / 3, min(r["d"], 12) / 12,
                  np.sin(np.radians(r["side"])), np.cos(np.radians(r["side"])), np.nan if r.get("threat") is None else r["threat"]))
    return np.stack(X), np.array(Y, np.float32)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(c(3, 24), c(24, 48), c(48, 64), c(64, 96), c(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.move = nn.Linear(128, len(MOVES)); s.reg = nn.Linear(128, 4); s.thr = nn.Linear(128, 1)

    def forward(s, x):
        z = s.f(x.float() / 255.0); return s.move(z), s.reg(z), s.thr(z).squeeze(-1)


def auc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


if __name__ == "__main__":
    trX, trY = load(sys.argv[1]); teX, teY = load(sys.argv[2]); print("train", len(trX), "test", len(teX), "threat rate", np.nanmean(trY[:, 5]))
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    tr_rate = np.nanmean(trY[:, 5]) if (~np.isnan(trY[:, 5])).any() else 0.05; pw = torch.tensor((1 - tr_rate) / max(tr_rate, 1e-3))
    rng = np.random.default_rng(0)
    for ep in range(EP):
        net.train(); idx = rng.permutation(len(trX))
        for b in range(0, len(idx), 64):
            j = idx[b:b + 64]; x = torch.from_numpy(trX[j]); y = torch.from_numpy(trY[j])
            if rng.random() < 0.5: x = x.flip(-1); y = y.clone(); y[:, 3] = -y[:, 3]       # mirror: bearing flips side
            lm, lr, lt = net(x)
            loss = nn.functional.cross_entropy(lm, y[:, 0].long()) + 4 * nn.functional.mse_loss(lr, y[:, 1:5]) + \
                (nn.functional.binary_cross_entropy_with_logits(lt, y[:, 5].nan_to_num(0), pos_weight=pw, reduction="none") * ~y[:, 5].isnan()).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); P = []
    with torch.no_grad():
        t0 = time.time()
        for b in range(0, len(teX), 256): P.append([t.numpy() for t in net(torch.from_numpy(teX[b:b + 256]))])
        ms = (time.time() - t0) / len(teX) * 1000
    lm = np.concatenate([p[0] for p in P]); lr = np.concatenate([p[1] for p in P]); lt = np.concatenate([p[2] for p in P])
    maj = np.bincount(trY[:, 0].astype(int), minlength=len(MOVES)).argmax()
    out = dict(n_train=len(trX), n_test=len(teX), ms_per_frame=round(ms, 2),
               move_acc=float((lm.argmax(1) == teY[:, 0]).mean()), move_acc_majority=float((teY[:, 0] == maj).mean()),
               boss_t_mae_s=float(np.abs(lr[:, 0] - teY[:, 1]).mean() * 3), boss_t_mae_s_mean=float(np.abs(trY[:, 1].mean() - teY[:, 1]).mean() * 3),
               dist_mae_m=float(np.abs(lr[:, 1] - teY[:, 2]).mean() * 12), dist_mae_m_mean=float(np.abs(trY[:, 2].mean() - teY[:, 2]).mean() * 12),
               bearing_mae_deg=float(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(lr[:, 2], lr[:, 3]) - np.arctan2(teY[:, 3], teY[:, 4]))))).mean())),
               threat_auc=auc(teY[ok, 5], lt[ok]) if (ok := ~np.isnan(teY[:, 5])).sum() else None, threat_n=int(ok.sum()), threat_rate=float(np.nanmean(teY[:, 5])) if ok.sum() else None)
    print(json.dumps(out, indent=1)); os.makedirs("results/vision", exist_ok=True)
    json.dump(out, open("results/vision/threat_net.json", "w"), indent=1); torch.save(net.state_dict(), "results/vision/threat_net.pt")
