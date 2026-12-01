"""H17c: pixels-to-situation v2. Same targets as H17b (boss move, time into move, distance, my bearing, threat) but the
network also gets (a) a 64x64 crop around the boss box for each of the last 3 frames (0.2 s apart), so the boss's pose
is seen at useful resolution, and (b) the boss / player box geometry (centre, size; from the detector at run time, from
the engine labels here). Train on the first seed dir(s), test on the last (unseen fights).
usage: python scripts/vision_threat2.py TRAIN_DIR [TRAIN_DIR ...] TEST_DIR [--epochs 20] [--out results/vision/threat2]"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
from PIL import Image

torch.set_num_threads(3); torch.manual_seed(0)
MOVES = ["idle", "walk", "strafe", "stunned", "slice", "chop", "spin", "stab", "leap", "whirl", "stomp"]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
def opt(k, d): return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
EP = opt("--epochs", 20); OUT = opt("--out", "results/vision/threat2")
args = [a for a in args if a not in (str(EP), OUT)]


def geom(b):
    if not b: return [0.0, 0.0, 0.0, 0.0]
    x0, y0, x1, y1 = b; return [(x0 + x1) / 640, (y0 + y1) / 360, (x1 - x0) / 320, (y1 - y0) / 180]


def crop(img, b, n=64):
    if not b: return np.zeros((n, n), np.uint8)
    x0, y0, x1, y1 = b; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0) * 0.6 + 4
    return np.asarray(img.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s))).resize((n, n)), np.uint8)


def load(src):
    R = [json.loads(l) for l in open(os.path.join(src, "labels.jsonl"))]
    R = [r for r in R if os.path.exists(os.path.join(src, r["img"]))]
    by = {(r["fight"], r["step"]): r for r in R}; ev = 2
    imgs = {}
    def im(r):
        if r["img"] not in imgs: imgs[r["img"]] = Image.open(os.path.join(src, r["img"])).convert("L")
        return imgs[r["img"]]
    F, C, G, Y = [], [], [], []
    for r in R:
        seq = [by.get((r["fight"], r["step"] - j * ev)) for j in (2, 1, 0)]
        if any(s is None for s in seq): continue
        F.append(np.stack([np.asarray(im(s).resize((160, 90)), np.uint8) for s in seq]))
        C.append(np.stack([crop(im(s), s.get("boss_box")) for s in seq]))
        G.append(sum((geom(s.get("boss_box")) + geom(s.get("player_box")) for s in seq), []))
        Y.append((MOVES.index(r["boss"]) if r["boss"] in MOVES else 0, min(r["boss_t"], 3) / 3, min(r["d"], 12) / 12,
                  np.sin(np.radians(r["side"])), np.cos(np.radians(r["side"])), np.nan if r.get("threat") is None else r["threat"]))
        if len(imgs) > 64: imgs.clear()
    return np.stack(F), np.stack(C), np.array(G, np.float32), np.array(Y, np.float32)


def branch(i):
    c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU())
    return nn.Sequential(c(i, 32), c(32, 64), c(64, 96), c(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())


class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.f = branch(3); s.c = branch(3); s.g = nn.Sequential(nn.Linear(24, 64), nn.ReLU())
        s.h = nn.Sequential(nn.Linear(128 + 128 + 64, 192), nn.ReLU())
        s.move = nn.Linear(192, len(MOVES)); s.reg = nn.Linear(192, 4); s.thr = nn.Linear(192, 1)

    def forward(s, f, c, g):
        z = s.h(torch.cat([s.f(f.float() / 255), s.c(c.float() / 255), s.g(g)], 1))
        return s.move(z), s.reg(z), s.thr(z).squeeze(-1)


def auc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


if __name__ == "__main__":
    parts = [load(d) for d in args[:-1]]; tr = [np.concatenate([p[i] for p in parts]) for i in range(4)]; te = load(args[-1])
    print("train", len(tr[0]), "test", len(te[0]))
    net = Net(); opt_ = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    rate = np.nanmean(tr[3][:, 5]) if (~np.isnan(tr[3][:, 5])).any() else 0.05; pw = torch.tensor((1 - rate) / max(rate, 1e-3))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt_, 3e-3, total_steps=EP * ((len(tr[0]) + 63) // 64))
    rng = np.random.default_rng(0)
    for ep in range(EP):
        net.train()
        for b in range(0, len(tr[0]), 64):
            j = rng.permutation(len(tr[0]))[:64] if b else rng.permutation(len(tr[0]))[:64]
            f, c, g, y = (torch.from_numpy(a[j]) for a in tr)
            if rng.random() < 0.5:                                    # mirror: bearing and box x flip
                f, c = f.flip(-1), c.flip(-1); y = y.clone(); y[:, 3] = -y[:, 3]; g = g.clone(); g[:, 0::4] = 1 - g[:, 0::4]
            lm, lr, lt = net(f, c, g); ok = ~y[:, 5].isnan()
            loss = nn.functional.cross_entropy(lm, y[:, 0].long()) + 4 * nn.functional.mse_loss(lr, y[:, 1:5]) + \
                (nn.functional.binary_cross_entropy_with_logits(lt, y[:, 5].nan_to_num(0), pos_weight=pw, reduction="none") * ok).mean()
            opt_.zero_grad(); loss.backward(); opt_.step(); sched.step()
    net.eval(); P = []
    with torch.no_grad():
        t0 = time.time()
        for b in range(0, len(te[0]), 256): P.append([t.numpy() for t in net(*(torch.from_numpy(a[b:b + 256]) for a in te[:3]))])
        ms = (time.time() - t0) / len(te[0]) * 1000
    lm = np.concatenate([p[0] for p in P]); lr = np.concatenate([p[1] for p in P]); lt = np.concatenate([p[2] for p in P]); Y = te[3]
    maj = np.bincount(tr[3][:, 0].astype(int), minlength=len(MOVES)).argmax(); ok = ~np.isnan(Y[:, 5])
    out = dict(n_train=len(tr[0]), n_test=len(Y), ms_per_frame=round(ms, 2),
               move_acc=float((lm.argmax(1) == Y[:, 0]).mean()), move_acc_majority=float((Y[:, 0] == maj).mean()),
               boss_t_mae_s=float(np.abs(lr[:, 0] - Y[:, 1]).mean() * 3), boss_t_mae_s_mean=float(np.abs(tr[3][:, 1].mean() - Y[:, 1]).mean() * 3),
               dist_mae_m=float(np.abs(lr[:, 1] - Y[:, 2]).mean() * 12), dist_mae_m_mean=float(np.abs(tr[3][:, 2].mean() - Y[:, 2]).mean() * 12),
               bearing_mae_deg=float(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(lr[:, 2], lr[:, 3]) - np.arctan2(Y[:, 3], Y[:, 4]))))).mean())),
               threat_auc=auc(Y[ok, 5], lt[ok]) if ok.sum() else None, threat_rate=float(Y[ok, 5].mean()) if ok.sum() else None)
    print(json.dumps(out, indent=1)); os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".json", "w"), indent=1); torch.save(net.state_dict(), OUT + ".pt")
