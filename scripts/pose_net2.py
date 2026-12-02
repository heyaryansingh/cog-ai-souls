"""H34: a keypoint regressor on arena v2 renders (data from pose_data2.py). Small CNN from scratch on 192x108 frames,
predicts the generalist's 24 egocentric keypoint numbers + distance. Reports the real per-keypoint error in metres
(the quantity H33's noise model assumed), split by distance, on a held-out seed.
usage: python scripts/pose_net2.py --train data/pose2/s1 data/pose2/s2 --test data/pose2/s3 --out results/models/pose2.pt"""
import argparse, json, os
import numpy as np, torch, torch.nn as nn
from PIL import Image

def load(dirs):
    X, Y = [], []
    for d in dirs:
        for r in json.load(open(os.path.join(d, "labels.json"))):
            im = Image.open(os.path.join(d, r["img"])).convert("RGB").resize((192, 108))
            X.append(np.asarray(im, np.uint8)); Y.append(r["y"] + [r["d"] / 5])
    return torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).contiguous(), torch.tensor(Y, dtype=torch.float32)

class PoseNet(nn.Module):
    def __init__(s, no=25):
        super().__init__(); c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(c(3, 32), c(32, 64), c(64, 96), c(96, 128), c(128, 160), nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten())
        s.h = nn.Sequential(nn.Linear(160 * 8, 256), nn.ReLU(), nn.Linear(256, no))
    def forward(s, x): return s.h(s.f(x.float() / 255 - 0.5))

def metres(err):          # err in label units: x,y were /5, height /3
    e = err[:, :24].reshape(-1, 8, 3).clone(); e[..., :2] *= 5; e[..., 2] *= 3; return e

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--train", nargs="+"); ap.add_argument("--test", nargs="+"); ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=25); a = ap.parse_args(); torch.manual_seed(0); torch.set_num_threads(4)
    Xtr, Ytr = load(a.train); Xte, Yte = load(a.test); print("train", len(Xtr), "test", len(Xte), flush=True)
    net = PoseNet(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * ((len(Xtr) + 63) // 64))
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            j = perm[i:i + 64]; x = Xtr[j]
            if np.random.rand() < 0.5: x = (x.float() * float(np.random.uniform(0.7, 1.3))).clamp(0, 255)   # brightness jitter
            loss = nn.functional.smooth_l1_loss(net(x), Ytr[j], beta=0.05); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad(): P = torch.cat([net(Xte[i:i + 256]) for i in range(0, len(Xte), 256)])
        e = metres(P - Yte); print(ep, "test keypoint MAE (m)", round(float(e.abs().mean()), 3), "dist MAE", round(float((P[:, 24] - Yte[:, 24]).abs().mean() * 5), 3), flush=True)
    torch.save(net.state_dict(), a.out)
    d = Yte[:, 24] * 5; e = metres(P - Yte); per_pt = e.norm(dim=-1)          # 3D error per keypoint
    rep = dict(n_test=len(Xte), keypoint_err_m_mean=round(float(per_pt.mean()), 3), keypoint_err_m_median=round(float(per_pt.median()), 3),
               per_axis_mae_m=[round(float(v), 3) for v in e.abs().mean((0, 1))], dist_mae_m=round(float((P[:, 24] - Yte[:, 24]).abs().mean() * 5), 3),
               by_distance={f"{lo}-{hi} m": round(float(per_pt[(d >= lo) & (d < hi)].mean()), 3) for lo, hi in [(0, 2.5), (2.5, 4), (4, 7), (7, 30)] if ((d >= lo) & (d < hi)).any()},
               per_point=[round(float(v), 3) for v in per_pt.mean(0)])
    json.dump(rep, open(a.out.replace(".pt", ".json"), "w"), indent=1); print(json.dumps(rep))
