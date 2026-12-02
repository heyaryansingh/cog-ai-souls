"""H34: the pose net's real error as a noise model: residual std per distance band, keypoint and axis (forward, side,
height, in metres) on the held-out seed, plus the bias. Feeds RL_PMODEL in rl_generalist.py.
usage: python scripts/pose_err_model.py results/models/pose2.pt data/pose2/s3 results/models/pose2_err.json"""
import json, sys, numpy as np, torch
sys.path.insert(0, "scripts"); from pose_net2 import PoseNet, load, metres
m, d, out = sys.argv[1:4]; net = PoseNet(); net.load_state_dict(torch.load(m)); net.eval(); X, Y = load([d])
with torch.no_grad(): P = torch.cat([net(X[i:i + 256]) for i in range(0, len(X), 256)])
e = metres(P - Y).numpy(); dist = Y[:, 24].numpy() * 5; de = (P[:, 24] - Y[:, 24]).numpy() * 5
B = [0, 2.5, 4, 7, 99]; rep = dict(bands=B, std=[], bias=[], dist_std=[], n=[])
for lo, hi in zip(B[:-1], B[1:]):
    k = (dist >= lo) & (dist < hi); rep["n"].append(int(k.sum()))
    rep["std"].append(e[k].std(0).round(3).tolist()); rep["bias"].append(e[k].mean(0).round(3).tolist()); rep["dist_std"].append(round(float(de[k].std()), 3))
json.dump(rep, open(out, "w")); print(json.dumps(dict(n=rep["n"], dist_std=rep["dist_std"], tip_std=[s[7] for s in rep["std"]], hand_std=[s[1] for s in rep["std"]])))
