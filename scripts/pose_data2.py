"""H34: keypoint dataset from arena v2 renders, to replace H33's noise model with a real pose detector. The generalist
fights in render mode; every k-th step saves the frame (320x180) and the labels the generalist reads: boss bones + blade
points in my egocentric frame (x forward to the boss / 5, y side / 5, height / 3; 8 points), plus the distance.
usage: python scripts/pose_data2.py --model results/rl/gen9.pt --seed 1 --fights 6 --out data/pose2/s1 --port 23000"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("RL_TAU", "1"); os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_VARMIX"] = "1"
import rl_generalist as G
from godot_env import GodotArena

def labels(o):
    p = np.array(o["player_xy"], float); b = np.array(o["boss_xy"], float); f = b - p; d = float(np.linalg.norm(f)); f /= max(d, 1e-6)
    s = np.array([-f[1], f[0]]); y = []
    for q in list(o["boss_bones"]) + list(o["blade"]):
        r = np.array([q[0] - p[0], q[2] - p[1]]); y += [float(r @ f) / 5, float(r @ s) / 5, q[1] / 3]
    return y, d

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--fights", type=int, default=6)
    ap.add_argument("--out"); ap.add_argument("--port", type=int, default=23000); ap.add_argument("--every", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    st = torch.load(a.model); net = G.Net(st["body.0.weight"].shape[1]); net.load_state_dict(st); net.eval()
    g = GodotArena(port=a.port, seed=a.seed, boss=10, render=True); rows = []
    for k in range(a.fights):
        o = g.reset(1000 * a.seed + 7000 + k); S = [G.feats(o, None)] * G.STACK; t = 0
        while not o["done"]:
            if t % a.every == 0:
                path = os.path.abspath(os.path.join(a.out, f"f{k}_{t:05d}.png")); g.shot(path); y, d = labels(o)
                rows.append(dict(img=os.path.basename(path), fight=k, step=t, y=y, d=d, move=o["boss_move"]))
            with torch.no_grad(): lg, _ = net(torch.from_numpy(np.concatenate(S))[None])
            o2 = g.step(int(torch.distributions.Categorical(logits=lg[0]).sample()), 3); S = S[1:] + [G.feats(o2, o)]; o = o2; t += 1
    g.close(); json.dump(rows, open(os.path.join(a.out, "labels.json"), "w")); print(len(rows), "frames")
