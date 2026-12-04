"""Record a win of the recurrent agent (rl_meta RNet) on a real boss 10 variant: search seeds headless, then replay
the winning seed with the movie writer (same arena seed, same torch seed = same fight).
usage: RL_TAU=1 python scripts/record_meta.py --ckpt results/rl/meta3.pt --var 100105 --out results/videos/meta3_v100105"""
import argparse, os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_generalist as G, rl_meta as M
os.environ["ARENA_PROJECT"] = "godot_arena2"
for k in ("ARENA_VARMIX", "ARENA_VAR"): os.environ.pop(k, None)
from godot_env import GodotArena

def fight(g, net, var, seed):
    torch.manual_seed(seed); hx = torch.zeros(1, net.gru.hidden_size); pa = torch.zeros(1, dtype=torch.long); pr = torch.zeros(1); pd = torch.zeros(1)
    o = g.reset(seed, var=var); S = [G.feats(o, None)] * G.BUF; n = 0
    while not o["done"]:
        with torch.no_grad(): lg, _, hx = net.step(torch.from_numpy(G.present(S))[None], pa, pr, pd, hx)
        act = torch.distributions.Categorical(logits=lg).sample(); o2 = g.step(int(act), 3)
        r = G.KD * (o["boss_hp"] - o2["boss_hp"]) / o2["boss_hp_max"] - G.KH * (o["player_hp"] - o2["player_hp"]) / 100
        pa = act; pr = torch.tensor([float(np.clip(r, -5, 5))]); pd = torch.tensor([float(o2["done"])])
        S = S[1:] + [G.feats(o2, o)]; o = o2; n += 1
    return o["outcome"], o["player_hp"], n, o.get("var_spd")

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="results/rl/meta3.pt"); ap.add_argument("--var", type=int, default=100105)
ap.add_argument("--out", default="results/videos/meta3"); ap.add_argument("--port", type=int, default=59000); ap.add_argument("--tries", type=int, default=12)
a = ap.parse_args()
st = torch.load(a.ckpt); net = M.RNet(st["body.0.weight"].shape[1] - G.NA - 2); net.load_state_dict(st); net.eval()
g = GodotArena(port=a.port, boss=10); best = None
for s in range(a.tries):
    out, hp, n, spd = fight(g, net, a.var, 1000 + s); print(s, out, round(hp), n, spd, flush=True)
    if out == "win" and (best is None or hp > best[1]): best = (1000 + s, hp)
g.close()
if best is None: sys.exit("no win")
os.makedirs(os.path.dirname(a.out), exist_ok=True); avi = os.path.abspath(a.out + ".avi")
g = GodotArena(port=a.port + 50, boss=10, movie=avi); res = fight(g, net, a.var, best[0]); g.close()
print(json.dumps(dict(seed=best[0], headless_hp=best[1], movie=res)))
