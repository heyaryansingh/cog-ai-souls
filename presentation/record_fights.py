"""Record every frame of the evaluated fights, using exactly the evaluation loop of scripts/souls_reader_eval.py
(instinct mode: the frozen network alone), so filmed fights are the scored fights. Saves numpy arrays per frame.
usage: python presentation/record_fights.py --ckpt results/souls_sim/final_b.pt --ids0 1005000 --n 48 --fights 2 --out rec.npz"""
import argparse, json, numpy as np, torch
from souls_sim.planner import Planner
from souls_sim.reader import BossReader
from souls_sim.sim import SoulsSim, nobs

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--ids0", type=int, default=1005000)
ap.add_argument("--n", type=int, default=48); ap.add_argument("--fights", type=int, default=2); ap.add_argument("--diff", type=float, default=0.8)
ap.add_argument("--seed", type=int, default=11); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--out", required=True)
a = ap.parse_args(); torch.set_num_threads(a.threads)
net = Planner(nobs("v3")); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
n = a.n; ids = torch.arange(a.ids0, a.ids0 + n)
sim = SoulsSim(n, seed=a.seed, rules="v3", difficulty=a.diff, boss_seed=lambda m: ids[:m]); sim.keep_reader = True
reader = BossReader(n)
F = []
def rec(s):
    reader.observe(s)
    F.append(np.concatenate([s.p_pos.numpy(), s.p_yaw[:, None].numpy(), s.p_state[:, None].float().numpy(), s.p_t[:, None].numpy(),
                             s.p_hp[:, None].numpy(), s.p_st[:, None].numpy(), s.p_fl[:, None].numpy(),
                             s.b_pos.numpy(), s.b_yaw[:, None].numpy(), s.b_state[:, None].float().numpy(), s.b_seg[:, None].float().numpy(),
                             s.b_move[:, None].float().numpy(), (s.b_hp.clamp_min(0) / s.bp_hp)[:, None].numpy(), s.b_segt[:, None].numpy(),
                             s.done[:, None].float().numpy()], 1).astype(np.float32))
sim.recorder = rec
fights = []; wins = []
for f in range(a.fights):
    F.clear(); sim.reset(torch.arange(n)); o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); w = torch.zeros(n)
    while not fin.all():
        with torch.no_grad(): l, hx2 = net.belief(o, hx)
        act = net.heads(l)[0].argmax(1)
        hx = hx2; o, r, d, info = sim.step(act); w += (info["win"] & ~fin).float(); fin |= d
    fights.append(np.stack(F, 0)); wins.append(w.int().numpy())
    print(json.dumps(dict(fight=f + 1, win=round(float(w.mean()), 3), frames=len(F))), flush=True)
geo = dict(reach=sim.bp_reach.numpy(), arc=sim.bp_arc.numpy(), ring=sim.bp_ring.numpy(), lunge=sim.bp_lunge.numpy(), arena=sim.bp_arena.numpy())
np.savez_compressed(a.out, ids=ids.numpy(), wins=np.stack(wins), **{f"fight{i}": x for i, x in enumerate(fights)}, **geo)
