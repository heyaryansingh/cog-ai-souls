"""Fights to read a new boss: N consecutive fights on each held-out boss. Win rate per fight index for
instinct (network alone), reader+planner (plans with its own learned estimate), and oracle planner (exact boss)."""
import argparse, json, torch
from souls_sim.planner import Planner, sim_search
from souls_sim.reader import BossReader
from souls_sim.sim import SoulsSim, nobs

ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="reader"); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--fights", type=int, default=8); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--ckpt", default="results/souls_sim/nowm_24M.pt")
ap.add_argument("--ids0", type=int, default=10**6 + 500); ap.add_argument("--particles", type=int, default=1); ap.add_argument("--rtemp", type=float, default=0.0); ap.add_argument("--body", default="knight"); ap.add_argument("--rules", default="v2"); ap.add_argument("--diff", type=float, default=1.0); ap.add_argument("--dump", default=""); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--keep_h", action="store_true")
a = ap.parse_args(); torch.set_num_threads(a.threads)
net = Planner(nobs(a.rules)); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
n = a.n; ids = torch.arange(a.ids0, a.ids0 + n)
sim = SoulsSim(n, seed=a.seed, rules=a.rules, difficulty=a.diff, boss_seed=lambda m: ids[:m], body=a.body, body_seed=None if a.body == "knight" else 7); sim.keep_reader = True; reader = BossReader(n); sim.recorder = reader.observe
per = []; M = []; hx = torch.zeros(n, 256)
for f in range(a.fights):
    sim.reset(torch.arange(n)); o = sim.obs(); hx = hx if a.keep_h else torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); w = torch.zeros(n)
    while not fin.all():
        with torch.no_grad(): l, hx2 = net.belief(o, hx)
        if a.mode == "instinct": act = net.heads(l)[0].argmax(1)
        elif a.mode == "fair_oracle": reader.perfect = True; act = sim_search(net, sim, torch.arange(n), o, hx, 6, 10, reader=reader)
        elif a.mode == "oracle": act = sim_search(net, sim, torch.arange(n), o, hx, 6, 10)
        elif a.mode == "hybrid":   # plan only when the boss is mid-move and that move has been read; otherwise instinct
            act = net.heads(l)[0].argmax(1)
            known = (reader.seen[torch.arange(n), sim.b_move] > 0) & (sim.b_state == 1)
            if known.any():
                ki = known.nonzero().squeeze(1); act[ki] = sim_search(net, sim, ki, o, hx, 6, 10, reader=reader, particles=a.particles, rtemp=a.rtemp)
        else: act = sim_search(net, sim, torch.arange(n), o, hx, 6, 10, reader=reader)
        hx = hx2; o, r, d, info = sim.step(act); w += (info["win"] & ~fin).float(); fin |= d
    per.append(round(float(w.mean()), 3)); M.append(w.int().tolist())
    print(json.dumps(dict(mode=a.mode, fight=f + 1, win=per[-1], seen_moves=round(float((reader.seen > 0).float().sum(1).mean()), 2),
                          combos=round(sum(len(c) for c in reader.combos) / n, 2))), flush=True)
print(json.dumps(dict(mode=a.mode, per_fight=per, mean=round(sum(per) / len(per), 3))))
if a.dump: json.dump(dict(mode=a.mode, ckpt=a.ckpt, ids0=a.ids0, wins=M), open(a.dump, "w"))
