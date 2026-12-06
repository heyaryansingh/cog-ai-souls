"""Unknown controls + unknown boss: a fresh control scheme every fight (held-out schemes) on held-out bosses.
The controls reader probes the pad at the start of each fight; after that the policy's intended action is remapped.
mode instinct: network alone after probing; hybrid: boss reader + robust planner after probing; identity: normal controls, hybrid."""
import argparse, json, torch
from souls_sim.planner import Planner, sim_search
from souls_sim.reader import BossReader
from souls_sim.ctrl_reader import CtrlReader
from souls_sim.sim import SoulsSim, nobs

ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="hybrid"); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--fights", type=int, default=8); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--ckpt", default="results/souls_sim/nowm_24M.pt")
ap.add_argument("--ids0", type=int, default=10**6 + 500); ap.add_argument("--particles", type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.threads)
net = Planner(nobs()); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
n = a.n; ids = torch.arange(a.ids0, a.ids0 + n); ar = torch.arange(n)
sim = SoulsSim(n, seed=11, rules="v2", boss_seed=lambda m: ids[:m], ctrl_seed=None if a.mode == "identity" else "mix_test")
reader = BossReader(n); sim.recorder = reader.observe; cr = CtrlReader(n)
per = []
for f in range(a.fights):
    sim.reset(ar); cr.reset_all(); o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); w = torch.zeros(n)
    while not fin.all():
        with torch.no_grad():
            l, hx2 = net.belief(o, hx); intended = net.heads(l)[0].argmax(1)
            if a.mode in ("hybrid", "identity"):
                known = (reader.seen[ar, sim.b_move] > 0) & (sim.b_state == 1)
                if a.mode == "hybrid": known &= torch.tensor(cr.done)
                if known.any():
                    ki = known.nonzero().squeeze(1)
                    intended[ki] = sim_search(net, sim, ki, o, hx, 6, 10, reader=reader, particles=a.particles, ident_ctrl=a.mode == "hybrid")
        act = intended if a.mode == "identity" else torch.tensor([cr.act(i, sim, int(intended[i])) for i in range(n)])
        hx = hx2; o, r, d, info = sim.step(act); w += (info["win"] & ~fin).float(); fin |= d
    per.append(round(float(w.mean()), 3))
    print(json.dumps(dict(mode=a.mode, fight=f + 1, win=per[-1], probed=sum(cr.done))), flush=True)
print(json.dumps(dict(mode=a.mode, per_fight=per, mean=round(sum(per) / len(per), 3))))
