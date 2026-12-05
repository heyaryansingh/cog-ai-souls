"""Which boss knowledge makes planning pay? Sim-search with all boss parameters redrawn except a kept subset."""
import torch, sys, json; torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
from souls_sim.planner import Planner, sim_search
from souls_sim.sim import SoulsSim, nobs
net = Planner(nobs()); net.load_state_dict(torch.load('results/souls_sim/nowm_24M.pt')); net.eval()
SETS = {"timing": ["wind", "hold", "act", "rec", "gap"], "timing+combo": ["wind", "hold", "act", "rec", "gap", "combo"],
        "geometry": ["reach", "arc", "lunge", "track", "ring"], "all-but-timing": ["reach", "arc", "lunge", "track", "ring", "dmg", "combo", "walk", "think", "pref", "read"],
        "timing+combo+geometry": ["wind", "hold", "act", "rec", "gap", "combo", "reach", "arc", "lunge", "track", "ring"]}
for name in sys.argv[1].split(","):
    n = 64; ids = torch.arange(10**6, 10**6 + n)
    sim = SoulsSim(n, seed=123, rules="v2", boss_seed=lambda m, it=iter([ids]): next(it, ids)[:m]); o = sim.obs(); hx = torch.zeros(n, 256)
    fin = torch.zeros(n, dtype=torch.bool); w = 0
    while not fin.all():
        with torch.no_grad(): l, hx2 = net.belief(o, hx)
        a = sim_search(net, sim, torch.arange(n), o, hx, 6, 10, belief=dict(resample=True, keep=SETS[name])); hx = hx2
        o, r, d, info = sim.step(a); w += int((info['win'] & ~fin).sum()); fin |= d
    print(json.dumps(dict(known=name, win=w / n)), flush=True)
