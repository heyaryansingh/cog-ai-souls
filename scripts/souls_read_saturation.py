"""How fast does the reader's knowledge saturate? For each boss swing in fights 1-3 against the same held-out boss,
record whether its move had already been fully read (a completed wind-up seen before). Instinct policy, final model."""
import json, torch
from souls_sim.planner import Planner
from souls_sim.sim import SoulsSim, nobs
torch.set_num_threads(1)
n = 48; ids = torch.arange(10**6 + 500, 10**6 + 500 + n)
net = Planner(nobs("v3")); net.load_state_dict(torch.load("results/souls_sim/final_b.pt", map_location="cpu")); net.eval()
sim = SoulsSim(n, seed=11, rules="v3", difficulty=0.8, boss_seed=lambda m: ids[:m]); sim.keep_reader = True
out = []
for f in range(3):
    sim.reset(torch.arange(n)); o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); k = torch.zeros(n, dtype=torch.long)
    while not fin.all():
        with torch.no_grad(): l, hx = net.belief(o, hx); act = net.heads(l)[0].argmax(1)
        s0, w0 = sim.rd.seen.clone(), sim.rd.wind.clone()
        o, r, d, info = sim.step(act)
        new = (sim.rd.seen > s0) & ~fin[:, None]
        for i, m in new.nonzero().tolist():
            out.append(dict(fight=f + 1, boss=i, swing=int(k[i]), t=float(sim.t[i]) / 30, known=bool(w0[i, m] > 0))); k[i] += 1
        fin |= d
json.dump(out, open("results/souls_sim/read_saturation.json", "w"))
import collections
for f in (1, 2, 3):
    z = [x["known"] for x in out if x["fight"] == f]; print(f, len(z), sum(z) / len(z))
