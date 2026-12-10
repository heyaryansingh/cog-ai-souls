"""Print one concrete observation (final agent, held-out boss 1,000,500, fight 2, mid-wind-up of a read move)."""
import json, torch
from souls_sim.planner import Planner
from souls_sim.sim import SoulsSim, nobs, B_ATK, SEG_WIND
torch.set_num_threads(1); torch.manual_seed(0)
net = Planner(nobs("v3")); net.load_state_dict(torch.load("results/souls_sim/final_b.pt", map_location="cpu")); net.eval()
sim = SoulsSim(1, seed=11, rules="v3", difficulty=0.8, boss_seed=lambda m: torch.tensor([10**6 + 500] * m)); sim.keep_reader = True
for f in range(2):
    sim.reset(torch.arange(1)); o = sim.obs(); hx = torch.zeros(1, 256); done = False; hit = None
    while not done:
        with torch.no_grad(): l, hx = net.belief(o, hx); a = net.heads(l)[0].argmax(1)
        if f == 1 and sim.b_state[0] == B_ATK and sim.b_seg[0] == SEG_WIND and 8 <= sim.b_segt[0] <= 10 and sim.rd.wind[0, sim.b_move[0]] > 0:
            hit = o[0]; break
        o, r, d, info = sim.step(a); done = bool(d[0])
o = hit.tolist(); m = int(sim.b_move[0]); rd = sim.rd; orc = sim.oracle()
names = ["dist/10", "face_f", "face_r", "bvel_f", "bvel_r"] + [f"pose{i}" for i in range(8)] + ["boss_attacking", "boss_broken", "boss_hp", "posture(hidden=0)",
         "my_hp", "stamina", "flasks/4"] + [f"pstate{i}" for i in range(8)] + ["pstate_t", "wall_dist", "wall_f", "wall_r", "clock"] + [f"q{i}" for i in range(16)] + \
        ["read?", "seen/5", "w/30", "hmin/30", "hmax/30", "e/30", "tauR/30", "tau_hat/30", "sigma_hat/30"]
for n_, v in zip(names, o): print(f"{n_:>18s} {v:+.3f}")
print("move", m, "true wind", float(sim.bp_wind[0, m]), "true hold now", float(sim.b_hold[0]), "elapsed", float(sim.b_segt[0]), "true tta", float(orc["t_to_active"][0]))
print("reader: seen", float(rd.seen[0, m]), "wind", float(rd.wind[0, m]), "holdmin", float(rd.holdmin[0, m]), "holdmax", float(rd.holdmax[0, m]), "nhold", float(rd.nhold[0, m]))
print("reader moves read:", (rd.wind[0] > 0).int().tolist(), "combos", len(rd.combos[0]))
