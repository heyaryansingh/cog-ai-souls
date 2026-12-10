"""How does the agent survive boss swings? Per swing: hit / rolled through / blocked / whiffed (out of reach)."""
import sys, torch
sys.path.insert(0, "/home/user/cog-ai-souls")
from souls_sim.sim import SoulsSim, nobs
from souls_sim.planner import Planner, sim_search
from souls_sim.reader import BossReader
torch.set_num_threads(1)
ck, mode, n, diff = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
net = Planner(nobs("v3")); net.load_state_dict(torch.load(ck, map_location="cpu")); net.eval()
ids = torch.arange(1002000, 1002000 + n); ar = torch.arange(n)
sim = SoulsSim(n, seed=21, rules="v3", difficulty=diff, boss_seed=lambda m: ids[:m]); rd = BossReader(n); sim.recorder = rd.observe
o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool)
C = dict(swings=0, hit=0, rolled=0, blocked=0, steps=0, close=0, rolls=0, wins=0, timeouts=0, recs=0, rec_hits=0)
prev_seg = sim.b_seg.clone(); HS = {}
with torch.no_grad():
    while not fin.all():
        l, hx2 = net.belief(o, hx); lg0 = net.heads(l)[0]
        if 'nt' in mode:   # perceived wind-up (aux head, observations only) -> don't start an attack into it
            wu = net.aux_seg(l).argmax(1) <= 1; am = torch.zeros(lg0.shape[1], dtype=torch.bool); am[2::6] = True; am[5::6] = True
            lg0 = lg0.masked_fill(wu[:, None] & am[None], -1e9)
        if 'nh' in mode:   # heavies only into a perceived recovery/break (an opening), never from neutral
            opening = (net.aux_seg(l).argmax(1) == 3) | (sim.obs()[:, 0] < 0)  # aux seg 3 = recovery
            hm = torch.zeros(lg0.shape[1], dtype=torch.bool); hm[5::6] = True
            lg0 = lg0.masked_fill(~opening[:, None] & hm[None], -1e9)
        if 'nd' in mode:   # don't drink while it sees a wind-up/swing coming
            wu2 = net.aux_seg(l).argmax(1) <= 2; hm2 = torch.zeros(lg0.shape[1], dtype=torch.bool); hm2[4::6] = True
            lg0 = lg0.masked_fill(wu2[:, None] & hm2[None], -1e9)
        act = lg0.argmax(1)
        if mode.startswith("hybrid"):
            known = ((rd.seen[ar, sim.b_move] > 0) | ('all' in mode)) & (sim.b_state == 1)
            if known.any(): ki = known.nonzero().squeeze(1); act[ki] = sim_search(net, sim, ki, o, hx, 6, 10, reader=rd, particles=4, dodge_cands='dc' in mode, no_trade='nt' in mode, hp_w=float(__import__('os').environ.get('HPW','0')))
        if mode.endswith("reflex"):   # learned-perception reflex: the aux head's predicted time-to-hit (from observations only) triggers a side roll
            tta = net.aux_t(l)[:, 0] * 30; sg = net.aux_seg(l).argmax(1)
            dist = (sim.b_pos - sim.p_pos).norm(dim=1); free = (sim.p_state == 0) | (sim.p_state == 4)
            lo, hi = float(__import__("os").environ.get("RLO", "8")), float(__import__("os").environ.get("RHI", "17"))
            go = free & (sg <= 1) & (tta >= lo) & (tta <= hi) & (dist < 5.0) & (sim.p_st > 0)
            act = torch.where(go, torch.full_like(act, 3 * 6 + 1), act)
        if 'rr' in mode:   # reader reflex: per-boss timing the reader has learned (wind length, earliest delayed-swing release) -> roll so the i-frames cover the hit
            mv = sim.b_move; seen = rd.seen[ar, mv] > 0; atk = sim.b_state == 1
            hmin = torch.where(rd.holdmin[ar, mv] < 1e8, rd.holdmin[ar, mv], torch.zeros_like(rd.segf))
            tta = torch.where(sim.b_seg == 0, rd.wind[ar, mv] - rd.segf + hmin, hmin - rd.segf)
            dist = (sim.b_pos - sim.p_pos).norm(dim=1); free = (sim.p_state == 0) | (sim.p_state == 4)
            lo, hi = float(__import__("os").environ.get("RLO", "8")), float(__import__("os").environ.get("RHI", "14"))
            go = free & atk & seen & (sim.b_seg <= 1) & (tta >= lo) & (tta <= hi) & (dist < 6.0) & (sim.p_st > 0)
            act = torch.where(go, torch.full_like(act, 3 * 6 + 1), act)
        segb = sim.b_seg.clone(); stb = sim.b_state.clone()
        st_before = sim.p_state.clone(); o, r, d, info = sim.step(act); hx = hx2
        hm = (~fin) & (info['hit_taken'] > 0)
        for v in st_before[hm].tolist(): HS[v] = HS.get(v, 0) + 1
        live = ~fin
        C["swings"] += int((live & (sim.b_state == 1) & (sim.b_seg == 2) & ~((stb == 1) & (segb == 2))).sum())
        C["hit"] += int((live & (info["hit_taken"] > 0)).sum()); C["rolled"] += int((live & (info["roll_dodge"] > 0)).sum()); C["blocked"] += int((live & (info["blocked"] > 0)).sum())
        C["steps"] += int(live.sum()); C["close"] += int((live & ((sim.b_pos - sim.p_pos).norm(dim=1) < 1.3)).sum())
        C["rolls"] += int((live & (act % 6 == 1)).sum()); C["wins"] += int((info["win"] & live).sum()); C["timeouts"] += int((info["timeout"] & live).sum()); C["recs"] += int((live & (sim.b_state == 1) & (sim.b_seg == 3) & ~((stb == 1) & (segb == 3))).sum()); C["rec_hits"] += int((live & (info["hit_dealt"] > 0) & (((sim.b_state == 1) & (sim.b_seg == 3)) | (sim.b_state == 3))).sum())
        fin |= d
s = C["swings"]; print("hit while state (0 idle,1 roll,2 light,3 heavy,4 guard,5 heal):", HS); print(ck.split("/")[-1], mode, diff, C, f"| per swing: hit {C['hit']/s:.2f} rolled {C['rolled']/s:.2f} blocked {C['blocked']/s:.2f} whiff {1-(C['hit']+C['rolled']+C['blocked'])/s:.2f} | time <1.3m {C['close']/C['steps']:.2f}")
