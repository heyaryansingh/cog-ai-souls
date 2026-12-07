"""Play-style audit: how the agent actually fights in SoulsSim, next to real Elden Ring players (footage stats, H3)
and with 'cheese' indicators (ways of winning a human couldn't or wouldn't use).

python -m souls_sim.audit --mode instinct|hybrid --n 64 --fights 2 [--rules v2|v3]
Frame-level instrumentation via the sim's recorder hook. Prints one JSON row.
"""
import argparse, json, math
import torch
from souls_sim.sim import (SoulsSim, nobs, FPS, IDLE, ROLL, LIGHT, HEAVY, GUARD, HEAL, STUN, B_STALK, B_ATK, B_REC, B_BROKEN,
                           SEG_WIND, SEG_HOLD, SEG_ACT, SEG_REC, NB)


class Audit:
    def __init__(s, sim):
        B = sim.B; s.B = B; z = lambda: torch.zeros(B)
        s.prev_seg = torch.full((B,), -1); s.prev_state = torch.full((B,), -1); s.prev_pst = torch.full((B,), -1)
        s.prev_bhp = sim.b_hp.clone(); s.prev_php = sim.p_hp.clone()
        s.last_roll = torch.full((B,), -1e9); s.open_t = torch.full((B,), -1e9); s.in_open = torch.zeros(B, dtype=torch.bool)
        s.open_atk = z(); s.first_atk = torch.full((B,), -1.0); s.prev_bhit = torch.zeros(B, dtype=torch.bool)
        s.L = dict(roll_lead=[], punish_delay=[], open_atks=[])
        s.c = {k: 0.0 for k in ["frames", "strikes", "rolls", "attacks", "free", "free_idle", "behind", "close", "mid", "far", "deadzone",
                                "wall", "hits_taken", "heals", "whiff_reach", "whiff_arc", "whiff_iframe", "blocked", "kite",
                                "dmg_total", "dmg_behind", "dmg_stalk", "dmg_wind", "dmg_actrec", "dmg_rec", "dmg_broken", "guard_frames"]}
        s.active = torch.ones(B, dtype=torch.bool)

    def frame(s, sim):
        a = s.active & ~sim.done; c = s.c; t = sim.t.float()
        if not a.any(): return
        to_p = sim.p_pos - sim.b_pos; dist = to_p.norm(dim=1)
        bf = torch.stack([torch.cos(sim.b_yaw), torch.sin(sim.b_yaw)], 1)
        behind = (bf * to_p).sum(1) / dist.clamp_min(1e-6) < 0.0           # player is in the boss's back half
        c["frames"] += a.sum().item()
        c["behind"] += (a & behind).sum().item()
        c["close"] += (a & (dist < 2.0)).sum().item(); c["mid"] += (a & (dist >= 2) & (dist < 5)).sum().item(); c["far"] += (a & (dist >= 5)).sum().item()
        c["deadzone"] += (a & (dist > 4.2) & (dist < 5.5)).sum().item()
        c["wall"] += (a & (sim.p_pos.norm(dim=1) > 11.0)).sum().item()
        c["guard_frames"] += (a & (sim.p_state == GUARD)).sum().item()
        # kiting: boss stalking and the player moving away faster than 1.5 m/s
        if hasattr(s, "ppos"):
            vaway = ((sim.p_pos - s.ppos) * (to_p / dist.clamp_min(1e-6)[:, None])).sum(1) * FPS
            c["kite"] += (a & (sim.b_state == B_STALK) & (vaway > 1.5)).sum().item()
        s.ppos = sim.p_pos.clone()
        pst = sim.p_state
        new_roll = a & (pst == ROLL) & (sim.p_t <= 1); new_atk = a & ((pst == LIGHT) | (pst == HEAVY)) & (sim.p_t <= 1)
        c["rolls"] += new_roll.sum().item(); c["attacks"] += new_atk.sum().item()
        s.last_roll = torch.where(new_roll, t, s.last_roll)
        # strikes: boss enters the active segment
        strike = a & (sim.b_state == B_ATK) & (sim.b_seg == SEG_ACT) & (s.prev_seg != SEG_ACT)
        c["strikes"] += strike.sum().item()
        for i in strike.nonzero().flatten().tolist():
            lead = (t[i] - s.last_roll[i]).item() / FPS
            if 0 <= lead <= 1.5: s.L["roll_lead"].append(lead)
        # strike outcome when the active segment ends
        ended = a & (s.prev_seg == SEG_ACT) & ((sim.b_seg != SEG_ACT) | (sim.b_state != B_ATK))
        if ended.any():
            mv = sim.b_move; reach = sim.bp_reach[sim.ar, mv] + 0.4; arc = sim.bp_arc[sim.ar, mv]; ring = sim.bp_ring[sim.ar, mv] > 0
            ang = torch.atan2(to_p[:, 1], to_p[:, 0]) - sim.b_yaw; ang = ((ang + math.pi) % (2 * math.pi) - math.pi).abs()
            miss = ended & ~sim.b_hit
            c["whiff_reach"] += (miss & (dist >= reach)).sum().item()
            c["whiff_arc"] += (miss & (dist < reach) & ~ring & (ang >= arc)).sum().item()
        # damage dealt, by boss state at the moment of the hit
        dd = (s.prev_bhp - sim.b_hp).clamp_min(0) * a
        if dd.sum() > 0:
            c["dmg_total"] += dd.sum().item(); c["dmg_behind"] += (dd * behind).sum().item()
            bs, sg = sim.b_state, sim.b_seg
            c["dmg_stalk"] += (dd * (bs == B_STALK)).sum().item()
            c["dmg_wind"] += (dd * ((bs == B_ATK) & (sg <= SEG_HOLD))).sum().item()
            c["dmg_actrec"] += (dd * ((bs == B_ATK) & (sg >= SEG_ACT))).sum().item()
            c["dmg_rec"] += (dd * (bs == B_REC)).sum().item()
            c["dmg_broken"] += (dd * (bs == B_BROKEN)).sum().item()
        c["hits_taken"] += (a & (pst == STUN) & (sim.p_t <= 1) & (s.prev_pst != STUN)).sum().item()
        c["heals"] += (a & (sim.p_fl < getattr(s, "pfl", sim.p_fl))).sum().item(); s.pfl = sim.p_fl.clone()
        # openings: from the end of a combo's last active frames until the next combo starts
        op_start = a & (sim.b_state == B_STALK) & (s.prev_state == B_ATK)
        op_end = s.in_open & ((sim.b_state == B_ATK) | ~a)
        for i in op_end.nonzero().flatten().tolist():
            s.L["open_atks"].append(s.open_atk[i].item())
            if s.first_atk[i] >= 0: s.L["punish_delay"].append(s.first_atk[i].item())
        s.in_open = (s.in_open & ~op_end) | op_start
        s.open_t = torch.where(op_start, t, s.open_t); s.open_atk = torch.where(op_start, 0.0, s.open_atk)
        s.first_atk = torch.where(op_start, -1.0, s.first_atk)
        hit_in = s.in_open & new_atk
        s.open_atk += hit_in.float()
        s.first_atk = torch.where(hit_in & (s.first_atk < 0), (t - s.open_t) / FPS, s.first_atk)
        s.prev_seg = torch.where(sim.b_state == B_ATK, sim.b_seg, torch.full_like(sim.b_seg, -1)); s.prev_state = sim.b_state.clone()
        s.prev_pst = pst.clone(); s.prev_bhp = sim.b_hp.clone()

    def step(s, sim, btn, free):
        a = s.active & ~sim.done
        s.c["free"] += (a & free).sum().item(); s.c["free_idle"] += (a & free & ((btn == 0) | (btn == 3))).sum().item()

    def summary(s, wins, mins):
        c, L = s.c, s.L; med = lambda x: float(torch.tensor(x).median()) if x else None
        return dict(win=wins, fight_min=round(mins, 2),
                    strikes_per_min=round(c["strikes"] / (c["frames"] / FPS / 60), 1),
                    rolls_per_strike=round(c["rolls"] / max(1, c["strikes"]), 2), attacks_per_strike=round(c["attacks"] / max(1, c["strikes"]), 2),
                    roll_lead_s=med(L["roll_lead"]), punish_delay_s=med(L["punish_delay"]),
                    attacks_per_opening=round(sum(L["open_atks"]) / max(1, len(L["open_atks"])), 2),
                    openings_left=round(sum(1 for x in L["open_atks"] if x == 0) / max(1, len(L["open_atks"])), 2),
                    idle_share=round(c["free_idle"] / max(1, c["free"]), 2),
                    hits_taken_per_min=round(c["hits_taken"] / (c["frames"] / FPS / 60), 2), heals_per_min=round(c["heals"] / (c["frames"] / FPS / 60), 2),
                    dist=dict(close=round(c["close"] / c["frames"], 2), mid=round(c["mid"] / c["frames"], 2), far=round(c["far"] / c["frames"], 2)),
                    cheese=dict(time_behind_boss=round(c["behind"] / c["frames"], 2), dmg_from_behind=round(c["dmg_behind"] / max(1, c["dmg_total"]), 2),
                                dmg_during_windup=round(c["dmg_wind"] / max(1, c["dmg_total"]), 2), dmg_during_strike=round(c["dmg_actrec"] / max(1, c["dmg_total"]), 2),
                                dmg_boss_idle=round(c["dmg_stalk"] / max(1, c["dmg_total"]), 2), dmg_broken=round(c["dmg_broken"] / max(1, c["dmg_total"]), 2), dmg_riposte=round(c["dmg_rec"] / max(1, c["dmg_total"]), 2),
                                whiff_out_of_reach=round(c["whiff_reach"] / max(1, c["strikes"]), 2), whiff_out_of_arc=round(c["whiff_arc"] / max(1, c["strikes"]), 2),
                                kite_share=round(c["kite"] / c["frames"], 3), deadzone_share=round(c["deadzone"] / c["frames"], 2),
                                wall_share=round(c["wall"] / c["frames"], 3), guard_share=round(c["guard_frames"] / c["frames"], 3)))


HUMAN = dict(strikes_per_min=16.4, rolls_per_strike=0.49, attacks_per_strike=0.63, roll_lead_s=0.3, punish_delay_s=1.0, attacks_per_opening=0.61,
             openings_left=0.58, idle_share=0.37, hits_taken_per_min=1.8, heals_per_min=0.86)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="instinct"); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--fights", type=int, default=2); ap.add_argument("--ckpt", default="results/souls_sim/nowm_24M.pt")
    ap.add_argument("--rules", default="v2"); ap.add_argument("--particles", type=int, default=4); ap.add_argument("--ids0", type=int, default=10**6 + 500)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--diff", type=float, default=1.0); ap.add_argument("--sample", action="store_true"); a = ap.parse_args(); torch.set_num_threads(a.threads)
    from souls_sim.planner import Planner, sim_search
    from souls_sim.reader import BossReader
    net = Planner(nobs(a.rules)); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
    n = a.n; ids = torch.arange(a.ids0, a.ids0 + n); ar = torch.arange(n)
    sim = SoulsSim(n, seed=5, rules=a.rules, boss_seed=lambda m: ids[:m], difficulty=a.diff); reader = BossReader(n)
    au = None; wins = 0.0; frames = 0
    for f in range(a.fights):
        sim.reset(ar); au_f = Audit(sim) if au is None else au
        if au is None: au = au_f
        else: au.active = torch.ones(n, dtype=torch.bool); au.prev_bhp = sim.b_hp.clone(); au.in_open[:] = False; del au.ppos
        sim.recorder = lambda s_: (reader.observe(s_), au.frame(s_))
        o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool)
        while not fin.all():
            l, hx2 = net.belief(o, hx); lg = net.heads(l)[0]; act = torch.distributions.Categorical(logits=lg).sample() if a.sample else lg.argmax(1)
            if a.mode == "oracle": act = sim_search(net, sim, ar, o, hx, 6, 10)
            if a.mode == "oracle_notrade": act = sim_search(net, sim, ar, o, hx, 6, 10, no_trade=True)
            if a.mode == "hybrid":
                known = (reader.seen[ar, sim.b_move] > 0) & (sim.b_state == 1)
                if known.any():
                    ki = known.nonzero().squeeze(1); act[ki] = sim_search(net, sim, ki, o, hx, 6, 10, reader=reader, particles=a.particles)
            free = (sim.p_state == IDLE) | (sim.p_state == GUARD); au.step(sim, act % NB, free)
            hx = hx2; o, r, d, info = sim.step(act); wins += (info["win"] & ~fin).sum().item(); fin |= d
        frames += sim.t.sum().item()
    S = au.summary(round(wins / (n * a.fights), 3), au.c["frames"] / (n * a.fights) / FPS / 60)
    print(json.dumps(dict(mode=a.mode, sample=a.sample, rules=a.rules, diff=a.diff, **S)))


if __name__ == "__main__":
    main()
