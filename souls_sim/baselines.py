"""Reference policies for validating SoulsSim: random, and a scripted expert that reads the privileged boss state."""
import torch
from souls_sim.sim import SoulsSim, NB, BTN, B_ATK, B_REC, B_BROKEN, B_STALK, SEG_REC, SEG_ACT, IDLE, GUARD


def random_policy(sim):
    return torch.randint(0, 54, (sim.B,), device=sim.dev)


def expert(sim, roll_lead=4, heal_hp=45):
    """Roll through swings that will connect, punish recoveries and stance breaks, keep spacing, heal when safe."""
    o = sim.oracle(); dist = (sim.b_pos - sim.p_pos).norm(dim=1)
    reach = sim._mv("reach") + 0.4 + 1.0
    threat = (o["state"] == B_ATK) & (o["seg"] <= 1) & (o["t_to_active"] <= roll_lead + 3 * 0) & (o["t_to_active"] >= 0) & (dist < reach + sim._mv("lunge"))
    threat = threat | ((o["state"] == B_ATK) & (o["seg"] == SEG_ACT) & (dist < reach))
    open_ = (o["state"] == B_BROKEN) | ((o["state"] == B_ATK) & (o["seg"] == SEG_REC) & (sim.b_segt < sim._mv("rec") - 12)
             & ~((sim.b_ci + 1 < 4) & (sim.bp_combo[sim.ar, sim.b_combo, (sim.b_ci + 1).clamp(max=3)] >= 0)))
    # window: the next boss swing is far enough away that a light attack finishes (startup + active + recovery) first
    busy = (o["state"] == B_ATK) & (o["seg"] <= SEG_ACT)
    t_free = torch.where(busy, o["t_to_active"], torch.full_like(dist, 99.0))
    open_ = open_ | ((o["state"] == B_STALK) & (sim.b_t + sim.pp_lstart + sim.pp_lact + 6 < sim.bp_think))
    open_ = open_ | (busy & (t_free > sim.pp_lstart + sim.pp_lact + sim.pp_lrec + 4))
    d = torch.where(dist > sim.pp_reach + 0.9, 1, torch.where(dist < 1.6, 5, 0))   # approach / back off / hold
    b = torch.zeros_like(d)
    b = torch.where(open_ & (dist < sim.pp_reach + 0.9) & (sim.p_st > 15), BTN["light"], b)
    d = torch.where(open_ & (dist >= sim.pp_reach + 0.9), 1, d)
    safe = (o["state"] == B_STALK) & (dist > 6)
    b = torch.where(safe & (sim.p_hp < heal_hp) & (sim.p_fl > 0), BTN["heal"], b)
    d = torch.where((o["state"] == B_STALK) & (sim.p_hp < heal_hp) & (dist < 6) & (sim.p_fl > 0), 5, d)
    b = torch.where(threat & (sim.p_st > 10), BTN["roll"], b)
    d = torch.where(threat, 3, d)    # roll sideways (right of the boss line)
    return d * NB + b


def evaluate(policy, B=512, seed=0, **kw):
    sim = SoulsSim(B, seed=seed, **kw); sim.reset_all(); done_any = torch.zeros(B, dtype=torch.bool)
    res = dict(win=0, lose=0, timeout=0); ev = {}
    while not done_any.all():
        o, r, d, info = sim.step(policy(sim))
        for k in res: res[k] += int((info[k] & ~done_any).sum())
        for k in ("roll_dodge", "hit_taken", "hit_dealt", "blocked", "heal", "stance_break", "wall"):
            ev[k] = ev.get(k, 0) + float((info[k] * (~done_any)).sum())
        done_any |= d
    return {k: v / B for k, v in res.items()}, {k: round(v / B, 2) for k, v in ev.items()}
