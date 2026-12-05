"""Behaviour probes: is the agent playing smart, beyond its win rate?

Measured per frame on held-out bosses (privileged sim state is used only to score, never as input):
  dodge_normal   share of in-reach swings without a held wind-up that the agent avoided (rolled through or blocked)
  dodge_delayed  the same for delayed swings (held wind-up >= 6 frames). Panic rollers fall for these
  patience       dodge_delayed / dodge_normal (1 = delays don't fool it)
  punish         share of the boss's full recovery windows (end of a combo) in which the agent lands a hit
  heal_safe      share of heals that complete without being hit
  wall_time      share of time within 1.2 m of the arena wall
  hits_per_min   hits taken per minute; win, dmg
"""
import argparse, json
import torch
from souls_sim.sim import SoulsSim, nobs, B_ATK, SEG_ACT, SEG_REC, ROLL, HEAL, STUN, GUARD, ARENA_R, P_RAD, L


class Probe:
    def __init__(s, B):
        z = lambda: torch.zeros(B); s.c = {k: z() for k in ("sw_n", "av_n", "sw_d", "av_d", "win_open", "win_hit", "heal_n", "heal_ok",
                                                         "wall", "frames", "hits")}
        s.prev_seg = torch.full((B,), -1, dtype=torch.long); s.prev_bhp = None; s.in_win = torch.zeros(B, dtype=torch.bool)
        s.healing = torch.zeros(B, dtype=torch.bool); s.prev_php = None; s.alive = torch.ones(B, dtype=torch.bool)

    def __call__(s, sim):
        a = s.alive.float(); seg = sim.b_seg; atk = sim.b_state == B_ATK
        dist = (sim.b_pos - sim.p_pos).norm(dim=1)
        onset = atk & (seg == SEG_ACT) & (s.prev_seg != SEG_ACT)
        inreach = dist < sim._mv("reach") + sim._mv("lunge") * 0.5 + 0.6
        delayed = sim.b_hold >= 6
        if s.prev_php is None: s.prev_php = sim.p_hp.clone(); s.prev_bhp = sim.b_hp.clone()
        # outcome of the swing is known a few frames later; approximate: avoided = not hit during the active frames.
        s.pend = getattr(s, "pend", torch.zeros_like(a)); s.pend_d = getattr(s, "pend_d", torch.zeros_like(a, dtype=torch.bool))
        s.pend_hit = getattr(s, "pend_hit", torch.zeros_like(a, dtype=torch.bool))
        hit_now = (sim.p_hp < s.prev_php - 2.0) & (sim.p_state == STUN)
        # close pending swings when active ends
        closing = (s.pend > 0) & ~(atk & (seg == SEG_ACT))
        s.c["sw_d"] += (closing & s.pend_d).float() * a; s.c["av_d"] += (closing & s.pend_d & ~s.pend_hit).float() * a
        s.c["sw_n"] += (closing & ~s.pend_d).float() * a; s.c["av_n"] += (closing & ~s.pend_d & ~s.pend_hit).float() * a
        s.pend = torch.where(closing, 0.0, s.pend); s.pend_hit = s.pend_hit & ~closing
        newp = onset & inreach
        s.pend = torch.where(newp, 1.0, s.pend); s.pend_d = torch.where(newp, delayed, s.pend_d); s.pend_hit = s.pend_hit & ~newp
        s.pend_hit = s.pend_hit | ((s.pend > 0) & hit_now)
        # punish windows: final recovery of a combo
        nxt = sim.bp_combo[sim.ar, sim.b_combo, (sim.b_ci + 1).clamp(max=L - 1)]
        final = atk & (seg == SEG_REC) & ~((sim.b_ci + 1 < L) & (nxt >= 0))
        open_ = final & (s.prev_seg != SEG_REC); s.c["win_open"] += open_.float() * a
        s.in_win = (s.in_win | open_) & final
        dealt = sim.b_hp < s.prev_bhp - 1e-3
        s.c["win_hit"] += (s.in_win & dealt).float() * a; s.in_win = s.in_win & ~dealt
        # heals
        st = sim.p_state == HEAL; start = st & (sim.p_t <= 1)
        s.c["heal_n"] += start.float() * a; s.healing = s.healing | start
        ok = s.healing & sim.p_heal_done; s.c["heal_ok"] += ok.float() * a; s.healing = s.healing & ~sim.p_heal_done & st
        s.c["wall"] += (sim.p_pos.norm(dim=1) > ARENA_R - P_RAD - 1.2).float() * a; s.c["frames"] += a; s.c["hits"] += hit_now.float() * a
        s.prev_seg = seg.clone(); s.prev_php = sim.p_hp.clone(); s.prev_bhp = sim.b_hp.clone()

    def summary(s):
        S = {k: float(v.sum()) for k, v in s.c.items()}; f = lambda a, b: round(a / b, 3) if b else None
        dn, dd = f(S["av_n"], S["sw_n"]), f(S["av_d"], S["sw_d"])
        return dict(dodge_normal=dn, dodge_delayed=dd, patience=round(dd / dn, 3) if dn and dd is not None else None, punish=f(S["win_hit"], S["win_open"]),
                    heal_safe=f(S["heal_ok"], S["heal_n"]), heals_per_fight=round(S["heal_n"] / len(s.alive), 2), wall_time=f(S["wall"], S["frames"]),
                    hits_per_min=round(S["hits"] / (S["frames"] / 1800), 2))


@torch.no_grad()
def run(policy_fn, n=256, ids0=10**6, seed=7, **kw):
    ids = torch.arange(ids0, ids0 + n)
    sim = SoulsSim(n, seed=seed, boss_seed=lambda m, it=iter([ids]): next(it, ids)[:m], **kw)
    pr = Probe(n); sim.recorder = pr; o = sim.obs(); state = None; fin = torch.zeros(n, dtype=torch.bool); w = torch.zeros(n); dmg = torch.zeros(n)
    while not fin.all():
        act, state = policy_fn(o, state, sim)
        o, r, d, info = sim.step(act)
        w += (info["win"] & ~fin).float(); dmg = torch.where(d & ~fin, info["dmg_dealt"], dmg); fin |= d; pr.alive = ~fin
    return dict(win=round(float(w.mean()), 3), dmg=round(float(dmg.mean()), 3), **pr.summary())


def agent_fn(kind, ckpt, search=False):
    if kind == "expert":
        from souls_sim.baselines import expert
        return lambda o, st, sim: (expert(sim, roll_lead=6), None)
    if kind == "random":
        return lambda o, st, sim: (torch.randint(0, 54, (o.shape[0],)), None)
    if kind == "planner":
        from souls_sim.planner import Planner; net = Planner(nobs()); net.load_state_dict(torch.load(ckpt)); net.eval()
        def f(o, hx, sim):
            hx = torch.zeros(o.shape[0], net.gru.hidden_size) if hx is None else hx
            l, hx = net.belief(o, hx)
            a = net.search(l)[0] if search else torch.distributions.Categorical(logits=net.heads(l)[0]).sample()
            return a, hx
        return f
    from souls_sim.train_ppo import RecPolicy; net = RecPolicy(nobs()); net.load_state_dict(torch.load(ckpt)); net.eval()
    def g(o, hx, sim):
        hx = torch.zeros(o.shape[0], net.gru.hidden_size) if hx is None else hx
        lg, _, hx = net(o, hx); return torch.distributions.Categorical(logits=lg).sample(), hx
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--agent", default="expert"); ap.add_argument("--ckpt", default=""); ap.add_argument("--search", action="store_true")
    ap.add_argument("--n", type=int, default=256); ap.add_argument("--rules", default="v1"); a = ap.parse_args(); torch.set_num_threads(1)
    print(json.dumps(dict(agent=a.agent + ("+search" if a.search else ""), **run(agent_fn(a.agent, a.ckpt, a.search), a.n, rules=a.rules))))
