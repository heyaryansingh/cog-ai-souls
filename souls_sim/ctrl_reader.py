"""Controls reader: work out an unknown control scheme at the start of a fight by probing, then remap the policy's actions.

Probe phase (per env), like a player trying the pad:
  1. stick: tilt agent-direction 1 for one step and see which way the body moves relative to the boss (rotation);
     then direction 3, which tells mirrored from not mirrored.
  2. buttons: press agent-buttons 1, 2, 3, 5 one at a time (no stick), wait until the body is free again, and read
     which action came out from the body state (roll / light / guard / heavy). The last unidentified button is heal,
     so no flask is wasted on probing.
After that, the policy's intended action (direction d, button b) is sent as the agent action that the inferred scheme
maps onto (d, b). Uses only what the agent sees: its own state and movement.
"""
import argparse, json, math
import torch
from souls_sim.sim import SoulsSim, NB, NA, IDLE, ROLL, LIGHT, HEAVY, GUARD, HEAL, STUN

STATE2BTN = {ROLL: 1, LIGHT: 2, GUARD: 3, HEAL: 4, HEAVY: 5}


class CtrlReader:
    def __init__(s, n, safe=False):
        s.n = n; s.safe = safe; s.reset_all()

    def reset_all(s):
        s.phase = [0] * s.n                     # 0 stick-1, 1 stick-3, 2.. button probes, 99 done
        s.dir_obs = [None] * s.n; s.dir_obs3 = [None] * s.n
        s.btn_map = [dict() for _ in range(s.n)]   # agent button -> true button
        s.pending = [None] * s.n; s.wait = [0] * s.n
        s.dmap = [None] * s.n

    def _dir_index(self, v):
        """True stick direction index 1..8 from a movement vector in (fwd, right) coords; 1 = toward the boss."""
        ang = math.atan2(v[1], v[0])            # sim dirs: k*45deg from +fwd, +right... dir 1+k has (cos k45, sin k45)
        return 1 + int(round(ang / (math.pi / 4))) % 8

    def act(s, i, sim, intended):
        """Return the agent action for env i, given the policy's intended (true-scheme) action."""
        ph = s.phase[i]
        to_b = sim.b_pos[i] - sim.p_pos[i]; fwd = to_b / to_b.norm().clamp_min(1e-6); rgt = torch.stack([fwd[1], -fwd[0]])
        free = int(sim.p_state[i]) == IDLE
        if ph == 0:
            if s.pending[i] == "d1":
                dp = sim.p_pos[i] - s.pos0[i]; s.dir_obs[i] = s._dir_index(((dp * fwd).sum().item(), (dp * rgt).sum().item())); s.pending[i] = None; s.phase[i] = 1
            elif free: s.pending[i] = "d1"; s.pos0 = getattr(s, "pos0", {}); s.pos0[i] = sim.p_pos[i].clone(); return 1 * NB
            return 0
        if ph == 1:
            if s.pending[i] == "d3":
                dp = sim.p_pos[i] - s.pos0[i]; s.dir_obs3[i] = s._dir_index(((dp * fwd).sum().item(), (dp * rgt).sum().item())); s.pending[i] = None
                s._solve_dirs(i); s.phase[i] = 2
            elif free: s.pending[i] = "d3"; s.pos0[i] = sim.p_pos[i].clone(); return 3 * NB
            return 0
        if ph < 99 and s.safe and s.pending[i] is None and len(s.btn_map[i]) < 4:
            # stick is known: only test a button when the boss isn't swinging and isn't close; otherwise back off
            if int(sim.b_state[i]) == 1 and to_b.norm().item() < 5.0:
                return s.dmap[i][5] * NB
        if ph < 99:
            order = [b for b in (1, 2, 3, 5, 4) if b not in s.btn_map[i]]
            if s.pending[i] is not None:
                st = int(sim.p_state[i])
                if st in STATE2BTN: s.btn_map[i][s.pending[i]] = STATE2BTN[st]; s.pending[i] = None
                else:
                    s.wait[i] += 1
                    if s.wait[i] > 2: s.pending[i] = None     # press didn't take (stamina, hitstun): retry later
                return 0
            if len(s.btn_map[i]) >= 4:
                left = [b for b in range(1, 6) if b not in s.btn_map[i]]; used = set(s.btn_map[i].values())
                s.btn_map[i][left[0]] = [b for b in range(1, 6) if b not in used][0]; s.phase[i] = 99
            elif free and int(sim.p_state[i]) != STUN:
                b = order[0]; s.pending[i] = b; s.wait[i] = 0; return b
            elif int(sim.p_state[i]) == GUARD and s.pending[i] is None:
                b = order[0]; s.pending[i] = b; s.wait[i] = 0; return b       # pressing another button leaves guard
            return 0
        # remap: find agent (d_a, b_a) with scheme(d_a, b_a) == intended
        d, b = intended // NB, intended % NB
        inv_b = {v: k for k, v in s.btn_map[i].items()}; inv_b[0] = 0
        return s.dmap[i][d] * NB + inv_b[b]

    def _solve_dirs(s, i):
        """Find (rot, mirror) consistent with agent-dir 1 -> dir_obs, agent-dir 3 -> dir_obs3; build inverse map."""
        best = None
        for mir in (False, True):
            for rot in range(8):
                f = lambda d, mir=mir, rot=rot: 0 if d == 0 else 1 + (((d - 1) * (-1 if mir else 1)) + rot) % 8
                sc = int(f(1) == s.dir_obs[i]) + int(f(3) == s.dir_obs3[i])
                if best is None or sc > best[0]: best = (sc, f)
        f = best[1]; s.dmap[i] = {f(a): a for a in range(9)}
        for t in range(9): s.dmap[i].setdefault(t, 0)

    @property
    def done(s):
        return [p == 99 for p in s.phase]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="results/souls_sim/nowm_24M.pt"); ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--mode", default="reader"); ap.add_argument("--kind", default="all"); ap.add_argument("--safe", action="store_true"); a = ap.parse_args(); torch.set_num_threads(2)
    import souls_sim.sim as S; S.CTRL_KIND = a.kind
    from souls_sim.planner import Planner; from souls_sim.sim import nobs
    net = Planner(nobs()); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
    n = a.n; ids = torch.arange(10**6, 10**6 + n)
    sim = SoulsSim(n, seed=123, rules="v2", boss_seed=lambda m, it=iter([ids]): next(it, ids)[:m], ctrl_seed=None if a.mode == "identity" else "mix_test")
    o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); w = torch.zeros(n); dmg = torch.zeros(n); cr = CtrlReader(n, safe=a.safe); probe_t = torch.zeros(n)
    correct = None
    while not fin.all():
        l, hx = net.belief(o, hx); intended = net.heads(l)[0].argmax(1)
        if a.mode == "reader":
            act = torch.tensor([cr.act(i, sim, int(intended[i])) for i in range(n)])
            probe_t += torch.tensor([0.0 if d else 0.1 for d in cr.done]) * (~fin).float()
        else: act = intended
        o, r, d, info = sim.step(act); w += (info["win"] & ~fin).float(); dmg = torch.where(d & ~fin, info["dmg_dealt"], dmg); fin |= d
    if a.mode == "reader":   # how often the inferred scheme is exactly right
        ok = 0
        for i in range(n):
            if cr.phase[i] != 99: continue
            inv = torch.tensor([cr.dmap[i][dd] * NB + {v: k for k, v in cr.btn_map[i].items()}.get(bb, 0) for dd in range(9) for bb in range(NB)])
            ok += int((sim.cmap[i][inv] == torch.arange(NA)).all())
        correct = ok / max(1, sum(cr.done)); print("probing finished in", sum(cr.done), "of", n)
    print(json.dumps(dict(mode=a.mode, kind=a.kind, win=round(float(w.mean()), 3), dmg=round(float(dmg.mean()), 3), scheme_exact=correct,
                          probe_s=round(float(probe_t.mean()), 2))))


if __name__ == "__main__":
    main()
