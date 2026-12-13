"""SoulsSim: a batched, research-grade souls-like duel simulator (torch; runs B fights at once on CPU or GPU).

Design goals (Aryan, Dec 5: "make it actually research grade"):
  * real souls mechanics, frame-timed at 30 Hz: wind-up / held (delayed) wind-up / active / recovery for every boss move,
    combos with short gaps, a closing gap-closer, hit arcs and AoE rings, boss turning (tracking) during wind-ups;
    player rolls with i-frames, light/heavy attacks with startup and recovery, guard with chip damage and guard break,
    stamina, flasks with a long, punishable heal animation, hitstun, boss stance (poise) break and riposte, walls.
  * procedural bosses (each env samples its own moveset, combos, speeds, aggression) and procedural bodies (embodiments)
    and control maps, so generalisation can be measured on held-out draws.
  * label-light observations: the boss's moves are NOT named. The agent sees a pose vector (each move has its own
    random "animation"), so it has to learn what each pose means, as a human does from animations.
  * fast: everything is a tensor op over the batch, no Python loop over envs.

One agent step = 3 frames (0.1 s), like our Godot arena. Actions: 9 lock-on-relative directions x 6 buttons
(none, roll, light, guard, heal, heavy) = 54, the shared action layout of scripts/multigame.py.
"""
import math
import torch
import os as _os

FPS = 30
REPEAT = 3
NB = 6                                   # buttons
NA = 9 * NB
BTN = dict(none=0, roll=1, light=2, guard=3, heal=4, heavy=5)
# player states
IDLE, ROLL, LIGHT, HEAVY, GUARD, HEAL, STUN, DEAD = range(8)
NPS = 8
# boss states
B_STALK, B_ATK, B_REC, B_BROKEN, B_DEAD = range(5)
# boss move segments
SEG_WIND, SEG_HOLD, SEG_ACT, SEG_REC = range(4)
K = 6                                    # moves per boss
C = 6                                    # combos per boss
L = 4                                    # max moves per combo
POSE = 8
ARENA_R = 12.0
CTRL_KIND = "all"            # default control-remap family for new sims (set by trainers; "buttons" = buttons only)
P_RAD, B_RAD = 0.4, 0.9


def _u(g, shape, lo, hi, dev):
    return lo + (hi - lo) * torch.rand(shape, generator=g, device=dev)


class SoulsSim:
    def __init__(s, B, device="cpu", seed=0, tmax_s=120.0, boss_seed=None, body_seed=None, ctrl_seed=None,
                 difficulty=1.0, body="knight", rules="v1", prev_in=False):
        s.B, s.dev = B, torch.device(device); s.g = torch.Generator(device=s.dev); s.g.manual_seed(seed)
        s.tmax = int(tmax_s * FPS); s.diff = difficulty; s.v2 = rules in ("v2", "v3"); s.v3 = rules == "v3"; s.prev_in = prev_in
        import os; off = set(os.environ.get("V3_OFF", "counterhit,balance,longfight").split(",")) if s.v3 else set()   # counter-hits are opt-in (V3_OFF="" turns them on)   # ablations of single v3 rules
        s.F = {f: s.v3 and f not in off for f in ("lat", "stance", "arena", "face", "ai", "chase", "catch", "ph2", "anim", "clock", "stam", "press", "counter", "counterhit", "balance", "openings", "longfight", "poise")}
        s.lat = 2 if s.F["lat"] else 0          # v3: 0.2 s from deciding to the body moving (human reaction + input lag)
        s.lat_exec = int(os.environ.get("LAT_EXEC", s.lat)) if s.lat else 0   # test-time only: true press-to-body delay in steps (0..lat); obs format unchanged
        if s.v3: s.tmax = max(s.tmax, int(300 * FPS))
        s.boss_seed, s.body_seed, s.ctrl_seed, s.body_name = boss_seed, body_seed, ctrl_seed, body
        s.ar = torch.arange(B, device=s.dev)
        s.dirs = torch.tensor([[0.0, 0.0]] + [[math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)] for k in range(8)], device=s.dev)
        s.read_obs = s.v3 and os.environ.get("READ_OBS", "0") == "1"   # reader-conditioned policy: the boss reader's per-move timing estimates are part of the observation
        s.rd = None; s.keep_reader = False
        if s.read_obs:
            from souls_sim.reader import BossReader; s.rd = BossReader(B, dev=device)
        s.read_bayes = s.read_obs and os.environ.get("READ_BAYES", "0") == "1"   # + Bayesian time-to-hit (Griffiths & Tenenbaum 2006 optimal prediction)
        s.out_obs = s.read_obs and os.environ.get("OUT_OBS", "0") == "1"   # + outcome memory: what happened against this boss's moves in earlier fights (persists like the reader)
        s.repeat_fights = int(os.environ.get("REPEAT_FIGHTS", "0"))         # training: each boss is fought this many times in a row (reader + outcome memory kept)
        s.newboss = torch.ones(B, dtype=torch.bool, device=s.dev)
        s._gt = None
        s.reset_all()

    # ------------------------------------------------------------------ procedural content
    def _sample_bosses(s, idx, seeds=None):
        """Draw a boss for each env in idx. seeds: optional LongTensor of per-env boss ids (deterministic bosses)."""
        n = len(idx); dev = s.dev
        if seeds is not None:   # deterministic: one generator per distinct seed
            out = [s._boss_from_seed(int(k)) for k in seeds.tolist()]
            P = {k: torch.stack([o[k] for o in out]) for k in out[0]}
        else:
            P = s._boss_params(n, s.g)
            ff = float(_os.environ.get("FAST_FRAC", "0"))
            if ff > 0:   # training only: a fraction of random bosses gets 30% shorter wind-ups (more practice on fast bosses)
                fast = torch.rand(n, generator=s.g, device=dev) < ff
                P["wind"] = torch.where(fast[:, None], (P["wind"] * 0.7).clamp_min(8), P["wind"])
        for k, v in P.items():
            if not hasattr(s, "bp_" + k): setattr(s, "bp_" + k, torch.zeros((s.B,) + v.shape[1:], dtype=v.dtype, device=dev))
            getattr(s, "bp_" + k)[idx] = v.to(dev)

    def _boss_from_seed(s, k):
        g = torch.Generator(device=s.dev); g.manual_seed(1_000_003 * k + 17)
        return {a: b[0] for a, b in s._boss_params(1, g).items()}

    def _boss_params(s, n, g):
        dev, d = s.dev, s.diff
        P = {}
        P["wind"] = _u(g, (n, K), 10, 30, dev) / d                    # wind-up frames (telegraph)
        P["hold"] = _u(g, (n, K), 0, 24, dev) * (torch.rand((n, K), generator=g, device=dev) < 0.4)   # max extra hold (delayed swing)
        P["act"] = _u(g, (n, K), 3, 8, dev)                           # active frames
        P["rec"] = _u(g, (n, K), 18, 45, dev) / d ** 0.5              # recovery after the last move of a combo (punish window)
        P["gap"] = _u(g, (n, K), 3, 10, dev)                          # recovery when the combo continues
        P["reach"] = _u(g, (n, K), 2.2, 4.0, dev)
        P["arc"] = _u(g, (n, K), 0.5, 1.6, dev)                       # half-angle of the swing (rad)
        P["ring"] = (torch.rand((n, K), generator=g, device=dev) < 0.15).float()   # AoE slam: full circle
        P["lunge"] = _u(g, (n, K), 0.0, 2.5, dev)                     # forward travel during the swing
        P["dmg"] = _u(g, (n, K), 14, 34, dev) * d
        P["read"] = _u(g, (n,), 0.2, 0.8, dev)                        # v2: chance per decision to punish a greedy heal/attack start
        P["track"] = _u(g, (n, K), 0.05, 0.25, dev) * d                # turn rate (rad/frame) during wind-up
        # move 0 is a gap closer: long lunge, long reach, used from range
        if getattr(s, "F", {}).get("openings"): P["rec"] = P["rec"] * 1.3 + 6   # v3: end-of-combo recovery 1-2 s, as in ER, so a punish fits after a human reaction
        if getattr(s, "F", {}).get("ai"): P["lunge"] = P["lunge"] * 1.2 + 1.0   # v3: swings step in 1-4 m, so a back-step alone does not clear them
        P["lunge"][:, 0] = _u(g, (n,), 4.0, 7.0, dev); P["wind"][:, 0] = _u(g, (n,), 18, 32, dev) / d; P["reach"][:, 0] = 2.5
        P["pose"] = torch.randn((n, K, 4, POSE), generator=g, device=dev)    # per-move animation: segment basis
        P["posev"] = torch.randn((n, K, POSE), generator=g, device=dev) * 0.6  # pose drift with progress
        # combos: sequences of moves (-1 = end); combo 0 starts with the gap closer
        cm = torch.randint(1, K, (n, C, L), generator=g, device=dev)
        ln = torch.randint(1, L + 1, (n, C), generator=g, device=dev)
        cm[torch.arange(L, device=dev)[None, None] >= ln[..., None]] = -1
        cm[:, 0, 0] = 0
        P["combo"] = cm
        P["walk"] = _u(g, (n,), 1.6, 3.0, dev) * d ** 0.5
        P["think"] = _u(g, (n,), 8, 40, dev) / d                     # idle frames between combos
        P["pref"] = _u(g, (n,), 2.0, 3.5, dev)                        # preferred stalking distance
        P["hp"] = _u(g, (n,), 700, 1200, dev) * (float(__import__("os").environ.get("HP_X", "3")) if getattr(s, "F", {}).get("longfight") else 1.0)   # v3: ER-length fights (2-4 min)
        P["stance"] = _u(g, (n,), 90, 160, dev) * (2.5 if getattr(s, "F", {}).get("stance") else 1.0)
        P["arena"] = _u(g, (n,), 9.0, 15.0, dev) if getattr(s, "F", {}).get("arena") else torch.full((n,), ARENA_R, device=dev)
        return P

    def _sample_bodies(s, idx):
        n = len(idx); dev = s.dev; g = s.g
        if s.body_seed is None and s.body_name == "knight":
            P = dict(walk=torch.full((n,), 3.0), rollf=torch.full((n,), 24.0), i0=torch.full((n,), 2.0), i1=torch.full((n,), 14.0),
                     rolld=torch.full((n,), 3.4), lstart=torch.full((n,), 10.0), lact=torch.full((n,), 4.0), lrec=torch.full((n,), 14.0),
                     hstart=torch.full((n,), 22.0), hact=torch.full((n,), 5.0), hrec=torch.full((n,), 22.0), reach=torch.full((n,), 2.2),
                     ldmg=torch.full((n,), 40.0), hdmg=torch.full((n,), 70.0), cost=torch.full((n,), 1.0))
        else:   # random embodiment: fast-light vs slow-heavy trade-offs
            w = _u(g, (n,), 0.0, 1.0, dev)                            # 0 = nimble duelist, 1 = heavy greatsword
            j = lambda a, b: a + (b - a) * w + _u(g, (n,), -0.1, 0.1, dev) * (b - a)
            P = dict(walk=j(3.6, 2.5), rollf=j(20, 30), i0=j(2, 3), i1=j(16, 12), rolld=j(3.9, 2.8), lstart=j(7, 14), lact=j(3, 5),
                     lrec=j(11, 18), hstart=j(16, 30), hact=j(4, 6), hrec=j(18, 28), reach=j(1.6, 3.4), ldmg=j(25, 70), hdmg=j(45, 120),
                     cost=j(0.8, 1.4))
        for k, v in P.items():
            if not hasattr(s, "pp_" + k): setattr(s, "pp_" + k, torch.zeros(s.B, device=dev))
            getattr(s, "pp_" + k)[idx] = v.to(dev).float()

    def _sample_ctrl(s, idx):
        """Control map: action index -> (direction, button). Identity unless ctrl_seed is set (remapped controls)."""
        n = len(idx)
        if not hasattr(s, "cmap"): s.cmap = torch.arange(NA, device=s.dev).repeat(s.B, 1)
        if s.ctrl_seed is None: s.cmap[idx] = torch.arange(NA, device=s.dev); return
        if isinstance(s.ctrl_seed, str):     # "mix": a fresh random scheme per fight (ids < 10^6); "mix_test": held-out ids >= 10^6
            base = 10**6 if s.ctrl_seed == "mix_test" else 0
            for i in torch.as_tensor(idx).tolist():
                s.cmap[i] = s._ctrl_table(base + int(torch.randint(0, 10**6 if base == 0 else 1000, (1,), generator=s.g)))
            return
        s.cmap[idx] = s._ctrl_table(s.ctrl_seed)

    def _ctrl_table(s, seed):
        g = torch.Generator(device=s.dev); g.manual_seed(seed)
        rot = int(torch.randint(0, 8, (1,), generator=g)); mir = bool(torch.rand(1, generator=g) < 0.5)
        if getattr(s, "ctrl_kind", CTRL_KIND) == "buttons": rot, mir = 0, False      # curriculum: only the buttons are shuffled
        bperm = torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(NB - 1, generator=g)])
        m = torch.zeros(NA, dtype=torch.long)
        for a in range(NA):
            d, b = a // NB, a % NB
            if d: k = (d - 1) * (-1 if mir else 1); d = 1 + (k + rot) % 8
            m[a] = d * NB + int(bperm[b])
        return m.to(s.dev)

    # ------------------------------------------------------------------ reset
    def reset_all(s):
        s._alloc(); s.reset(s.ar)
        return s.obs()

    def _alloc(s):
        B, dev = s.B, s.dev; z = lambda *sh, dtype=torch.float32: torch.zeros((B,) + sh, dtype=dtype, device=dev)
        s.p_pos, s.p_yaw, s.p_hp, s.p_st, s.p_fl = z(2), z(), z(), z(), z()
        s.p_state, s.p_t, s.p_hit = z(dtype=torch.long), z(), z(dtype=torch.bool)
        s.p_rdir, s.p_stun_len, s.p_heal_done = z(2), z(), z(dtype=torch.bool)
        s.b_pos, s.b_yaw, s.b_hp, s.b_stance, s.b_vel = z(2), z(), z(), z(), z(2)
        s.b_state, s.b_t, s.b_move, s.b_seg, s.b_segt, s.b_hold = z(dtype=torch.long), z(), z(dtype=torch.long), z(dtype=torch.long), z(), z()
        s.b_combo, s.b_ci, s.b_hit, s.b_since = z(dtype=torch.long), z(dtype=torch.long), z(dtype=torch.bool), z()
        s.b_caught = z(dtype=torch.bool); s.p_spent = z() + 99; s.b_far = z(); s.b_poked = z(dtype=torch.bool)
        s.t = z(); s.done = z(dtype=torch.bool)
        s.aq = torch.zeros((B, max(1, s.lat)), dtype=torch.long, device=dev)   # actions pressed but not yet executed
        s.ev = {}

    def reset(s, idx):
        if len(idx) == 0: return
        n = len(idx); dev = s.dev
        seeds = None
        if s.boss_seed is not None:
            seeds = torch.as_tensor(s.boss_seed, device=dev).reshape(-1).repeat((n + 1))[:n] if not callable(s.boss_seed) else s.boss_seed(n)
        idx = torch.as_tensor(idx, device=dev); fresh = torch.ones(n, dtype=torch.bool, device=dev)
        if s.repeat_fights > 1 and hasattr(s, "fcount"):   # same boss again until it has been fought repeat_fights times
            s.fcount[idx] += 1; fresh = s.fcount[idx] >= s.repeat_fights; s.fcount[idx[fresh]] = 0
        elif not hasattr(s, "fcount"): s.fcount = torch.zeros(s.B, dtype=torch.long, device=dev)
        s.newboss[idx] = fresh
        if fresh.all(): s._sample_bosses(idx, seeds)
        elif fresh.any(): s._sample_bosses(idx[fresh], seeds[fresh] if seeds is not None else None)
        s._sample_bodies(idx); s._sample_ctrl(idx)
        if s.out_obs:
            if not hasattr(s, "om"): s.om = torch.zeros(s.B, K, 3, device=dev); s.fidx = torch.zeros(s.B, device=dev); s.lastres = torch.zeros(s.B, device=dev)
            if not getattr(s, "keep_reader", False):
                nb = idx[fresh]; s.om[nb] = 0; s.fidx[nb] = 0; s.lastres[nb] = 0
                s.fidx[idx[~fresh]] += 1
            else: s.fidx[idx] += (s.t[idx] > 0).float()
        ang = _u(s.g, (n,), 0, 2 * math.pi, dev)
        s.b_pos[idx] = 0.0; s.p_pos[idx] = torch.stack([torch.cos(ang), torch.sin(ang)], 1) * _u(s.g, (n,), 6, 8, dev)[:, None]
        d = s.b_pos[idx] - s.p_pos[idx]
        s.p_yaw[idx] = torch.atan2(d[:, 1], d[:, 0]); s.b_yaw[idx] = s.p_yaw[idx] + math.pi
        s.p_hp[idx] = 100.0; s.p_st[idx] = 100.0; s.p_fl[idx] = 4.0
        s.p_state[idx] = IDLE; s.p_t[idx] = 0; s.p_hit[idx] = False; s.p_heal_done[idx] = False
        s.b_hp[idx] = s.bp_hp[idx]; s.b_stance[idx] = s.bp_stance[idx]; s.b_vel[idx] = 0
        s.b_state[idx] = B_STALK; s.b_t[idx] = -30; s.b_move[idx] = 0; s.b_seg[idx] = 0; s.b_segt[idx] = 0; s.b_hit[idx] = False
        s.b_since[idx] = 0; s.t[idx] = 0; s.done[idx] = False; s.aq[idx] = 0
        if s.rd is not None and not s.keep_reader:
            if fresh.any(): s.rd.reset_rows(idx[fresh])

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _mv(s, name, m=None):
        p = getattr(s, "bp_" + name); m = s.b_move if m is None else m
        return p[s.ar, m]

    def _clamp_arena(s, pos, rad):
        r = pos.norm(dim=1, keepdim=True).clamp_min(1e-6); lim = s.bp_arena[:, None] - rad
        return torch.where(r > lim, pos / r * lim, pos)

    # ------------------------------------------------------------------ step
    def step(s, action):
        """action: LongTensor (B,) in [0, 54). Returns obs, reward, done, info (dict of tensors)."""
        s.pressed = action
        if s.lat:   # v3: the press reaches the body lat steps later
            ex = s.aq[:, 0].clone(); s.aq = torch.cat([s.aq[:, 1:], action[:, None]], 1)
            le = s.lat_exec
            if le == s.lat: action = ex
            else:   # test-time latency manipulation (0 <= le < lat): execute the press made le steps ago; the observation still shows the last lat presses
                action = s.aq[:, s.lat - 1 - le].clone()
        a = s.cmap[s.ar, action]; d_i, btn = a // NB, a % NB
        s.last_act = action; s.st0 = s.p_state.clone(); s.pos0 = s.p_pos.clone()
        hp0, bhp0 = s.p_hp.clone(), s.b_hp.clone()
        ev = {k: torch.zeros(s.B, device=s.dev) for k in ("roll_dodge", "hit_taken", "hit_dealt", "blocked", "heal", "stance_break",
                                                          "riposte", "guard_break", "wall")}
        for f in range(REPEAT):
            s._player_frame(d_i, btn if f == 0 else torch.zeros_like(btn), d_i, ev)
            s._boss_frame(ev)
            s.t += 1
            if s.rd is not None: s.rd.observe(s)
            if getattr(s, "recorder", None): s.recorder(s)
        win = s.b_hp <= 0; lose = s.p_hp <= 0; tout = s.t >= s.tmax
        newly = (win | lose | tout) & ~s.done
        r = 20.0 * (bhp0 - s.b_hp) / s.bp_hp - 0.09 * (hp0 - s.p_hp) + 5.0 * (win & newly) - 4.0 * ((lose | tout) & newly)
        if s.F["clock"]:   # v3 training reward: winning matters more than staying unhurt (taking a hit costs less, the result more)
            r = 20.0 * (bhp0 - s.b_hp) / s.bp_hp - 0.04 * (hp0 - s.p_hp) + 10.0 * (win & newly) - 6.0 * (lose & newly) - 10.0 * (tout & newly)
        if s.F["clock"]: r = r - 0.008 * (~s.done).float()      # v3 training signal: a fight has to be won, stalling costs (2.4 over 300 s)
        # (timeout costs 10, more than dying (6 + hp loss): stalling to the timer is never better than fighting)
        import os as _os
        _hx, _dr = float(_os.environ.get("HIT_W", "0")), float(_os.environ.get("DODGE_R", "0"))
        if _hx: r = r - _hx * (hp0 - s.p_hp).clamp_min(0)                              # extra price on taking a hit (training knob)
        if _dr: r = r + _dr * (ev["roll_dodge"] > 0).float() * (~s.done).float()      # shaping: a swing rolled through (training knob)
        _rc = float(_os.environ.get("ROLL_C", "0"))
        if _rc: r = r - _rc * ((s.pressed % NB) == 1).float() * (~s.done).float()   # small cost per roll press: no mashing (training knob)
        if s.out_obs and hasattr(s, "om"):   # outcome memory: per boss move, hits taken, swings rolled through, hits taken while attacking
            m = s.b_move; ht = (ev["hit_taken"] > 0) & ~s.done; atk = (s.st0 == LIGHT) | (s.st0 == HEAVY)
            s.om[s.ar, m, 0] += ht.float(); s.om[s.ar, m, 1] += ((ev["roll_dodge"] > 0) & ~s.done).float(); s.om[s.ar, m, 2] += (ht & atk).float()
            s.lastres = torch.where(newly, torch.where(win, 1.0, -1.0), s.lastres)
        s.done = s.done | newly
        info = dict(win=win & newly, lose=lose & newly, timeout=tout & newly & ~win & ~lose, dmg_dealt=1 - s.b_hp.clamp_min(0) / s.bp_hp,
                    **ev)
        return s.obs(), r, newly, info

    def _player_frame(s, d_i, btn, d_hold, ev):
        st, pt = s.p_state, s.p_t
        to_b = s.b_pos - s.p_pos; dist = to_b.norm(dim=1).clamp_min(1e-6); fwd = to_b / dist[:, None]
        lock_yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
        rgt = torch.stack([fwd[:, 1], -fwd[:, 0]], 1)
        dv = s.dirs[d_hold]; mvdir = fwd * dv[:, :1] + rgt * dv[:, 1:]     # lock-on relative: dir 1 = toward boss
        free = (st == IDLE) | (st == GUARD)
        # stamina regen
        regen = torch.where(st == IDLE, 1.6, torch.where(st == GUARD, 0.5, 0.0)) * (s.b_since * 0 + 1)
        if s.F["stam"]: regen = regen * (s.p_spent >= 15)      # v3: stamina only refills 0.5 s after the last roll/attack (as in ER)
        s.p_spent = s.p_spent + 1
        if s.F["stam"]: s.p_spent = torch.where((st == ROLL) | (st == LIGHT) | (st == HEAVY), 0.0, s.p_spent)   # the 0.5 s delay counts from the END of the roll/attack (fix: roll-spam at 0 stamina)
        s.p_st = (s.p_st + regen).clamp(max=100.0)
        # new actions (buffered only on the agent's decision frame: btn==0 on the other frames)
        can = free & (s.p_st > 0)
        want = lambda b: can & (btn == b)
        roll = want(BTN["roll"]); light = want(BTN["light"]); heavy = want(BTN["heavy"])
        heal = free & (btn == BTN["heal"]) & (s.p_fl > 0)
        guard_on = free & (btn == BTN["guard"]); guard_off = (st == GUARD) & (btn != BTN["guard"]) & (btn != 0)
        c = s.pp_cost
        rd = torch.where((d_hold == 0)[:, None], -fwd, mvdir)            # neutral roll = backstep away from the boss
        s.p_rdir = torch.where(roll[:, None], rd, s.p_rdir)
        s.p_spent = torch.where(roll | light | heavy, 0.0, s.p_spent)
        for m, newst, cost in ((roll, ROLL, 20.0), (light, LIGHT, 15.0), (heavy, HEAVY, 28.0)):
            st = torch.where(m, newst, st); pt = torch.where(m, 0.0, pt); s.p_st = s.p_st - m * cost * c
        s.p_hit = s.p_hit & ~(light | heavy)
        st = torch.where(heal, HEAL, st); pt = torch.where(heal, 0.0, pt); s.p_heal_done = s.p_heal_done & ~heal
        st = torch.where(guard_on, GUARD, st); st = torch.where(guard_off, IDLE, st)
        pt = pt + 1
        # movement
        spd = torch.where(st == IDLE, s.pp_walk, torch.where(st == GUARD, s.pp_walk * 0.5, torch.where(st == HEAL, s.pp_walk * 0.25, 0.0))) / FPS
        if s.F["chase"]:   # backpedalling while locked on is slower (~60%), as in souls games: you can't outwalk the boss
            back = (mvdir * fwd).sum(1, keepdim=True).clamp(max=0)
            mvdir = mvdir - 0.4 * back * fwd
        step = mvdir * spd[:, None]
        rollv = s.p_rdir * (s.pp_rolld / s.pp_rollf)[:, None] * (st == ROLL)[:, None]
        atkv = fwd * 0.03 * ((st == LIGHT) | (st == HEAVY))[:, None]   # small step-in on attacks
        newpos = s.p_pos + step + rollv + atkv
        clamped = s._clamp_arena(newpos, P_RAD); ev["wall"] += ((clamped - newpos).norm(dim=1) > 1e-4).float()
        s.p_pos = clamped
        if s.F["face"]:   # attacks and heals commit: the body turns at most 0.08 rad/frame (~140 deg/s) toward the lock-on
            turn = s._wrap(lock_yaw - s.p_yaw).clamp(-0.08, 0.08)
            committed = ((st == LIGHT) & (pt > 0.5 * s.pp_lstart)) | ((st == HEAVY) & (pt > 0.5 * s.pp_hstart)) | (st == STUN)   # snap to lock-on early in the startup, then commit
            s.p_yaw = torch.where(st == ROLL, torch.atan2(s.p_rdir[:, 1], s.p_rdir[:, 0]), torch.where(committed, s.p_yaw + turn, lock_yaw))
        else:
            s.p_yaw = torch.where(st == ROLL, torch.atan2(s.p_rdir[:, 1], s.p_rdir[:, 0]), lock_yaw)
        facing_ok = s._wrap(lock_yaw - s.p_yaw).abs() < 0.9 if s.F["face"] else torch.ones_like(dist, dtype=torch.bool)
        # attacks land
        for kind, start, act, rec, dmg, stn in ((LIGHT, s.pp_lstart, s.pp_lact, s.pp_lrec, s.pp_ldmg, 16.0),
                                                 (HEAVY, s.pp_hstart, s.pp_hact, s.pp_hrec, s.pp_hdmg, 18.0 if s.F["poise"] else 38.0)   # v3 poise: heavy ~2x a light's posture damage (was 4x)
                                                ):
            ins = st == kind
            active = ins & (pt >= start) & (pt < start + act) & ~s.p_hit
            inreach = dist < s.pp_reach + B_RAD
            hit = active & inreach & facing_ok & (s.b_state != B_DEAD)
            broken = s.b_state == B_BROKEN
            d_ = torch.where(broken, dmg * (2.5 if s.F["stance"] else 3.5), dmg) * torch.where((s.b_state == B_ATK) & (s.b_seg <= SEG_HOLD), 1.0 if s.v2 else 1.2, 1.0)  # counter-hit bonus (v2: boss hyper-armour, none)
            s.b_hp = s.b_hp - hit * d_
            ev["hit_dealt"] += hit.float(); ev["riposte"] += (hit & broken).float()
            s.b_stance = s.b_stance - hit * (~broken) * stn * (dmg / 40.0)
            brk = hit & ~broken & (s.b_stance <= 0)
            s.b_state = torch.where(brk, B_BROKEN, s.b_state); s.b_t = torch.where(brk, 0.0, s.b_t); ev["stance_break"] += brk.float()
            s.b_state = torch.where(hit & broken, B_REC, s.b_state); s.b_t = torch.where(hit & broken, 0.0, s.b_t)
            s.b_stance = torch.where(hit & broken, s.bp_stance, s.b_stance)
            s.p_hit = s.p_hit | hit; s.b_poked = s.b_poked | (hit & (s.b_state == B_STALK))
            end = ins & (pt >= start + act + rec)
            st = torch.where(end, IDLE, st)
        end = (st == ROLL) & (pt >= s.pp_rollf); st = torch.where(end, IDLE, st)
        # heal: drink at frame 28, animation 48 frames
        drink = (st == HEAL) & (pt >= 28) & ~s.p_heal_done
        s.p_hp = torch.where(drink, (s.p_hp + 45.0).clamp(max=100.0), s.p_hp); s.p_fl = s.p_fl - drink.float(); s.p_heal_done |= drink
        ev["heal"] += drink.float()
        st = torch.where((st == HEAL) & (pt >= 48), IDLE, st)
        st = torch.where((st == STUN) & (pt >= s.p_stun_len), IDLE, st)
        st = torch.where(s.p_hp <= 0, DEAD, st)
        s.b_stance = torch.where(s.b_state == B_STALK, (s.b_stance + 0.15).clamp(max=s.bp_stance), s.b_stance)
        s.p_state, s.p_t = st, pt

    def _boss_frame(s, ev):
        bs = s.b_state; s.b_t = s.b_t + 1; s.b_since = s.b_since + 1
        to_p = s.p_pos - s.b_pos; dist = to_p.norm(dim=1).clamp_min(1e-6); dirp = to_p / dist[:, None]
        yaw_to = torch.atan2(dirp[:, 1], dirp[:, 0]); dyaw = s._wrap(yaw_to - s.b_yaw)
        alive = s.b_hp > 0
        bs = torch.where(~alive, B_DEAD, bs)
        ph2 = (s.b_hp < 0.5 * s.bp_hp).float()                 # phase 2: faster
        spd = 1.0 + (0.2 if s.F["ph2"] else 0.15) * ph2
        # stalking: turn fully, walk to preferred distance with a little strafing
        stalk = bs == B_STALK
        s.b_yaw = torch.where(stalk, s.b_yaw + dyaw.clamp(-0.15, 0.15), s.b_yaw)
        behind = dyaw.abs() > 1.6
        side = torch.stack([-dirp[:, 1], dirp[:, 0]], 1) * torch.sin(s.t / 40.0 + s.ar)[:, None] * 0.4
        want = (dist - s.bp_pref).clamp(-1, 1)[:, None] * dirp + side
        run = 1.0 + 0.9 * float(s.F["chase"]) * (dist > s.bp_pref + 2.0).float()      # v3: the boss runs after a player who backs off
        v = want * (s.bp_walk * spd * run / FPS)[:, None] * stalk[:, None]
        # choose and start a combo
        ready = stalk & (s.b_t >= s.bp_think * ((1 - 0.25 * ph2) if s.F["ph2"] else 1.0))
        if s.F["press"]:   # a player who stays away gets a gap closer as soon as one can reach (no idle time)
            s.b_far = torch.where(stalk & (dist > s.bp_pref + 2.5), s.b_far + 1, torch.zeros_like(s.b_far))
            ready = ready | (stalk & (s.b_far > 30) & (s.b_t > 6))
        if s.v2:   # input reading: a heal or an attack started in front of the boss gets punished (souls bosses do this)
            greedy = ((s.p_state == HEAL) | (s.p_state == LIGHT) | (s.p_state == HEAVY)) & (s.p_t <= (1 if s.v3 else 2)) & (dist < 4.5)   # v3: one read draw per press (was ~3)
            ready = ready | (stalk & greedy & (s.b_t > 6) & (torch.rand(s.B, generator=s.g, device=s.dev) < s.bp_read))
        if s.F["counter"]:   # v3: poking a boss that is walking in makes it answer straight away (most of the time)
            ready = ready | (stalk & s.b_poked & (torch.rand(s.B, generator=s.g, device=s.dev) < 0.5 + 0.5 * s.bp_read))
            s.b_poked = torch.zeros_like(s.b_poked)
        if s.F["ai"]:   # context-aware choice: a combo whose opener can reach the player; turn-around moves when the player is behind
            first = s.bp_combo[:, :, 0].clamp_min(0)                                   # (B, C)
            eff = s.bp_reach.gather(1, first) + 0.8 * s.bp_lunge.gather(1, first) + P_RAD
            ringf = s.bp_ring.gather(1, first) > 0; quick = s.bp_wind.gather(1, first) < 18
            score = (eff >= dist[:, None]).float() * 2 + torch.rand((s.B, C), generator=s.g, device=s.dev)
            score = score + (behind & (dist < 4.0))[:, None].float() * (ringf.float() * 3 + quick.float())
            score[:, 0] = score[:, 0] - 1.0 + (dist > 5.5).float() * 2.5                 # the gap closer is for range
            ci = score.argmax(1)
            ready = ready & (eff.gather(1, ci[:, None]).squeeze(1) >= dist)
        else:
            far = dist > 5.5
            ci = torch.where(far, 0, torch.randint(1, C, (s.B,), generator=s.g, device=s.dev))
            ready = ready & (far | (dist < 4.2))
        s.b_combo = torch.where(ready, ci, s.b_combo); s.b_ci = torch.where(ready, 0, s.b_ci)
        start = ready
        bs = torch.where(start, B_ATK, bs)
        # attack progression
        atk = bs == B_ATK
        mv = s.bp_combo[s.ar, s.b_combo, s.b_ci.clamp(max=L - 1)].clamp_min(0)
        s.b_move = torch.where(atk, mv, s.b_move)
        hdraw = lambda: (0.9 + 0.2 * torch.rand(s.B, generator=s.g, device=s.dev)) if s.F["anim"] else torch.rand(s.B, generator=s.g, device=s.dev)
        hold_draw = hdraw() * s._mv("hold")     # v3 (anim): each move's delay is part of its animation (fixed +-10%), as in souls games
        s.b_seg = torch.where(start, SEG_WIND, s.b_seg); s.b_segt = torch.where(start, 0.0, s.b_segt)
        s.b_hold = torch.where(start, hold_draw, s.b_hold); s.b_hit = s.b_hit & ~start
        s.b_segt = s.b_segt + atk.float() * spd
        wind, act, gap, rec = s._mv("wind"), s._mv("act"), s._mv("gap"), s._mv("rec")
        seg = s.b_seg
        # tracking during wind-up and hold
        trk = atk & (seg <= SEG_HOLD)
        s.b_yaw = torch.where(trk, s.b_yaw + dyaw.clamp(-1, 1) * s._mv("track"), s.b_yaw)
        if s.F["catch"]:   # roll catch: a roll started early in the wind-up gets the swing delayed onto its exit (once per swing)
            s.b_caught = s.b_caught & ~start
            tta = torch.where(s.b_seg == SEG_WIND, s._mv("wind") - s.b_segt + s.b_hold, s.b_hold - s.b_segt)
            early = trk & (tta > 11) & (s.p_state == ROLL) & (s.p_t <= 1) & ~s.b_caught & (dist < s._mv("reach") + s._mv("lunge") + 1.5)
            catch = early & (torch.rand(s.B, generator=s.g, device=s.dev) < 0.5 * s.bp_read)     # a roll > 0.37 s before the hit (panic roll on the wind-up)
            s.b_hold = s.b_hold + catch * _u(s.g, (s.B,), 5, 12, s.dev); s.b_caught = s.b_caught | early
        # transitions
        n1 = atk & (seg == SEG_WIND) & (s.b_segt >= wind); seg = torch.where(n1, SEG_HOLD, seg); s.b_segt = torch.where(n1, 0.0, s.b_segt)
        n2 = atk & (seg == SEG_HOLD) & (s.b_segt >= s.b_hold); seg = torch.where(n2, SEG_ACT, seg); s.b_segt = torch.where(n2, 0.0, s.b_segt)
        # lunge during the last part of wind-up and the active frames
        lunging = atk & (seg == SEG_ACT)
        bfwd = torch.stack([torch.cos(s.b_yaw), torch.sin(s.b_yaw)], 1)
        lun = s._mv("lunge")
        if s.F["chase"]:   # lunges home in: travel adapts to the player's distance (up to 1.3x the move's lunge), with some tracking
            lun = torch.minimum((dist - 1.2).clamp_min(0), lun * 1.3)
            s.b_yaw = torch.where(lunging, s.b_yaw + dyaw.clamp(-1, 1) * s._mv("track") * 0.3, s.b_yaw)
        lv = bfwd * (lun / act.clamp_min(1))[:, None] * lunging[:, None]
        lv = torch.where((dist < 1.4)[:, None] & lunging[:, None], lv * 0.2, lv)     # don't walk through the player
        # hit test on active frames
        act_now = lunging & ~s.b_hit
        ang = s._wrap(yaw_to - s.b_yaw).abs()
        in_arc = (s._mv("ring") > 0) | (ang < s._mv("arc"))
        inreach = dist < s._mv("reach") + P_RAD
        connect = act_now & in_arc & inreach & (s.p_state != DEAD)
        iframe = (s.p_state == ROLL) & (s.p_t >= s.pp_i0) & (s.p_t <= s.pp_i1)
        dodge = connect & iframe
        guarding = (s.p_state == GUARD) & (s._wrap(s.p_yaw - (yaw_to + math.pi)).abs() < 1.0)
        blk = connect & ~iframe & guarding
        hit = connect & ~iframe & ~guarding
        dmg = s._mv("dmg") * (1 + 0.1 * ph2) * (1.35 if s.v2 else 1.0)
        if s.F["balance"]: dmg = dmg * float(__import__("os").environ.get("BAL_X", "1.5"))     # v3: ER-like stakes, a boss kills in 2-4 clean hits
        if s.F["counterhit"]:   # v3: getting hit mid-attack is a counter-hit (x1.5), as in souls games, so trading into wind-ups costs
            dmg = dmg * torch.where((s.p_state == LIGHT) | (s.p_state == HEAVY), float(__import__("os").environ.get("COUNTER_X", "1.5")), 1.0)
        s.p_st = torch.where(blk, s.p_st - dmg * 1.6, s.p_st)
        gbreak = blk & (s.p_st <= 0)
        s.p_hp = s.p_hp - torch.where(blk, dmg * 0.15, 0.0) - torch.where(hit, dmg, 0.0)
        stun = hit | gbreak
        s.p_state = torch.where(stun, STUN, s.p_state); s.p_t = torch.where(stun, 0.0, s.p_t)
        s.p_stun_len = torch.where(gbreak, 40.0, torch.where(hit, 18.0, s.p_stun_len))
        s.p_st = s.p_st.clamp_min(0)
        kb = dirp * 0.6 * hit[:, None]
        s.p_pos = s._clamp_arena(s.p_pos + kb, P_RAD)
        s.b_hit = s.b_hit | connect     # one hit per swing
        for k_, m_ in (("roll_dodge", dodge), ("hit_taken", hit), ("blocked", blk), ("guard_break", gbreak)): ev[k_] += m_.float()
        n3 = atk & (seg == SEG_ACT) & (s.b_segt >= act); seg = torch.where(n3, SEG_REC, seg); s.b_segt = torch.where(n3, 0.0, s.b_segt)
        nxt = s.bp_combo[s.ar, s.b_combo, (s.b_ci + 1).clamp(max=L - 1)]
        more = (s.b_ci + 1 < L) & (nxt >= 0)
        rec_len = torch.where(more, gap, rec)
        n4 = atk & (seg == SEG_REC) & (s.b_segt >= rec_len)
        cont = n4 & more
        s.b_ci = torch.where(cont, s.b_ci + 1, s.b_ci); seg = torch.where(cont, SEG_WIND, seg); s.b_segt = torch.where(cont, 0.0, s.b_segt)
        s.b_hit = s.b_hit & ~cont; s.b_caught = s.b_caught & ~cont
        s.b_hold = torch.where(cont, hdraw() * s.bp_hold[s.ar, nxt.clamp_min(0)], s.b_hold)
        s.b_move = torch.where(cont, nxt.clamp_min(0), s.b_move)
        fin = n4 & ~more
        bs = torch.where(fin, B_STALK, bs); s.b_t = torch.where(fin, 0.0, s.b_t)
        s.b_seg = seg
        # stance broken: stagger for 75 frames, then recover
        brk = bs == B_BROKEN
        bs = torch.where(brk & (s.b_t >= 75), B_STALK, bs); s.b_stance = torch.where(brk & (s.b_t >= 75), s.bp_stance, s.b_stance)
        recb = bs == B_REC
        bs = torch.where(recb & (s.b_t >= 30), B_STALK, bs)
        v = v + lv
        newpos = s._clamp_arena(s.b_pos + v, B_RAD)
        # bodies don't overlap
        dd = newpos - s.p_pos; dn = dd.norm(dim=1, keepdim=True).clamp_min(1e-6)
        newpos = torch.where(dn < P_RAD + B_RAD, s.p_pos + dd / dn * (P_RAD + B_RAD), newpos)
        s.b_vel = (newpos - s.b_pos) * FPS; s.b_pos = s._clamp_arena(newpos, B_RAD)
        s.b_state = bs

    # ------------------------------------------------------------------ observation
    def pose(s):
        """The boss's visible 'animation': a per-move random pose vector that depends on segment and progress.
        Delayed swings hold the end-of-wind-up pose, as in souls games."""
        atk = (s.b_state == B_ATK)
        P = s.bp_pose[s.ar, s.b_move, s.b_seg]                       # (B, POSE)
        wind = s._mv("wind")
        prog = torch.where(s.b_seg == SEG_WIND, s.b_segt / wind.clamp_min(1),
                           torch.where(s.b_seg == SEG_HOLD, torch.ones_like(wind), torch.where(s.b_seg == SEG_ACT, s.b_segt / s._mv("act"), s.b_segt / 30)))
        p = torch.tanh(P + s.bp_posev[s.ar, s.b_move] * prog.clamp(max=1.5)[:, None]) * atk[:, None]
        return p

    def obs(s):
        to_b = s.b_pos - s.p_pos; dist = to_b.norm(dim=1).clamp_min(1e-6); fwd = to_b / dist[:, None]; rgt = torch.stack([fwd[:, 1], -fwd[:, 0]], 1)
        bf = torch.stack([torch.cos(s.b_yaw), torch.sin(s.b_yaw)], 1)
        face = torch.stack([-(bf * fwd).sum(1), (bf * rgt).sum(1)], 1)       # boss facing me: (1, 0)
        bv = torch.stack([(s.b_vel * fwd).sum(1), (s.b_vel * rgt).sum(1)], 1) / 6
        r = s.p_pos.norm(dim=1).clamp_min(1e-6); out = s.p_pos / r[:, None]
        wall = torch.stack([(s.bp_arena - r) / ARENA_R, (out * fwd).sum(1), (out * rgt).sum(1)], 1)
        pst = torch.nn.functional.one_hot(s.p_state, NPS).float()
        o = torch.cat([dist[:, None] / 10, face, bv, s.pose(), (s.b_state == B_ATK).float()[:, None], (s.b_state == B_BROKEN).float()[:, None],
                       (s.b_hp / s.bp_hp)[:, None], (s.b_stance / s.bp_stance)[:, None] * (0.0 if s.F["stance"] else 1.0),   # v3: posture is hidden, as in ER
                      
                       (s.p_hp / 100)[:, None], (s.p_st / 100)[:, None], (s.p_fl / 4)[:, None], pst, (s.p_t / 30).clamp(max=2)[:, None], wall,
                       (s.t / s.tmax)[:, None]], 1)
        if s.lat:   # v3: presses still in flight (what my body is about to do): direction vector + button, per queued step
            qa = s.cmap.gather(1, s.aq); qd, qb = qa // NB, qa % NB
            o = torch.cat([o, s.dirs[qd].reshape(s.B, -1), torch.nn.functional.one_hot(qb, NB).float().reshape(s.B, -1)], 1)
        if s.read_obs: o = torch.cat([o, s.read_feats()], 1)
        if s.out_obs:
            if not hasattr(s, "om"): s.om = torch.zeros(s.B, K, 3, device=s.dev); s.fidx = torch.zeros(s.B, device=s.dev); s.lastres = torch.zeros(s.B, device=s.dev)
            m = s.b_move; seen = s.rd.seen[s.ar, m].clamp_min(1); atk = (s.b_state == B_ATK).float()
            om = s.om[s.ar, m] / seen[:, None] * atk[:, None]
            if _os.environ.get("OUT_ABL", "") == "zero": om = om * 0
            o = torch.cat([o, om, (s.fidx / 8).clamp(max=1)[:, None], s.lastres[:, None]], 1)
        if s.prev_in:   # what I pressed last step and what my body did: lets the agent infer remapped controls in context
            la = getattr(s, "last_act", None)
            oh = torch.nn.functional.one_hot(la, NA).float() if la is not None else torch.zeros(s.B, NA, device=s.dev)
            dp = (s.p_pos - getattr(s, "pos0", s.p_pos)); eff = torch.stack([(dp * fwd).sum(1), (dp * rgt).sum(1)], 1) * 3
            o = torch.cat([o, oh, eff], 1)
        return o

    def read_feats(s):
        """What the boss reader has learned about the move now coming (all from earlier observation of this boss):
        seen?, how often, wind-up length, earliest / latest delayed release, frames into this segment, and the implied
        time to the hit. Zeros when the boss is not attacking or the move is new. Clones (search) keep a frozen copy."""
        if s.rd is not None:
            s.r_seen, s.r_wind, s.r_hmin, s.r_hmax = s.rd.seen.clone(), s.rd.wind.clone(), s.rd.holdmin.clone(), s.rd.holdmax.clone()
        m = s.b_move; atk = (s.b_state == B_ATK); seen = s.r_seen[s.ar, m]
        w = s.r_wind[s.ar, m]; known = atk & (w > 0)   # a completed wind-up of this move has been seen (the reader counts a move as seen when it starts)
        hmin = s.r_hmin[s.ar, m]; hmin = torch.where(hmin < 1e8, hmin, torch.zeros_like(hmin)); hmax = s.r_hmax[s.ar, m]
        el = s.b_segt
        tta = torch.where(s.b_seg == SEG_WIND, w - el + hmin, torch.where(s.b_seg == SEG_HOLD, hmin - el, torch.zeros_like(el)))
        f = torch.stack([known.float(), (seen.clamp(max=5) / 5), w / 30, hmin / 30, hmax / 30, el / 30, tta.clamp(-30, 60) / 30], 1)
        f = f * known.float()[:, None]
        abl = _os.environ.get("BAYES_ABL", "")   # test-time ablations for the paper (default: none)
        if s.read_bayes:
            bt = s.bayes_tta(known & (abl not in ("prior", "prior_only")), w, hmin)
            if abl == "zero": bt = bt * 0
            elif abl == "readonly": bt = bt * known.float()[:, None]
            elif abl.startswith("noise"):
                on = (bt[:, 0] > 0).float(); bt = bt.clone(); bt[:, 0] = (bt[:, 0] + torch.randn_like(bt[:, 0]) * float(abl[5:]) / 30 * on).clamp_min(0) * on
            f = torch.cat([f, bt], 1)
        if abl in ("reader_zero", "all_zero", "prior_only"): f[:, :7] = 0
        if abl == "all_zero" and s.read_bayes: f[:, 7:] = 0
        if abl == "reader_tta_zero": f[:, 6] = 0
        if abl == "tta_all_zero":
            f[:, 6] = 0
            if s.read_bayes: f[:, 7:] = 0
        return f

    def _gt_tables(s):
        """Population prior over wind-up and delayed-release lengths (from many bosses drawn at this difficulty: what a
        player knows about bosses in general), tabulated as conditional predictions given the time already elapsed:
        E[T - t | T > t] and its spread (Griffiths & Tenenbaum 2006, 'optimal predictions in everyday cognition')."""
        g = torch.Generator(device=s.dev); g.manual_seed(1234)
        P = s._boss_params(4096, g); W = P["wind"].flatten(); H = P["hold"].flatten()
        def cond(X, tmax=90):
            m, sd = [], []
            for t in range(tmax):
                r = X[X > t] - t
                if len(r) < 20: r = torch.zeros(1, device=s.dev)
                m.append(float(r.mean())); sd.append(float(r.std()) if len(r) > 1 else 0.0)
            return torch.tensor(m, device=s.dev), torch.tensor(sd, device=s.dev)
        Wm, Ws = cond(W); Hm, Hs = cond(H)
        s._gt = dict(Wm=Wm, Ws=Ws, Hm=Hm, Hs=Hs, H0=float(H.mean()), H0s=float(H.std()))

    def bayes_tta(s, known, w, hmin):
        """Posterior-predictive time until the swing lands, for every attack (also a move never seen before):
        prior from the boss population, conditioned on the time elapsed, sharpened by this boss's read timings."""
        if s._gt is None: s._gt_tables()
        G = s._gt; el = s.b_segt; ei = el.long().clamp(0, 89); atk = s.b_state == B_ATK
        hk = hmin * 1.0                                      # read hold of this move (fixed +-10%)
        # wind-up segment: remaining wind + hold
        wr_m = torch.where(known, (w - el).clamp_min(0), G["Wm"][ei]); wr_s = torch.where(known, torch.full_like(el, 1.0), G["Ws"][ei])
        h_m = torch.where(known, hk, torch.full_like(el, G["H0"])); h_s = torch.where(known, 0.06 * hk + 0.5, torch.full_like(el, G["H0s"]))
        # held segment: remaining hold given it has lasted el already
        hr_m = torch.where(known, (hk - el).clamp_min(0), G["Hm"][ei]); hr_s = torch.where(known, 0.06 * hk + 0.5, G["Hs"][ei])
        m = torch.where(s.b_seg == SEG_WIND, wr_m + h_m, torch.where(s.b_seg == SEG_HOLD, hr_m, torch.zeros_like(el)))
        sd = torch.where(s.b_seg == SEG_WIND, (wr_s ** 2 + h_s ** 2).sqrt(), torch.where(s.b_seg == SEG_HOLD, hr_s, torch.zeros_like(el)))
        on = (atk & (s.b_seg <= SEG_HOLD)).float()
        return torch.stack([m.clamp(0, 60) / 30 * on, sd.clamp(0, 30) / 30 * on], 1)

    def oracle(s):
        """Privileged boss state for analysis and auxiliary targets only (never the agent's input)."""
        return dict(move=s.b_move, seg=s.b_seg, segt=s.b_segt, hold=s.b_hold, state=s.b_state,
                    t_to_active=torch.where(s.b_seg == SEG_WIND, s._mv("wind") - s.b_segt + s.b_hold, torch.where(s.b_seg == SEG_HOLD, s.b_hold - s.b_segt, 0.0)))


NOBS = None


def nobs(rules="v1"):
    global NOBS
    if rules == "v3": return SoulsSim(2, rules="v3").obs().shape[1]
    if NOBS is None: NOBS = SoulsSim(2).obs().shape[1]
    return NOBS


def clone_rep(sim, idx, k):
    """A new SoulsSim holding k copies of each env in idx (for search by simulation). Copies are independent."""
    import copy
    c = copy.copy(sim); B = sim.B; n = len(idx)
    for name, v in sim.__dict__.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B and name != "ar":
            setattr(c, name, v[idx].repeat_interleave(k, 0).clone())
    c.B = n * k; c.ar = torch.arange(c.B, device=sim.dev); c.g = torch.Generator(device=sim.dev); c.g.manual_seed(int(torch.randint(0, 2**31, (1,))))
    c.recorder = None; c.rd = None
    return c


def perturb_boss(c, sigma=0.3, resample=False, keep=None):
    """Replace the clones' boss parameters by a belief: multiplicative noise on timings and geometry (sigma), or a fresh
    prior draw (resample=True, i.e. 'plan as if it were a typical boss'). Poses are kept so the move in progress stays the same."""
    keys = ["wind", "hold", "act", "rec", "gap", "reach", "arc", "lunge", "dmg", "track"]
    if resample:
        P = c._boss_params(c.B, c.g)
        for k in keys + ["combo", "ring", "walk", "think", "pref", "read"]:
            if keep and k in keep: continue      # knowledge the agent is assumed to have for this test
            getattr(c, "bp_" + k).copy_(P[k])
        return c
    for k in keys:
        v = getattr(c, "bp_" + k); v.mul_(torch.exp(sigma * torch.randn(v.shape, generator=c.g, device=c.dev)))
    return c
