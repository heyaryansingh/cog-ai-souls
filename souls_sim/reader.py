"""Online boss reader: learns a boss's moveset from what it sees, so the planner can simulate *its estimate* of the boss.

What is read, and how (per env, per move; a move is recognised by its animation, i.e. its pose):
  timing    wind-up, active and recovery frames are measured the first time a move is seen (animation phases are visible
            as pose changes). Holds (delayed swings) are random each time: the reader keeps the longest hold seen and
            inflates it by (n+1)/n (unbiased max estimate of a uniform range).
  combos    the sequences of moves the boss has chained so far. While a combo is in progress, the planner's copies of the
            boss continue it as one of the observed sequences that match the prefix (or a prior guess if none matches).
  geometry  reach, arc, AoE and lunge of a move are taken as visible from its swing on first sight (a human sees the
            weapon and the sweep). Tracking is estimated from the boss's turn rate during wind-ups.
Unseen moves and unseen combos are drawn from the prior (a typical boss), so early on the planner is planning against a
vague boss, and it sharpens with every encounter.
"""
import torch
from souls_sim.sim import K, C, L, B_ATK, SEG_WIND, SEG_HOLD, SEG_ACT, SEG_REC


class BossReader:
    def __init__(s, B, dev="cpu"):
        s.B = B; z = lambda: torch.zeros(B, K, device=dev)
        s.seen, s.wind, s.act, s.holdmax, s.nhold = z(), z(), z(), z(), z(); s.holdmin = z() + 1e9
        s.rec, s.gap, s.rec_n, s.gap_n = z(), z(), z(), z()
        s.track = z(); s.geo = torch.zeros(B, K, dtype=torch.bool, device=dev)
        s.combos = [set() for _ in range(B)]; s.cur = [[] for _ in range(B)]
        s.pseg = torch.full((B,), -1, dtype=torch.long); s.pmove = torch.full((B,), -1, dtype=torch.long); s.pstate = torch.zeros(B, dtype=torch.long)
        s.segf = torch.zeros(B); s.pyaw = None; s.maxturn = torch.zeros(B)

    def reset_rows(s, idx):
        """Forget the boss for these envs (a new boss was drawn)."""
        for t in (s.seen, s.wind, s.act, s.holdmax, s.nhold, s.rec, s.gap, s.rec_n, s.gap_n, s.track): t[idx] = 0
        s.holdmin[idx] = 1e9
        s.geo[idx] = False
        for i in torch.as_tensor(idx).tolist(): s.combos[i] = set(); s.cur[i] = []
        s.pseg[idx] = -1; s.pmove[idx] = -1; s.pstate[idx] = 0; s.segf[idx] = 0

    def observe(s, sim):
        """Call once per frame (as sim.recorder)."""
        st, seg, mv = sim.b_state, sim.b_seg, sim.b_move
        atk = st == B_ATK; spd = 1.0 + (0.2 if getattr(sim, 'F', {}).get('ph2') else 0.15) * (sim.b_hp < 0.5 * sim.bp_hp).float()      # phase 2 is visible (boss below half)
        ar = torch.arange(s.B)
        if s.pyaw is None: s.pyaw = sim.b_yaw.clone()
        turn = ((sim.b_yaw - s.pyaw + 3.14159) % 6.28318 - 3.14159).abs()
        changed = atk & ((seg != s.pseg) | (mv != s.pmove))
        ended = (s.pstate == B_ATK) & ((~atk) | changed)
        pm = s.pmove.clamp_min(0); dur = s.segf * 1.0
        # close the previous segment
        cl = ended | (atk & (seg != s.pseg) & (s.pstate == B_ATK))
        for i in torch.nonzero(cl).flatten().tolist():
            m, sg, d = int(pm[i]), int(s.pseg[i]), float(dur[i])
            if sg == SEG_WIND:
                s.wind[i, m] = d; s.track[i, m] = max(float(s.track[i, m]), float(s.maxturn[i]))
            elif sg == SEG_HOLD:
                s.holdmax[i, m] = max(float(s.holdmax[i, m]), d); s.holdmin[i, m] = min(float(s.holdmin[i, m]), d); s.nhold[i, m] += 1
            elif sg == SEG_ACT:
                s.act[i, m] = d
            elif sg == SEG_REC:
                if atk[i] and int(seg[i]) == SEG_WIND: s.gap[i, m] = d; s.gap_n[i, m] += 1
                else: s.rec[i, m] = d; s.rec_n[i, m] += 1
        # hold segment that lasted 0 frames: still counts as a hold observation
        skip = atk & (s.pseg == SEG_WIND) & (seg == SEG_ACT)
        for i in torch.nonzero(skip).flatten().tolist(): s.nhold[i, int(pm[i])] += 1; s.holdmin[i, int(pm[i])] = 0.0
        # new move starts
        new = atk & (seg == SEG_WIND) & ((s.pseg != SEG_WIND) | (mv != s.pmove))
        for i in torch.nonzero(new).flatten().tolist():
            m = int(mv[i]); s.seen[i, m] += 1; s.geo[i, m] = True; s.cur[i].append(m)
        fin = (s.pstate == B_ATK) & ~atk
        for i in torch.nonzero(fin).flatten().tolist():
            if s.cur[i]: s.combos[i].add(tuple(s.cur[i]))
            s.cur[i] = []
        s.segf = torch.where(changed | ~atk, 0.0, s.segf) + atk.float() * spd
        s.maxturn = torch.where(new, 0.0, torch.maximum(s.maxturn, turn * atk.float() * (seg == SEG_WIND).float()))
        s.pseg = torch.where(atk, seg, torch.full_like(seg, -1)); s.pmove = torch.where(atk, mv, torch.full_like(mv, -1)); s.pstate = st.clone()
        s.pyaw = sim.b_yaw.clone()

    def apply(s, c, idx, k, truth):
        if getattr(s, "perfect", False): return s.apply_perfect(c, idx, k, truth)
        """Overwrite the boss parameters in clone sim c (k copies of each env in idx) with this reader's belief.
        truth: the original sim, used only for the geometry of moves already seen (visible on first sight)."""
        P = c._boss_params(c.B, c.g)                              # prior draws for everything unknown
        rows = torch.as_tensor(idx).repeat_interleave(k)
        seen = s.wind[rows] > 0     # timing known only after a completed wind-up (seen counts the move from its first frame)
        def put(name, est):
            getattr(c, "bp_" + name).copy_(torch.where(seen, est, P[name]))
        put("wind", s.wind[rows].clamp_min(1)); put("act", s.act[rows].clamp_min(1))
        nh = s.nhold[rows].clamp_min(1)
        if getattr(c, "F", {}).get("anim"):   # fixed per-move delay (+-10%); roll catches only lengthen it, so the shortest one seen is the best guess
            hmin = s.holdmin[rows]; put("hold", torch.where(hmin > 1e8, P["hold"], hmin / (0.9 + 0.2 / (nh + 1))))
        else: put("hold", s.holdmax[rows] * (nh + 1) / nh)
        if getattr(c, "F", {}).get("stance"):   # posture is hidden in v3: plan with a prior guess, not the true bar
            c.bp_stance.copy_(P["stance"]); c.b_stance.copy_(P["stance"] * (0.4 + 0.6 * torch.rand(c.B, generator=c.g)))
        has_rec = s.rec_n[rows] > 0; has_gap = s.gap_n[rows] > 0
        c.bp_rec.copy_(torch.where(seen & has_rec, s.rec[rows], P["rec"])); c.bp_gap.copy_(torch.where(seen & has_gap, s.gap[rows], P["gap"]))
        for g in ("reach", "arc", "ring", "lunge"):
            getattr(c, "bp_" + g).copy_(torch.where(s.geo[rows], getattr(truth, "bp_" + g)[rows], P[g]))
        c.bp_track.copy_(torch.where(seen, torch.maximum(s.track[rows], P["track"] * 0.5), P["track"]))
        for g in ("walk", "think", "pref", "read", "dmg"):
            getattr(c, "bp_" + g).copy_(P[g])
        # combos: observed sequences fill the table; the in-progress combo continues as a matching observed one
        cm = P["combo"].clone()
        for j, r in enumerate(rows.tolist()):
            obs = sorted(s.combos[r]); cur = s.cur[r]
            for q, seq in enumerate(obs[:C]):
                cm[j, q] = -1; cm[j, q, :len(seq[:L])] = torch.tensor(seq[:L])
            if cur and int(c.b_state[j]) == B_ATK:
                match = [seq for seq in obs if tuple(seq[:len(cur)]) == tuple(cur)]
                q = C - 1
                if match:
                    seq = match[int(torch.randint(len(match), (1,), generator=c.g))]
                    cm[j, q] = -1; cm[j, q, :len(seq[:L])] = torch.tensor(seq[:L])
                else:   # unknown continuation: keep what's been seen, then prior guesses
                    cm[j, q, :len(cur[:L])] = torch.tensor(cur[:L])
                c.b_combo[j] = q; c.b_ci[j] = min(len(cur), L) - 1
        c.bp_combo.copy_(cm)
        # the hold of the swing in progress is unknown to the reader: redraw it from its estimate
        hm = c.bp_hold[c.ar, c.b_move]
        inwind = (c.b_state == B_ATK) & (c.b_seg <= SEG_HOLD)
        draw = (0.9 + 0.2 * torch.rand(c.B, generator=c.g)) * hm if getattr(c, "F", {}).get("anim") else torch.rand(c.B, generator=c.g) * hm
        c.b_hold = torch.where(inwind, torch.maximum(c.b_segt * (c.b_seg == SEG_HOLD).float(), draw), c.b_hold)
        return c

    def apply_perfect(s, c, idx, k, truth):
        """Fair upper bound: every boss parameter known exactly, but not the random draws still to come
        (the hold of the swing in progress, and which combo the boss is in when several share the prefix)."""
        rows = torch.as_tensor(idx).repeat_interleave(k)
        for j, r in enumerate(rows.tolist()):
            if int(c.b_state[j]) != B_ATK: continue
            cur = s.cur[r]; tab = truth.bp_combo[r]
            match = [q for q in range(C) if all(int(tab[q, t]) == cur[t] for t in range(min(len(cur), L)))]
            if match: c.b_combo[j] = match[int(torch.randint(len(match), (1,), generator=c.g))]
        hm = c.bp_hold[c.ar, c.b_move]
        inwind = (c.b_state == B_ATK) & (c.b_seg <= SEG_HOLD)
        draw = (0.9 + 0.2 * torch.rand(c.B, generator=c.g)) * hm if getattr(c, "F", {}).get("anim") else torch.rand(c.B, generator=c.g) * hm
        c.b_hold = torch.where(inwind, torch.maximum(c.b_segt * (c.b_seg == SEG_HOLD).float(), draw), c.b_hold)
        return c
