"""B90: a planner that imagines with models learned from logged fights, never by cloning the simulator.

Why: in a real souls game (SoulsGym on Dark Souls III / Elden Ring) there is no env.clone. What a memory
interface gives per 0.1 s step is: player and boss pose (x, y, yaw), HP/SP, the boss's animation id and the
time since it started, the player's animation. This module uses only that (`obs_of(env)` builds exactly that
view from our arena, so the same code can drive SoulsGym through an adapter).

Learned from logs (all online, no reset between fights):
  * animation library: for each boss animation id, recorded instances (root path and facing relative to the
    instance's start pose, frame by frame, and the duration, which includes any delayed/held wind-up);
  * boss mind (H2): Dirichlet counts of the next animation given (previous animation, distance band, what I
    was doing), with a back-off pool over my action;
  * hit model: P(I get hit at this frame | animation, time in it, distance, bearing of me in the boss's
    facing frame), from frames where I was vulnerable, and the mean damage per animation;
  * my own body: per action, my displacement relative to the boss direction at the press, the frames until
    I can act again, and P(my attack lands | distance) with its mean damage.
Known a priori (game knowledge, as a player reads the wiki): roll i-frames and guard chip.

Planning: MPC over K imagined futures; the value is expected damage dealt - 2.5 x expected damage taken
(hit probabilities are integrated, not sampled, with one hit per boss animation instance).
"""
from __future__ import annotations

import os

import numpy as np
from scipy.ndimage import gaussian_filter

from .env import NONE, ROLL, LIGHT, GUARD, HEAL, HEAVY, BACKSTEP, N_BUTTONS, REAL2
from .boss import heading

DT = 3                       # decision period in frames (SoulsGym steps are 0.1 s)
TB, DB, AB = 3, 0.5, 8
CONTACT = os.environ.get("LP_CONTACT") == "1"       # hit-table bins: 3 frames, 0.5 m, 8 bearings
NT, ND = 60, 18              # up to 180 frames into an animation, up to 9 m


def anim_id(env):
    b = env.boss
    if getattr(env, "boss_stun", 0) > 0: return 300
    if b.kind == "strike": return int(b.move_id)
    return 100 if b.kind == "walk" else 200


def obs_of(env):
    """The SoulsGym-shaped view (memory interface) of our arena."""
    b = env.boss
    return dict(player_xy=env.p_xy.copy(), boss_xy=b.root.copy(), boss_yaw=float(heading(env.d.qpos[3:7])),
                boss_anim=anim_id(env), player_hp=float(env.hp), boss_hp=float(env.boss_hp), player_act=int(env.act),
                player_act_t=int(env.act_t), free=bool(env.player_free()), stamina=float(env.stamina), flasks=env.flasks,
                t=int(env.t), phase=bool(env.phase))


def _ucls(act):
    return {NONE: 0, GUARD: 0, ROLL: 1, BACKSTEP: 1, LIGHT: 2, HEAVY: 2, HEAL: 3}.get(act, 0)


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


ACLOCK = os.environ.get("LP_ACLOCK", "0") == "1"
READ2 = os.environ.get("LP_READ", "0") == "2"
READ = os.environ.get("LP_READ", "0") in ("1", "2")
GEOM = os.environ.get("LP_GEOM", "0") == "1"            # H27: weapon-geometry contact model shared across moves
GUARDST = os.environ.get("LP_GUARDST", "0") == "1"      # guard costs stamina in imagination
TEMPO = os.environ.get("LP_TEMPO", "0") == "1"          # H30: perceive each swing's tempo (clock rate)
ADAPT = os.environ.get("LP_ADAPT", "0") == "1"          # H26: surprise-gated belief revision
ADAPT_UNC = float(os.environ.get("LP_ADAPT_UNC", 0))     # H26: caution bonus where hit evidence is thin


class WorldModel:
    def __init__(self, seed=0, dt=1):
        self.dt = dt                      # frames per observation (1 in our arena, 3 for SoulsGym's 0.1 s steps)
        self.tb = max(1, TB // dt)        # observations per hit-table time bin
        self.walk = []                    # observed walking speed (m per frame)
        self.lib = {}                     # anim -> list of (path (T,2) in start frame, dyaw (T,), duration)
        self.trans = {}                   # (prev, dband, ucls) -> {anim: count}
        self.hn, self.hh = {}, {}         # anim -> (NT, ND, AB) counts of vulnerable frames / hits
        self.dmg = {}                     # anim -> [sum, n]
        self.body = {}                    # my action -> list of (disp (T,2) in boss-direction frame, free_at)
        self.land = {}                    # LIGHT/HEAVY -> list of (dist at press, dmg dealt)
        self.cur = None; self.prev = 200; self.prev2 = 200; self.tab = {}
        self.trans2 = {}                  # (prev2, prev, dband, ucls) -> {anim: count}: where in its string the boss is
        self.rng = np.random.default_rng(seed)

    # -- logging -----------------------------------------------------------------------------------------
    def observe(self, o, o_prev=None):
        a = o["boss_anim"]
        restart = o_prev is not None and o.get("boss_anim_t") is not None and o["boss_anim_t"] < o_prev.get("boss_anim_t", 0) - 1e-3
        inst = o.get("inst")             # honest perception: the same attack can be renamed as more of it is seen
        if inst is not None and self.cur is not None and inst == self.cur.get("inst") and a != self.cur["a"] and not restart:
            self.cur["a"] = a
        if self.cur is None or (a != self.cur["a"] if inst is None else inst != self.cur.get("inst")) or restart:
            self._close()
            d = float(np.linalg.norm(o["player_xy"] - o["boss_xy"]))
            self.cur = dict(a=a, xy0=o["boss_xy"].copy(), yaw0=o["boss_yaw"], path=[], dyaw=[], hit=False,
                            ctx=(self.prev, int(d > 2.5) + int(d > 5.0), _ucls(o["player_act"])), p2=self.prev2, inst=inst)
        c = self.cur; tau = len(c["path"])
        c["path"].append(_rot(o["boss_xy"] - c["xy0"], -c["yaw0"])); c["dyaw"].append(o["boss_yaw"] - c["yaw0"])
        # animation clock in observation units: it stands still while the boss holds a delayed wind-up (pose phase,
        # which a player can see), so hits keyed on it do not blur across hold lengths (H5, LP_ACLOCK)
        c.setdefault("ta", []).append(int(round(float(o.get("boss_anim_t") or 0.0) * 30.0 / self.dt)))
        if len(c["ta"]) >= 2 and c["ta"][-1] > c["ta"][-2]:      # H30: how fast this move's clock runs (ta units per step)
            R = self.__dict__.setdefault("rate", {}); R[a] = 0.8 * R.get(a, float(c["ta"][-1] - c["ta"][-2])) + 0.2 * (c["ta"][-1] - c["ta"][-2])
        if ACLOCK: tau = c["ta"][-1]
        if ACLOCK: self._log_read(o, o_prev, c)
        if GEOM and o.get("blade3") is not None and tau < NT * self.tb: self._blade_log(a, tau, o, o_prev)
        if o_prev is not None:
            hit = o["player_hp"] < o_prev["player_hp"] - 0.5 and o_prev["player_act"] != HEAL
            i0_, i1_ = getattr(self, "ifr", (1, 14))
            vuln = not (o_prev["player_act"] == ROLL and i0_ <= o_prev["player_act_t"] <= i1_) and o_prev["player_act"] != GUARD
            # H37 (sample efficiency): a swing that I rolled through or blocked still REACHED me. The tables learned only
            # from frames where I could be hurt, so every dodge or block threw its evidence away, and the blade-passed
            # frames after it were counted as misses. On boss 10 that left p(hit) at 1.6 m near 0.05 for swings that hit
            # a standing player every time. With LP_CONTACT=1 a dodged / blocked contact counts as a hit of the geometry.
            if CONTACT and o.get("contact") and not c["hit"]:
                hit = True; vuln = True
            if vuln and not c["hit"] and tau < NT * self.tb:
                rel = _rot(o_prev["player_xy"] - o_prev["boss_xy"], -o_prev["boss_yaw"])
                k = (a, min(tau // self.tb, NT - 1), min(int(np.linalg.norm(rel) / DB), ND - 1),
                     int((np.arctan2(rel[1], rel[0]) + np.pi) / (2 * np.pi) * AB) % AB)
                if ADAPT: self._surprise(a, k, hit)
                if GEOM and o_prev.get("blade3") is not None: self._contact_learn(o_prev, o, hit)
                self.hn.setdefault(a, np.zeros((NT, ND, AB)))[k[1:]] += 1
                if getattr(self, "tom", None) is not None: self.tom.obs_hit(a, k[1], k[2], k[3], hit)
                if hit:
                    self.hh.setdefault(a, np.zeros((NT, ND, AB)))[k[1:]] += 1
                    if o["player_hp"] < o_prev["player_hp"] - 0.5:
                        s = self.dmg.setdefault(a, [0.0, 0]); s[0] += o_prev["player_hp"] - o["player_hp"]; s[1] += 1
            if hit: c["hit"] = True
            self._log_body(o, o_prev)

    # -- H27: weapon geometry -----------------------------------------------------------------------------------
    @staticmethod
    def _bframe(q, o):
        """World 3D point (x, y up, z) -> boss frame (forward/side in the planner's 2D convention, height)."""
        r = _rot(np.array([q[0] - o["boss_xy"][0], q[2] - o["boss_xy"][1]]), -o["boss_yaw"]); return np.array([r[0], r[1], q[1]])

    def _blade_log(self, a, tau, o, op):
        """Where this move's weapon (hand -> tip) is at each clock bin, in the boss's frame. Seen every time the boss
        swings, whether or not it hits me: a new or changed move needs its weapon path seen once, not dozens of hits."""
        h = self._bframe(o["hand3"], o); t = self._bframe(o["blade3"][1], o)
        sp = 0.0
        if op is not None and op.get("blade3") is not None:
            sp = float(np.linalg.norm(np.subtract(o["blade3"][1], op["blade3"][1]))) / max(self.dt, 1)
        L = self.__dict__.setdefault("blib", {}).setdefault(a, {}); b = min(tau // self.tb, NT - 1)
        e = L.setdefault(b, [np.zeros(3), np.zeros(3), 0.0, 0])
        w = 1.0 / (e[3] + 1) if e[3] < 20 else 0.05                     # running mean, recency-weighted after 20
        e[0] = e[0] + w * (h - e[0]); e[1] = e[1] + w * (t - e[1]); e[2] += w * (sp - e[2]); e[3] += 1

    @staticmethod
    def _seg_body(hd, tp, rel):
        """Closest approach of the hand->tip segment to my body (vertical, 0.3-1.6 m) standing at rel."""
        best = 9.0
        for u in np.linspace(0, 1, 7):
            q = hd + u * (tp - hd); hz = float(np.hypot(q[0] - rel[0], q[1] - rel[1]))
            vz = max(0.0, 0.3 - q[2], q[2] - 1.6); best = min(best, float(np.hypot(hz, vz)))
        return best

    def _cfeat(self, dseg, sp):
        return np.array([1.0, dseg, dseg * dseg, min(sp, 1.0), min(sp, 1.0) * dseg])

    def _contact_learn(self, op, o, hit):
        """Online logistic contact model: p(hit this step | blade distance to my body, blade speed). Shared by every
        move and every boss: what makes a swing hurt, not which swing it is."""
        rel = _rot(op["player_xy"] - op["boss_xy"], -op["boss_yaw"])
        ds = []
        for q in (op, o):
            if q.get("blade3") is None: continue
            ds.append(self._seg_body(self._bframe(q["hand3"], op), self._bframe(q["blade3"][1], op), rel))
        if not ds: return
        sp = float(np.linalg.norm(np.subtract(o["blade3"][1], op["blade3"][1]))) / max(self.dt, 1) if o.get("blade3") is not None else 0.0
        x = self._cfeat(min(ds), sp)
        w = self.__dict__.setdefault("cw", np.array([-3.0, -2.0, 0.0, 2.0, 0.0]))
        p = 1.0 / (1.0 + np.exp(-float(x @ w)))
        lr = 0.05 * (4.0 if hit else 1.0)                                # hits are rare: weight them up
        self.cw = w + lr * (float(hit) - p) * x
        self.__dict__.setdefault("cn", 0); self.cn += 1

    def p_geom(self, a, tau, rel):
        L = getattr(self, "blib", {}).get(a); w = getattr(self, "cw", None)
        if L is None or w is None or getattr(self, "cn", 0) < 200: return None
        e = L.get(min(tau // self.tb, NT - 1))
        if e is None: return None
        x = self._cfeat(self._seg_body(e[0], e[1], rel), e[2])
        return 1.0 / (1.0 + np.exp(-float(x @ w)))

    def _surprise(self, a, k, hit):
        """H26 (Aryan, Dec 1: "minor changes in the boss's moveset shouldn't mean it gets no damage ... change the model
        and learning architecture"): beliefs that can be overturned. Count tables never forget, so a boss that changes
        (boss 9 -> 10: the slice now connects at 1.6 m) stays "safe" in the model for hundreds of observations.
        Pearce-Hall associability / change-point inference: per move, alpha tracks recent surprise |outcome - p|.
        A surprising outcome discounts that move's old evidence by (1 - alpha) and refreshes its table at once (within
        the fight); surprise across many moves (the boss as a whole changed) discounts every table."""
        t = self.tab.get(a); p = float(t[k[1:]]) if t is not None else 0.05
        sp = abs(float(hit) - p); A = self.__dict__.setdefault("assoc", {})
        al = A.get(a, 0.2); al = 0.85 * al + 0.15 * sp; A[a] = al
        if sp > 0.7 and al > 0.15:                       # a confident prediction was just wrong
            keep = max(0.3, 1.0 - al)
            if a in self.hn: self.hn[a] *= keep
            if a in self.hh: self.hh[a] *= keep
            self.__dict__.setdefault("n_surprise", 0); self.n_surprise += 1
            self._refresh_one(a)
            g = self.__dict__.setdefault("g_surp", []); g.append(a); del g[:-6]
            if len(set(g)) >= 3 and len(g) >= 6:          # change point: several moves surprised me recently
                for b in list(self.hn): self.hn[b] *= 0.6
                for b in list(self.hh): self.hh[b] *= 0.6
                self.g_surp = []; self.__dict__.setdefault("n_change", 0); self.n_change += 1
                self._refresh_tab()

    def _refresh_one(self, a):
        n = self.hn.get(a); h = self.hh.get(a, np.zeros_like(n)) if n is not None else None
        if n is None: return
        ns = gaussian_filter(n, (1.0, 1.0, 0.7), mode=("nearest", "nearest", "wrap"))
        hs = gaussian_filter(h, (1.0, 1.0, 0.7), mode=("nearest", "nearest", "wrap"))
        self.tab[a] = (hs + 0.05 * 0.5) / (ns + 0.5)
        if ADAPT_UNC > 0:   # caution where evidence is thin: Beta upper quantile (new or just-revised situations)
            pm = self.tab[a]; self.tab[a] = np.minimum(1.0, pm + ADAPT_UNC * np.sqrt(pm * (1 - pm) / (ns + 2)))
        self.__dict__.setdefault("_strike", {}).pop(a, None)

    def forget(self, g=None):
        """Recency weighting between fights (H26): old evidence fades at rate g per fight."""
        g = float(os.environ.get("LP_FORGET", 0.97)) if g is None else g
        for b in self.hn: self.hn[b] *= g
        for b in self.hh: self.hh[b] *= g
        for ctx_, c in self.trans.items():
            for m in c: c[m] *= g

    def _log_read(self, o, op, c):
        """Theory of mind about my rolls (H6, LP_READ): does the boss hold its swing when it sees me roll? Per move and
        clock bin at my press: how often its animation clock then freezes, and for how long."""
        rp = getattr(self, "_rp", None)
        if rp is not None:
            if c is not rp["c"] or rp["n"] >= 12:
                t = self.__dict__.setdefault("read", {}).setdefault((rp["a"], rp["bin"]), [0, 0, 0])
                t[0] += 1; t[1] += rp["hold"] >= 2; t[2] += rp["hold"]
                if rp.get("lb") is not None:      # H8: was a roll pressed this far before the strike caught?
                    q = self.__dict__.setdefault("caught", {}).setdefault((rp["a"], rp["lb"]), [0, 0])
                    q[0] += 1; q[1] += rp["hit"]
                self._rp = rp = None
            else:
                rp["n"] += 1
                if len(c["ta"]) > 1 and c["ta"][-1] == c["ta"][-2]: rp["hold"] += 1
                if op is not None and o["player_hp"] < op["player_hp"] - 0.5 and op["player_act"] != HEAL: rp["hit"] = 1
        pressed = op is not None and o["player_act"] == ROLL and (op["player_act"] != ROLL or o["player_act_t"] < op["player_act_t"])
        if READ2 and len(c["ta"]) > 1 and not pressed and o["player_act"] != ROLL:
            b = self.__dict__.setdefault("hold_base", {}).setdefault((c["a"], c["ta"][-2] // 2), [0, 0])
            b[0] += 1; b[1] += c["ta"][-1] == c["ta"][-2]
        if pressed and rp is None:
            key = self.lead_bin(c["a"], c["ta"][-1]) if READ2 else c["ta"][-1] // 2
            self._rp = dict(c=c, a=c["a"], bin=key, ta=c["ta"][-1], n=0, hold=0, hit=0, lb=self.lead_bin(c["a"], c["ta"][-1]))

    def strike_ta(self, a):
        """First clock step where the learned hit chance anywhere near me passes 15%: when this move's swing lands."""
        st = self.__dict__.setdefault("_strike", {})
        if a not in st:
            t = self.tab.get(a)
            if t is None: return None
            m = t[:, :8, :].max(axis=(1, 2)); i = np.nonzero(m > 0.15)[0]
            st[a] = int(i[0]) * self.tb if len(i) else None
        return st[a]

    def lead_bin(self, a, ta):
        s_ = self.strike_ta(a)
        return None if s_ is None else int(np.clip(s_ - ta, -4, 14)) // 2

    def p_read2(self, a, ta):
        """Extra chance that the boss holds because I rolled now (vs its hold rate at this clock anyway), and the hold."""
        lb = self.lead_bin(a, ta)
        t = getattr(self, "read", {}).get((a, lb))
        if lb is None or not t or t[0] < 3: return 0.0, 0
        b = getattr(self, "hold_base", {}).get((a, ta // 2), [0, 0])
        base = 1 - (1 - (b[1] + 0.1) / (b[0] + 1.0)) ** 6      # chance of a freeze within the next ~6 steps anyway
        p = max(0.0, t[1] / t[0] - base)
        return p, int(round(t[2] / max(1, t[1]))) if t[1] else 0

    def p_read(self, a, ta):
        t = getattr(self, "read", {}).get((a, ta // 2))
        if not t: return 0.0, 0
        return (t[1] + 0.05) / (t[0] + 1.0), int(round(t[2] / max(1, t[1]))) if t[1] else 0

    def _close(self):
        c = self.cur
        if c is None or len(c["path"]) < 2: return
        self.lib.setdefault(c["a"], []).append((np.array(c["path"]), np.array(c["dyaw"]), len(c["path"]), np.array(c.get("ta", []))))
        if len(self.lib[c["a"]]) > 200: self.lib[c["a"]].pop(0)
        t = self.trans.setdefault(c["ctx"], {}); t[c["a"]] = t.get(c["a"], 0) + 1
        tom = getattr(self, "tom", None)
        if tom is not None:                    # H11: score this choice under every boss hypothesis
            tom.obs_trans(c["ctx"], c["a"])
            if tom.n_trans % 10 == 0: self._refresh_tab()
        elif int(os.environ.get("LP_REFRESH_N", 0)) > 0:   # within-fight learning without ToM (H11c control)
            self._ncl = getattr(self, "_ncl", 0) + 1
            if self._ncl % int(os.environ["LP_REFRESH_N"]) == 0: self._refresh_tab()
        t2 = self.trans2.setdefault((c.get("p2", 200),) + c["ctx"], {}); t2[c["a"]] = t2.get(c["a"], 0) + 1
        self.prev2, self.prev = self.prev, c["a"]

    def _log_body(self, o, op):
        if o["player_act"] in (NONE, GUARD) and op["player_act"] in (NONE, GUARD) and getattr(self, "_last_dir", 0):
            v = float(np.linalg.norm(o["player_xy"] - op["player_xy"])) / self.dt
            if v > 1e-3: self.walk = (self.walk + [(op["player_act"], v)])[-500:]
        if o["player_act"] in (ROLL, LIGHT, HEAVY, BACKSTEP, HEAL) and (op["player_act"] != o["player_act"] or o["player_act_t"] < op["player_act_t"]):
            to_b = op["boss_xy"] - op["player_xy"]
            self._press = dict(key=(o["player_act"], getattr(self, "_last_dir", 0)), xy0=op["player_xy"].copy(),
                               ang=float(np.arctan2(to_b[1], to_b[0])), disp=[], d0=float(np.linalg.norm(to_b)),
                               bhp=op["boss_hp"], t0=o["t"])
        p = getattr(self, "_press", None)
        if p is not None:
            p["disp"].append(_rot(o["player_xy"] - p["xy0"], -p["ang"]))
            if o["free"] or len(p["disp"]) > 60:
                self.body.setdefault(p["key"], []).append((np.array(p["disp"]), len(p["disp"])))
                if p["key"][0] in (LIGHT, HEAVY) and 0 <= p["bhp"] - o["boss_hp"] <= 150:
                    self.land.setdefault(p["key"][0], []).append((p["d0"], p["bhp"] - o["boss_hp"]))
                if p["key"][0] == LIGHT:
                    self.tries = (getattr(self, "tries", []) + [(p["d0"], float(p["bhp"] - o["boss_hp"] > 0.5))])[-400:]
                self._press = None

    def note_dir(self, a):
        self._last_dir = a // N_BUTTONS

    # -- derived tables ------------------------------------------------------------------------------------
    def refresh(self):
        self._refresh_tab()

    def _refresh_tab(self):
        self.tab = {}; self._strike = {}
        tom = getattr(self, "tom", None)
        if tom is not None: tom.refresh_draw()
        sm = {}
        for a, n in self.hn.items():
            h = self.hh.get(a, np.zeros_like(n))
            sm[a] = (gaussian_filter(n, (1.0, 1.0, 0.7), mode=("nearest", "nearest", "wrap")),
                     gaussian_filter(h, (1.0, 1.0, 0.7), mode=("nearest", "nearest", "wrap")))
        # pooled prior (LP_POOL=k pseudo-counts): a move's hit table starts from what all *attacks* seen so far did at the
        # same time-in-move, distance and bearing (a hierarchical prior across moves and bosses), instead of a flat 5%
        k = float(os.environ.get("LP_POOL", 0)); self.pool = None
        atk = [a for a in sm if self.hh.get(a) is not None and self.hh[a].sum() > 0]
        if k > 0 and atk:
            PN = sum(sm[a][0] for a in atk); PH = sum(sm[a][1] for a in atk)
            self.pool = (PH + 0.05 * 0.5) / (PN + 0.5)
        for a, (ns, hs) in sm.items():
            pt = tom.prior_tab(a) if tom is not None else None
            if pt is not None: self.tab[a] = (hs + tom.k * pt) / (ns + tom.k)     # H11: borrowed from similar bosses
            elif self.pool is not None: self.tab[a] = (hs + k * self.pool) / (ns + k)
            else: self.tab[a] = (hs + 0.05 * 0.5) / (ns + 0.5)      # weak prior 5% where unseen
            if ADAPT_UNC > 0 and pt is None:
                pm = self.tab[a]; self.tab[a] = np.minimum(1.0, pm + ADAPT_UNC * np.sqrt(pm * (1 - pm) / (ns + 2)))
        if tom is not None:
            for a in tom.known_moves() - set(sm):
                pt = tom.prior_tab(a)
                if pt is not None: self.tab[a] = pt
        self.mdmg = {a: s[0] / s[1] for a, s in self.dmg.items() if s[1]}
        w = [v for k, v in self.walk if k == NONE]; g = [v for k, v in self.walk if k == GUARD]
        self.v_walk = float(np.median(w)) if w else 0.12; self.v_guard = float(np.median(g)) if g else 0.06
        self.gdmg = float(np.mean(list(self.mdmg.values()))) if self.mdmg else 20.0

    def p_hit(self, a, tau, rel):
        t = self.tab.get(a)
        if t is None: t = getattr(self, "pool", None)
        d = float(np.hypot(rel[0], rel[1]))
        pg = self.p_geom(a, tau, rel) if GEOM else None
        if t is None: return pg if pg is not None else 0.02
        if d / DB >= ND: return 0.0 if pg is None else pg
        ib = (min(tau // self.tb, NT - 1), int(d / DB), int((np.arctan2(rel[1], rel[0]) + np.pi) / (2 * np.pi) * AB) % AB)
        pt = float(t[ib])
        if pg is None: return pt
        # H27: blend the move's own table with the geometric prediction by how much direct evidence the cell has
        n = float(self.hn[a][ib]) if a in self.hn else 0.0; k = float(os.environ.get("LP_GEOM_K", 10))
        return (n * pt + k * pg) / (n + k)

    def sample_next(self, prev, d, uc, prev2=None, first=False):
        ctx = (prev, int(d > 2.5) + int(d > 5.0), uc)
        c = dict(self.trans.get(ctx, {}))
        g = getattr(self, "gru_next", None)
        if first and g:                       # H15b: the recurrent boss-mind's prediction for the move after this one
            kg = float(os.environ.get("LP_GRU_K", 5.0))
            for a, pa in g.items(): c[a] = c.get(a, 0) + kg * pa
        tom = getattr(self, "tom", None)
        if tom is not None:
            for a, n in tom.prior_next(ctx).items(): c[a] = c.get(a, 0) + n
        if prev2 is not None and os.environ.get("LP_ORDER2", "0") == "1":   # second order: the boss's string so far
            c2 = {}
            for k, v in self.trans2.items():
                if k[:3] == (prev2,) + ctx[:2]:
                    w = 1.0 if k[3] == uc else 0.3
                    for a, n in v.items(): c2[a] = c2.get(a, 0) + w * n
            if sum(c2.values()) >= 3:
                c = {a: 3.0 * n for a, n in c2.items()}
                for a, n in self.trans.get(ctx, {}).items(): c[a] = c.get(a, 0) + 0.3 * n
                ks = list(c); p = np.array([c[k] for k in ks], float) + 0.2
                return ks[int(self.rng.choice(len(ks), p=p / p.sum()))]
        for k, v in self.trans.items():     # back-off over my action (bosses share their distance rules)
            if k[:2] == ctx[:2] and k != ctx:
                for a, n in v.items(): c[a] = c.get(a, 0) + 0.3 * n
        if not c:
            for k, v in self.trans.items():
                if k[1] == ctx[1]:
                    for a, n in v.items(): c[a] = c.get(a, 0) + n
        if not c: return None
        ks = list(c); p = np.array([c[k] for k in ks], float) + 0.2
        return ks[int(self.rng.choice(len(ks), p=p / p.sum()))]

    def rate_now(self, c=None):
        """H30: the current swing's tempo, read from its own clock over the last few steps (holds excluded), falling back
        to this move's recent tempo. A boss variant that swings 20% slower is seen as slower within 0.2 s."""
        c = c if c is not None else self.cur
        if c is None: return 1.0
        ta = c.get("ta") or []
        inc = [ta[i] - ta[i - 1] for i in range(max(1, len(ta) - 3), len(ta)) if ta[i] > ta[i - 1]]
        if inc: return float(np.clip(np.mean(inc), 0.3, 3.0))
        return float(np.clip(getattr(self, "rate", {}).get(c["a"], 1.0), 0.3, 3.0))

    def strike_secs(self, c=None):
        """Real seconds until the current swing lands, by my own estimate (strike clock / perceived tempo)."""
        c = c if c is not None else self.cur
        if c is None or not c.get("ta"): return None
        st = self.strike_ta(c["a"])
        if st is None: return None
        r = self.rate_now(c) if TEMPO else 1.0
        return (st - c["ta"][-1]) / r * self.dt / 30.0

    def sample_inst(self, a, tau_min=0, ta_now=None):
        L = self.lib.get(a)
        if not L: return None
        ok = [x for x in L if x[2] > tau_min]
        if ACLOCK and ta_now is not None and tau_min > 0:     # instances whose hold so far matches what I saw
            m = [x for x in ok if len(x) > 3 and len(x[3]) > tau_min - 1 and abs(int(x[3][tau_min - 1]) - ta_now) <= 1]
            ok = m or ok
        L = ok or L
        return L[int(self.rng.integers(len(L)))]


class LearnedPlanner:
    def __init__(self, wm: WorldModel, seed=0, K=None, H=None):
        self.wm, self.rng = wm, np.random.default_rng(seed)
        self.K = K or int(os.environ.get("LP_K", 8)); self.H = H or int(os.environ.get("LP_H", 45))
        self.hold, self.hold_n = 0, 0

    def reset(self, env):
        self.o_prev = None; self.hold_n = 0; self.wm.cur = None; self.wm._press = None; self.wm.refresh()
        self.dmg_t = 0; self.bhp = env.boss_hp

    def observe(self, env):
        o = obs_of(env); self.wm.observe(o, self.o_prev); self.o_prev = o; return o

    def _body(self, a):
        key = (a % N_BUTTONS, a // N_BUTTONS)
        L = self.wm.body.get(key)
        if L: return L[int(self.rng.integers(len(L)))]
        return None

    def _seg(self, a, k0, p0, ang):
        """One action segment of my own body in imagination: (btn, dir, body, start, start pos, angle, free_at)."""
        btn, di = a % N_BUTTONS, a // N_BUTTONS
        body = self._body(a) if btn not in (NONE, GUARD) else None
        if btn in (ROLL, LIGHT, HEAVY, BACKSTEP, HEAL) and body is None:
            body = (np.zeros((20, 2)), 20)
        free = body[1] if body is not None else max(1, (6 if di else 1) // self.wm.dt)
        mv = _rot(np.array([1.0, 0.0]), ang + (di - 1) * np.pi / 4) if di else np.zeros(2)
        return dict(btn=btn, di=di, body=body, k0=k0, p0=p0.copy(), ang=ang, free=k0 + free, mv=mv)

    def _imagine(self, o, a, a2=None):
        wm = self.wm; c = wm.cur
        if c is None: return 0.0
        dt = wm.dt
        tau = len(c["path"]) - 1
        inst = wm.sample_inst(c["a"], tau + 1, (c.get("ta") or [None])[-1])
        ba, bxy0, byaw0 = c["a"], c["xy0"], c["yaw0"]
        p = o["player_xy"].copy(); to_b = o["boss_xy"] - p; ang0 = float(np.arctan2(to_b[1], to_b[0]))
        sg = self._seg(a, 0, p, ang0); first = sg
        hit_inst = 0.0; taken = 0.0; dealt = 0.0
        prev = ba; prev2 = c["ctx"][0]; bxy = o["boss_xy"]; byaw = o["boss_yaw"]
        freeze = 0
        if READ and first["btn"] == ROLL and c.get("ta"):     # the boss may read my roll and hold its swing
            pr_, h_ = (wm.p_read2 if READ2 else wm.p_read)(ba, c["ta"][-1])
            if h_ > 0 and wm.rng.random() < pr_: freeze = h_
        ntr = 0; tau0 = tau; r_now = wm.rate_now(c) if TEMPO else 1.0; st_left = float(o.get("stamina", 100.0))
        for k in range(max(1, self.H // dt)):
            # boss pose
            if freeze > 0 and k >= 1:
                freeze -= 1                       # held wind-up: pose and swing clock stand still
            elif inst is not None and tau + 1 < inst[2]:
                tau += 1
                bxy = bxy0 + _rot(inst[0][tau], byaw0); byaw = byaw0 + inst[1][tau]
            else:   # the boss decides its next animation from where I am and what I do (H2)
                bxy = bxy0 + (_rot(inst[0][-1], byaw0) if inst is not None else np.zeros(2))
                d = float(np.linalg.norm(p - bxy))
                nxt = wm.sample_next(prev, d, _ucls(sg["btn"] if k < sg["free"] else NONE), prev2, first=(ntr == 0))
                ntr += 1
                if nxt is None: break
                prev2, prev = prev, nxt; ba = nxt; inst = wm.sample_inst(ba); tau = 0; hit_inst = 0.0
                tp = p - bxy; bxy0, byaw0 = bxy, float(np.arctan2(tp[1], tp[0]))
                if inst is None: break
                byaw = byaw0
            # my body: the follow-up starts as soon as the first action lets me act again
            if a2 is not None and sg is first and k >= first["free"]:
                tb = bxy - p; sg = self._seg(a2, k, p, float(np.arctan2(tb[1], tb[0])))
            j = k - sg["k0"]
            if sg["body"] is not None and j < len(sg["body"][0]):
                p = sg["p0"] + _rot(sg["body"][0][j], sg["ang"])
            elif k < sg["free"] and sg["di"] and sg["btn"] in (NONE, GUARD):
                p = p + sg["mv"] * (wm.v_guard if sg["btn"] == GUARD else wm.v_walk) * dt
            a_now = sg["btn"] if k < sg["free"] else NONE
            t_in = j * dt + 1
            # threat
            i0_, i1_ = getattr(wm, "ifr", (1, 14))      # H25: my roll's invincible frames (learned per body when LP_LEARN_IFR=1)
            vuln = not (a_now == ROLL and i0_ <= t_in <= i1_) and a_now != GUARD
            rel = _rot(p - bxy, -byaw)
            if TEMPO and ACLOCK and ntr == 0 and freeze == 0 and c.get("ta"):
                clk = int(round(c["ta"][-1] + r_now * (tau - tau0)))    # H30: the current swing at its perceived tempo
            elif TEMPO and ACLOCK and ntr > 0:
                clk = int(round(getattr(wm, "rate", {}).get(ba, 1.0) * tau))
            else:
                clk = (int(inst[3][min(tau, len(inst[3]) - 1)]) if (ACLOCK and inst is not None and len(inst) > 3 and len(inst[3])) else tau)
            ph = wm.p_hit(ba, clk, rel)
            dm = wm.mdmg.get(ba, wm.gdmg)
            if a_now == GUARD and GUARDST:      # reviewer: imagined guard was free; blocks cost stamina, an empty bar breaks the guard
                st_left -= (1 - hit_inst) * ph * dm * 1.3
                if st_left < 0: a_now = NONE; vuln = True
            if a_now == GUARD: dm *= 0.25
            if vuln or a_now == GUARD:
                taken += (1 - hit_inst) * ph * dm; hit_inst += (1 - hit_inst) * ph
        # my attacks
        for s_ in ([first] if (a2 is None or sg is first) else [first, sg]):
            if s_["btn"] in (LIGHT, HEAVY) and wm.land.get(s_["btn"]):
                d0 = float(np.linalg.norm(o["boss_xy"] - s_["p0"]))
                L = np.array(wm.land[s_["btn"]]); w = np.exp(-0.5 * ((L[:, 0] - d0) / 0.4) ** 2) + 1e-9
                dealt += float((w * L[:, 1]).sum() / w.sum())
        v = dealt - self.risk * taken
        # human-style priors (LLM-critic round 1): every commitment has a cost, so whiffs and idle rolls are net
        # losses; ending on the boss's flank is worth a little (humans circle away from the weapon side)
        for s_ in ([first] if (a2 is None or sg is first) else [first, sg]):
            if s_["btn"] == ROLL: v -= float(os.environ.get("LP_C_ROLL", 0))
            elif s_["btn"] in (LIGHT, HEAVY) and not (s_ is first and getattr(self, "_open", False)):
                v -= float(os.environ.get("LP_C_ATK", 0))      # (LP_OPEN: no cost on a clean opening, critic round 6)
        ks = float(os.environ.get("LP_SIDE", 0))
        if ks > 0:
            rel_end = _rot(p - bxy, -byaw); ang = abs(np.arctan2(rel_end[1], rel_end[0]))
            v += ks * (1 - np.cos(ang)) / 2 if float(np.hypot(*rel_end)) < 4.0 else 0.0
        kw = float(os.environ.get("LP_WALL", 0))
        if kw > 0:   # H19: pros fight in open ground and never back into the wall (Aryan, Dec 1); arena radius 13.5 m
            v -= kw * max(0.0, float(np.linalg.norm(p)) - (13.5 - float(os.environ.get("LP_WALL_M", 4.0))))
        self._taken, self._dealt = taken, dealt
        d_end = float(np.linalg.norm(p - bxy))
        dt_ = getattr(self, "d_target", 1.6)
        if dt_ > 1.6: return v - self.w_close * abs(d_end - dt_)      # spacing: wait just outside the boss's reach
        return v - self.w_close * max(0.0, d_end - 1.6)

    def _threat_left(self, o):
        """Largest learned hit chance over the rest of the boss's current move, where I stand now."""
        wm = self.wm; c = wm.cur
        if c is None: return 0.0
        L = wm.lib.get(c["a"])
        if not L: return 0.0
        tau = len(c["path"]) - 1; T = int(np.median([x[2] for x in L]))
        if ACLOCK and c.get("ta"):
            TA = [int(x[3][-1]) for x in L if len(x) > 3 and len(x[3])]
            if TA: tau, T = c["ta"][-1], int(np.median(TA)) + 1
        rel = _rot(o["player_xy"] - o["boss_xy"], -o["boss_yaw"]); r = float(np.hypot(*rel)) + 1e-6
        # around where I stand (a human does not bet on a swing just missing them): +-0.6 m along the line to the boss
        rels = [rel * max(0.3, (r + dr)) / r for dr in (0.0, -0.6, 0.6)] if os.environ.get("LP_GATE_NB") == "1" else [rel]
        if os.environ.get("LP_GATE_WIDE") == "1":
            # critic round 8: the boss turns to track me and my swing lunges ~0.8 m in, so check every bearing at my
            # distance and 0.8 m closer, not only where I stand right now
            rels = [np.array([np.cos(th), np.sin(th)]) * max(0.3, r + dr) for dr in (0.0, -0.8)
                    for th in np.linspace(-np.pi, np.pi, 8, endpoint=False)]
        cur = max([wm.p_hit(c["a"], k, q) for k in range(tau + 1, max(tau + 2, T)) for q in rels] or [0.0])
        if os.environ.get("LP_NEXT", "0") != "1": return cur
        # critic round 6: the next move of a string. If my swing would outlast the boss's current move, what comes
        # next can hit me mid-swing; expected worst hit chance of the sampled next move over the overhang
        W = getattr(self, "_W", None)
        if W is None:
            L_ = [x[1] for k_, v_ in wm.body.items() if k_[0] == LIGHT for x in v_]
            W = self._W = int(np.median(L_)) if L_ else 8
        over = W - max(0, T - tau - 1)
        if over <= 0: return cur
        nx = []
        for _ in range(6):
            m = wm.sample_next(c["a"], r, _ucls(LIGHT))
            nx.append(max([wm.p_hit(m, k, q) for k in range(0, over) for q in rels] or [0.0]) if m is not None else 0.0)
        return max(cur, float(np.mean(nx)))

    def decide(self, o, acts):
        """One decision from a SoulsGym-shaped observation; `acts` are the actions this game offers."""
        if o["boss_hp"] != self.bhp: self.bhp, self.dmg_t = o["boss_hp"], o["t"]
        # risk weight: fixed (LP_RISK), or the exchange rate of an HP race (LP_NORM=k): a trade is worth taking only if
        # it removes a larger fraction of the boss's remaining HP than of mine (first-order win probability)
        k = float(os.environ.get("LP_NORM", 0))
        self.risk = (float(np.clip(o["boss_hp"] / max(o["player_hp"], 1.0), 1.0, 40.0)) * k if k > 0
                     else float(os.environ.get("LP_RISK", 2.5)))
        self.w_close = float(os.environ.get("LP_WCLOSE", 0.5)) * (1 + (o["t"] - self.dmg_t) / 300.0)
        g = float(os.environ.get("LP_GATE", 0)); thr = self._threat_left(o) if g > 0 else 0.0
        # spacing (critic round 3): while the boss's move still threatens, hold LP_SPACE m; step in when it is safe
        sp = float(os.environ.get("LP_SPACE", 0)); self.d_target = sp if (sp > 0 and thr > g) else 1.6
        bout_noatk = False
        if os.environ.get("LP_BOUT") == "1" and g > 0:
            # H20: bout structure (Aryan + visual critic, Dec 1: pros cycle neutral spacing -> short punish -> reset; the
            # agent hovered in the strike zone). A slow, discrete mode sits above the fast planner (hierarchical control,
            # options): NEUTRAL hold LP_BOUT_D m, no swings; ENGAGE only in the punish window just after a boss attack
            # ends (or a stance break); RESET back out after the chain / a hit / 2 s, for at least 1 s.
            now = o["t"]; fps = 30.0; D = float(os.environ.get("LP_BOUT_D", 4.5))
            if thr > g: self._hi_t = now
            took = o["player_hp"] < getattr(self, "_hp_prev", o["player_hp"]) - 0.5; self._hp_prev = o["player_hp"]
            mode = getattr(self, "_mode", "neutral"); hi = getattr(self, "_hi_t", -1e9)
            stunned = bool(o.get("boss_stun", 0))
            if mode == "neutral" and thr <= g and (now - hi < 1.2 * fps or stunned):
                mode, self._m_t0, self._chain_bout = "engage", now, 0
            elif mode == "engage" and (took or thr > g or now - self._m_t0 > 2.0 * fps or
                                       getattr(self, "_chain_bout", 0) >= max(1, int(os.environ.get("LP_MAXCHAIN", 2)))):
                mode, self._m_t0 = "reset", now
            elif mode == "reset" and now - self._m_t0 > 1.0 * fps and float(np.linalg.norm(o["boss_xy"] - o["player_xy"])) > D - 0.7:
                mode = "neutral"
            self._mode = mode
            if mode == "engage": self.d_target = 1.6
            else: self.d_target = D; bout_noatk = True
        reach = float(os.environ.get("LP_REACH", 0))
        if os.environ.get("LP_REACH_LEARN") == "1":
            # H22: learn my own reach (arena v2's humanoid sword is shorter than the told 2.2 m: 66% of swings started
            # at ~2 m whiffed). Reach = farthest 0.25 m distance bin where >= half of my light attacks landed (>= 6 tries)
            L = self.wm.land.get(LIGHT, []); tries = getattr(self.wm, "tries", [])
            if len(tries) >= 20:
                bins = {}
                for d0, ok in tries: b = round(d0 * 4) / 4; q = bins.setdefault(b, [0, 0]); q[0] += 1; q[1] += ok
                good = [b for b, q in bins.items() if q[0] >= 6 and q[1] / q[0] >= 0.5]
                if good: reach = max(good) + 0.125
        if bout_noatk:
            acts = [a for a in acts if a % N_BUTTONS not in (LIGHT, HEAVY)] or acts
        if reach > 0 and float(np.linalg.norm(o["boss_xy"] - o["player_xy"])) > reach:   # no swings at empty air
            acts = [a for a in acts if a % N_BUTTONS not in (LIGHT, HEAVY)] or acts
        dnow = float(np.linalg.norm(o["boss_xy"] - o["player_xy"]))
        if float(os.environ.get("LP_RGATE", 0)) > 0 and thr < float(os.environ["LP_RGATE"]) and dnow > float(os.environ.get("LP_RGATE_D", 4.0)):
            acts = [a for a in acts if a % N_BUTTONS != ROLL] or acts      # no rolls when nothing is coming
        self._open = os.environ.get("LP_OPEN") == "1" and g > 0 and thr < g and dnow <= (reach or 2.2)
        lr = float(os.environ.get("LP_LATEROLL", 0))       # H7: humans roll ~0.3 s before impact (footage); never earlier than lr s
        c_ = self.wm.cur
        if lr > 0 and c_ is not None and c_.get("ta"):
            st_ = self.wm.strike_ta(c_["a"])
            if st_ is not None and self.wm.strike_secs(c_) > lr:
                acts = [a for a in acts if a % N_BUTTONS != ROLL] or acts
        if os.environ.get("LP_LEARNROLL") == "2" and c_ is not None and c_.get("ta"):
            # H8 v2 (locked before testing): defer a roll only if, for this move, a later timing (closer to the strike)
            # has been caught clearly less often: caught(now) > caught(later) + 0.2, each with >= 4 samples
            lb = self.wm.lead_bin(c_["a"], c_["ta"][-1]); cg = getattr(self.wm, "caught", {})
            q = cg.get((c_["a"], lb))
            if lb is not None and q and q[0] >= 4:
                rate = lambda z: (z[1] + 0.5) / (z[0] + 1)
                later = [rate(cg[(c_["a"], b)]) for b in range(-2, lb) if (c_["a"], b) in cg and cg[(c_["a"], b)][0] >= 4]
                if later and rate(q) > min(later) + 0.2:
                    acts = [a for a in acts if a % N_BUTTONS != ROLL] or acts
        if os.environ.get("LP_LEARNROLL") == "1" and c_ is not None and c_.get("ta"):
            # H8: learned roll timing: skip a roll if rolls pressed this far before this move's strike usually got caught
            lb = self.wm.lead_bin(c_["a"], c_["ta"][-1])
            q = getattr(self.wm, "caught", {}).get((c_["a"], lb))
            if q and q[0] >= 4 and (q[1] + 0.5) / (q[0] + 1) > float(os.environ.get("LP_CAUGHT", 0.4)):
                acts = [a for a in acts if a % N_BUTTONS != ROLL] or acts
        rd = float(os.environ.get("LP_RDROP", 0))          # control (reviewer, H7): drop rolls at random, matched rate
        if rd > 0 and self.wm.rng.random() < rd:
            acts = [a for a in acts if a % N_BUTTONS != ROLL] or acts
        mc = int(os.environ.get("LP_MAXCHAIN", 0))            # one or two hits per opening, then reset
        if mc > 0:
            key = (self.wm.cur or {}).get("inst") or id(self.wm.cur)
            if getattr(self, "_chain_key", None) != key: self._chain_key, self._chain = key, 0
            if self._chain >= mc: acts = [a for a in acts if a % N_BUTTONS not in (LIGHT, HEAVY)] or acts
        if g > 0 and thr > g:
            acts = [a for a in acts if a % N_BUTTONS != HEAL] or acts      # drink only when the boss is not mid-move
        if g > 0 and thr > g:     # human prior (critic round 2): don't start a swing into the boss's swing
            acts = [a for a in acts if a % N_BUTTONS not in (LIGHT, HEAVY)] or acts
        vals = [np.mean([self._imagine(o, a) for _ in range(self.K)]) for a in acts]
        if os.environ.get("LP_TWO", "1") == "1":     # two-step plans: an action, then the best follow-up (B74 analogue)
            fol = [5 * N_BUTTONS + ROLL, 3 * N_BUTTONS + ROLL, 7 * N_BUTTONS + ROLL, GUARD, LIGHT]
            for i in np.argsort(vals)[::-1][:int(os.environ.get("LP_TOPK", 3))]:
                for a2 in fol:
                    vals[i] = max(vals[i], np.mean([self._imagine(o, acts[i], a2) for _ in range(self.K)]))
        lam = float(os.environ.get("LP_PIKL", 0)); pr = getattr(self, "prior", None)
        if lam > 0 and pr is not None:     # piKL: reward + lam * log pi_ref(kind | context), pi_ref cloned from a reference player
            from arena3d.policy_prior import ctx as _ctx, kind_of_action
            rel = o["player_xy"] - o["boss_xy"]
            side = float(np.degrees((np.arctan2(rel[1], rel[0]) - o["boss_yaw"] + np.pi) % (2 * np.pi) - np.pi))
            c = (pr.ctx_of if hasattr(pr, "ctx_of") else _ctx)(dnow, side, o.get("boss_loco", False), o.get("boss_anim_t", 0.0))
            for i, a_ in enumerate(acts): vals[i] += lam * pr.logp(c, kind_of_action(a_, N_BUTTONS))
        co = getattr(self, "coach", None); hb = getattr(self.wm, "habit", None)
        f = None
        if (co is not None and co.rules) or hb is not None:
            rel = o["player_xy"] - o["boss_xy"]
            side = float(np.degrees((np.arctan2(rel[1], rel[0]) - o["boss_yaw"] + np.pi) % (2 * np.pi) - np.pi))
            cc = self.wm.cur; sl = None
            if cc is not None and cc.get("ta"):
                s_ = self.wm.strike_ta(cc["a"])
                if s_ is not None: sl = self.wm.strike_secs(cc)
            f = dict(d=dnow, move=co.names.get(o["boss_anim"], "?") if co is not None else "?", attacking=not o.get("boss_loco", False), strike=sl,
                     hp=o["player_hp"], stamina=o.get("stamina", 100.0), near_wall=float(np.linalg.norm(o["player_xy"])) > 11.0,
                     behind=abs(side) > 110, boss_hp=o["boss_hp"] / max(getattr(co, "bhp_max", 1500.0), 1.0) if co is not None else 1.0)
        mbv = list(vals)
        if hb is not None and os.environ.get("LP_HABIT_MODE", "resid") == "arb":   # H29 v1: arbitration (took over; negative)
            b_ = hb.beta()
            if b_ > 0:
                qv = hb.q(f, acts, N_BUTTONS)
                vals = [(1 - b_) * v_ + b_ * q_ for v_, q_ in zip(vals, qv)]
        elif hb is not None and hb.n >= int(os.environ.get("LP_HABIT_MIN", 1500)):
            # H29 v2: bounded residual. The habit only re-ranks: its advantage (value of an action kind minus the mean over
            # the candidates here) is added with a fixed small weight, so it can correct the planner but never replace it
            qv = hb.q(f, acts, N_BUTTONS); adv = qv - qv.mean(); kap = float(os.environ.get("LP_HABIT_W", 0.3))
            vals = [v_ + kap * a_ for v_, a_ in zip(vals, adv)]
        if co is not None and co.rules:        # H24: coach advice as a soft, trust-weighted prior on action kinds
            bb = co.bias(f, acts, N_BUTTONS)
            for i in range(len(acts)): vals[i] += bb[i]
        st = float(os.environ.get("LP_STICK", 0))
        if st > 0 and getattr(self, "last_a", None) is not None:     # intent persistence: keep moving the way I was
            for i, a_ in enumerate(acts):
                if a_ % N_BUTTONS in (NONE, GUARD) and a_ // N_BUTTONS == self.last_a // N_BUTTONS and a_ // N_BUTTONS in (3, 7): vals[i] += st
        ia = int(np.argmax(vals)); a = acts[ia]
        if hb is not None: hb.decision(f, a, float(mbv[ia]), N_BUTTONS)
        self.last_a = a
        if a % N_BUTTONS in (LIGHT, HEAVY) and int(os.environ.get("LP_MAXCHAIN", 0)) > 0: self._chain += 1
        if a % N_BUTTONS in (LIGHT, HEAVY): self._chain_bout = getattr(self, "_chain_bout", 0) + 1
        self.wm.note_dir(a)
        return a

    def act(self, env):
        o = obs_of(env)
        if not o["free"]: return 0
        if self.hold_n > 0:
            self.hold_n -= 1; return self.hold
        if env.t % DT: return 0
        acts = [NONE, 1 * N_BUTTONS, 5 * N_BUTTONS, 3 * N_BUTTONS, 7 * N_BUTTONS, LIGHT,
                1 * N_BUTTONS + ROLL, 3 * N_BUTTONS + ROLL, 5 * N_BUTTONS + ROLL, 7 * N_BUTTONS + ROLL,
                2 * N_BUTTONS + ROLL, 8 * N_BUTTONS + ROLL, GUARD, 5 * N_BUTTONS + GUARD]
        if REAL2: acts += [HEAVY, BACKSTEP]
        if env.flasks and env.hp < 60: acts.append(HEAL)
        a = self.decide(o, acts)
        if a % N_BUTTONS in (NONE, GUARD) and a != NONE: self.hold, self.hold_n = a, DT * 2 - 1
        return a
