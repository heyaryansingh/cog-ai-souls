"""H29: a second, model-free system next to the model-based planner, with arbitration by reliability (LP_HABIT=1).

Why (Aryan, Dec 1: "the model should be more intelligent. minor changes in the boss's moveset shouldn't mean it gets
no damage or wins ... change the model and learning architecture"). The planner's choices come from a hand-weighted
value (damage dealt - risk x damage taken, minus costs) computed by imagining with learned tables. When the tables
are wrong (a changed boss) or the weights fit badly (a harder boss), it slides to an extreme: standing in a swing
that it believes misses, or turtling behind its guard (H26/H27: zero attacks). It never learns from what its choices
actually earned.

Cognitive model: dual systems (Daw, Niv & Dayan 2005). A habit system learns action values directly from outcomes
(TD / SARSA), over features that do not name the boss's moves (distance band, how soon a swing lands by my own
estimate, HP, stamina), so it transfers across bosses and moveset changes. The planner keeps imagining. Each system's
recent prediction error sets its weight: when the model's predictions stop matching what happens, the habit takes
over, and vice versa.
"""
from __future__ import annotations

import os
import numpy as np

KINDS = ["roll_away", "roll_side", "roll_toward", "attack", "heavy", "guard", "heal", "idle", "approach", "back_off", "strafe"]
DB = [1.5, 2.5, 3.5, 5.0, 8.0]


def kind_of(a, nb=5):
    d, b = a // nb, a % nb
    if b == 1: return "roll_toward" if d in (1, 2, 8) else ("roll_away" if d in (5, 4, 6, 0) else "roll_side")
    if b == 2: return "attack"
    if b == 3: return "guard"
    if b == 4: return "heal"
    return "idle" if d == 0 else ("approach" if d == 1 else "back_off" if d == 5 else "strafe")


class Habit:
    def __init__(self, seed=0):
        self.nd, self.nph, self.nk = len(DB) + 1, 5, len(KINDS)
        self.nf = self.nd * self.nph * self.nk + 2 * self.nk + 2 * self.nk + self.nk
        self.w = np.zeros(self.nf); self.n = 0
        self.alpha = float(os.environ.get("LP_HABIT_LR", 0.05)); self.gamma = 0.97; self.lam = 0.8
        self.e_mb, self.e_mf = 400.0, 400.0          # running mean squared prediction errors (start equal)
        self.reset()

    def reset(self):
        self.prev = None; self.racc = 0.0; self.k = 0; self.z = np.zeros(self.nf); self.pend = []

    def phase(self, f):
        if not f["attacking"]: return 0
        s = f["strike"]
        if s is None or s <= 0: return 4
        return 1 if s > 0.6 else 2 if s > 0.3 else 3

    def x(self, f, kind):
        v = np.zeros(self.nf); k = KINDS.index(kind)
        db = int(np.searchsorted(DB, f["d"])); ph = self.phase(f)
        v[(db * self.nph + ph) * self.nk + k] = 1.0
        o = self.nd * self.nph * self.nk
        v[o + int(f["hp"] < 40) * self.nk + k] = 1.0; o += 2 * self.nk
        v[o + int(f["stamina"] < 25) * self.nk + k] = 1.0; o += 2 * self.nk
        v[o + k] = 1.0
        return v

    def q(self, f, acts, nb=5):
        return np.array([float(self.x(f, kind_of(a, nb)) @ self.w) for a in acts])

    def beta(self):
        """Weight of the habit: high when the planner's predictions have been worse than the habit's (and the habit
        has learned something)."""
        if self.n < 300: return 0.0
        b = self.e_mb / (self.e_mb + self.e_mf)
        return float(np.clip(b, 0.05, float(os.environ.get("LP_HABIT_MAX", 0.8))))

    # ---- learning ------------------------------------------------------------------------------------------
    def reward(self, r):
        """Per 0.1 s step: damage dealt - risk x damage taken (HP points, the planner's own units)."""
        self.racc += (self.gamma ** self.k) * r; self.k += 1
        for p in self.pend: p[1] += r; p[2] += 1
        done = [p for p in self.pend if p[2] >= 15]           # the planner predicts ~1.5 s ahead
        for p in done:
            self.e_mb = 0.98 * self.e_mb + 0.02 * (p[0] - p[1]) ** 2
            q = self.__dict__.setdefault("err_kind", {}).setdefault(p[3], [0, 0.0, 0.0]); q[0] += 1; q[1] += p[0] - p[1]; q[2] += (p[0] - p[1]) ** 2
        self.pend = [p for p in self.pend if p[2] < 15]

    def decision(self, f, a, mb_val, nb=5):
        """At each decision: TD(lambda) update of the previous decision's value with the reward since, then start a
        new one. mb_val = the planner's imagined value of the chosen action (to score its prediction error)."""
        x = self.x(f, kind_of(a, nb)); qn = float(x @ self.w)
        if self.prev is not None:
            xp, qp = self.prev
            td = self.racc + (self.gamma ** self.k) * qn - qp
            self.z = (self.gamma ** self.k) * self.lam * self.z + xp
            self.w += self.alpha * td * self.z; self.n += 1
            self.e_mf = 0.98 * self.e_mf + 0.02 * td * td
        self.prev = (x, qn); self.racc = 0.0; self.k = 0
        self.pend.append([mb_val, 0.0, 0, kind_of(a, nb)])

    def end(self):
        if self.prev is not None:
            xp, qp = self.prev; td = self.racc - qp
            self.z = self.lam * self.z + xp; self.w += self.alpha * td * self.z; self.n += 1
        self.reset()
