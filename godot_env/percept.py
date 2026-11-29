"""Honest perception for the Godot arena: name the boss's attacks from its visible pose, without move labels.

What the agent sees each step is the boss's skeleton (6 bones) and weapon segment, plus Gaussian noise (a pose
estimator's error). An attack's onset is taken from the moment the boss leaves locomotion (the game's state change;
a later step replaces it with a motion cue). From onset, the pose trajectory in the boss's own frame is compared
with remembered exemplars (nearest neighbour over the frames seen so far); attacks are grouped into moves by online
clustering (a new move is opened when nothing remembered is close: a Chinese-restaurant-style "new table").
Until MIN_STEPS steps are seen the move is reported as 'attack?' (the agent knows *that* it is attacking, not
*which*). The animation clock reported is the time since onset, not the game's clip time.
"""
from __future__ import annotations
import numpy as np

LOCO = {"idle", "walk", "strafe", "run", "stunned", "recover", ""}


def pose_feat(o, rng=None, sigma=0.0):
    c, s = np.cos(-o["boss_yaw"]), np.sin(-o["boss_yaw"])
    P = np.vstack([np.array(o["boss_bones"], float), np.array(o["blade"], float)])
    if sigma > 0 and rng is not None: P = P + rng.normal(0, sigma, P.shape)
    P[:, 0] -= o["boss_xy"][0]; P[:, 2] -= o["boss_xy"][1]
    x = c * P[:, 0] + s * P[:, 2]; z = -s * P[:, 0] + c * P[:, 2]
    return np.stack([x, P[:, 1], z], 1).ravel()


class Recogniser:
    def __init__(self, sigma=0.05, min_steps=3, cmp_steps=5, thr=None, seed=0, vel=True, close_steps=15):
        self.close_steps = close_steps
        self.sigma, self.min_steps, self.cmp_steps, self.vel = sigma, min_steps, cmp_steps, vel
        self.thr = thr if thr is not None else 4 * sigma ** 2 + 0.005      # mean sq. distance that opens a new move
        self.ex = []                 # (F (T, D), cluster)
        self.n_clusters = 0
        self.rng = np.random.default_rng(seed)
        self.buf = None; self.serial = None; self.t0 = 0; self.label = None; self.truth = []   # truth: for scoring only

    def _key(self, F, n=None):
        """What is compared: the motion (frame-to-frame change), which does not depend on the pose the cross-fade
        started from, or the raw pose."""
        F = F[:(n or self.cmp_steps) + 1]
        return np.diff(F, axis=0) if self.vel else F

    def _nearest(self, F, n=None):
        q = self._key(F, n); k = len(q); best = (np.inf, None)
        if k == 0: return best
        C = [(E, c) for E, c in self.ex if len(E) >= k]
        if not C: return best
        d = ((np.stack([E[:k] for E, _ in C]) - q) ** 2).mean(axis=(1, 2)); i = int(np.argmin(d))
        return float(d[i]), C[i][1]

    def _close(self):
        if self.buf is None or len(self.buf) < self.min_steps: return
        F = np.array(self.buf); d, c = self._nearest(F, self.close_steps)    # filing: compare whole movements
        if c is None or d > self.thr: c = self.n_clusters; self.n_clusters += 1
        self.ex.append((self._key(F, self.close_steps), c))
        mine = [i for i, (_, cc) in enumerate(self.ex) if cc == c]      # keep at most 40 per move, so a move is never forgotten
        if len(mine) > 40: self.ex.pop(mine[0])
        if self._true is not None: self.truth.append((self._true, c))

    def observe(self, o):
        """Returns (move name, time since onset in s) as the agent may know them."""
        attacking = o["boss_move"] not in LOCO
        if not attacking:
            self._close(); self.buf = None; self.serial = None
            return o["boss_move"], float(o.get("boss_t", 0)) / 30.0
        if self.buf is None or o["boss_serial"] != self.serial:      # a new attack began (strings chain moves)
            self._close(); self.buf = []; self.serial = o["boss_serial"]; self.t0 = o["t"]; self._true = o["boss_move"]
        self.buf.append(pose_feat(o, self.rng, self.sigma))
        if len(self.buf) < self.min_steps: return "attack?", (o["t"] - self.t0) / 30.0
        d, c = self._nearest(np.array(self.buf))
        name = f"m{c}" if (c is not None and d <= self.thr) else "attack?"
        return name, (o["t"] - self.t0) / 30.0

    def purity(self):
        """Fraction of closed attacks whose cluster's majority true move matches theirs (scoring only)."""
        from collections import Counter, defaultdict
        by = defaultdict(Counter)
        for t, c in self.truth: by[c][t] += 1
        n = sum(sum(v.values()) for v in by.values())
        return (sum(v.most_common(1)[0][1] for v in by.values()) / n if n else 0.0), len(by)
