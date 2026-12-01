"""H11: theory of mind across bosses: "which kind of opponent is this?" (Bayesian policy reuse over boss models).

A player who has fought other bosses does not start from zero: within a few swings they recognise "this one is like
that one" and borrow what they know, while staying ready to be wrong. Here each previously trained world model is a
hypothesis j about the boss's mind (its move-transition policy given what I do, and when/where its swings land).

Inference: the posterior over hypotheses is updated online from two event streams, each scored under every library
model:
  * the boss's choice of next move given (previous move, distance band, my action class)  -> log p_j(a | ctx)
  * whether I was hit on a vulnerable frame at (move, time, distance, bearing)            -> Bernoulli(p_hit_j)
Hit frames are strongly correlated, so their log-likelihood is tempered (x LP_TOM_HT, default 0.05). A floor mixes in
an "unknown boss" hypothesis (uniform choice / 5% hit rate) so the posterior can say "none of these".

Use: the planner's hit table becomes (own hits + k * prior hits) / (own frames + k), and the next-move sampler adds
k_T pseudo-counts from the posterior predictive. With LP_TOM_TS=1 the prior is a Thompson draw of one hypothesis per
refresh (posterior sampling) instead of the posterior mixture. Own data overrides the prior as counts accumulate.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import learned_planner as LP


def _remap(wm, names_from, ids_to):
    """Re-key a loaded model's anim ids into the shared id space ids_to (name -> id), adding unseen names."""
    inv = {i: n for n, i in names_from.items()}

    def m(i):
        if i == 200 or i not in inv: return i
        n = inv[i]
        if n not in ids_to: ids_to[n] = len(ids_to)
        return ids_to[n]
    wm.hn = {m(a): v for a, v in wm.hn.items()}
    wm.hh = {m(a): v for a, v in wm.hh.items()}
    wm.dmg = {m(a): v for a, v in wm.dmg.items()}
    wm.trans = {(m(k[0]),) + tuple(k[1:]): {m(a): n for a, n in v.items()} for k, v in wm.trans.items()}
    wm.lib = {m(a): v for a, v in wm.lib.items()}
    return wm


class BossToM:
    def __init__(self, paths, move_ids, seed=0):
        self.names, self.models = [], []
        for p in paths:
            wm = pickle.load(open(p, "rb"))
            _remap(wm, getattr(wm, "move_ids", {}), move_ids)
            os.environ.setdefault("LP_POOL", "0")
            wm.refresh()
            self.models.append(wm); self.names.append(os.path.basename(p).replace(".pkl", ""))
        J = len(self.models)
        self.ll = np.zeros(J + 1)                     # last entry: "unknown boss"
        self.ht = float(os.environ.get("LP_TOM_HT", 0.05))
        self.k = float(os.environ.get("LP_TOM_K", 3.0))        # pseudo-frames per hit-table cell
        self.kt = float(os.environ.get("LP_TOM_KT", 5.0))      # pseudo-counts per next-move context
        self.ts = os.environ.get("LP_TOM_TS", "0") == "1"
        # H11b: temper the move-choice evidence too (consecutive choices are not independent evidence about "which
        # boss"), and let the borrowed prior fade with own experience (half-life in fights; 0 = never fades)
        self.tt = float(os.environ.get("LP_TOM_TT", 1.0))
        self.half = float(os.environ.get("LP_TOM_HALF", 0)); self.k0, self.kt0, self.nf = self.k, self.kt, 0
        self.rng = np.random.default_rng(seed)
        self.n_trans = 0; self.n_hit = 0; self.draw = None
        self.hist = []

    # -- posterior ------------------------------------------------------------------------------------------
    def w(self):
        z = self.ll - self.ll.max(); p = np.exp(z); return p / p.sum()

    def _p_next(self, wm, ctx, a):
        c = dict(wm.trans.get(ctx, {}))
        for k, v in wm.trans.items():            # same back-off as the planner: pool over my action
            if k[:2] == ctx[:2] and k != ctx:
                for b, n in v.items(): c[b] = c.get(b, 0) + 0.3 * n
        tot = sum(c.values())
        nA = max(8, len(c) + 1)
        return (c.get(a, 0) + 0.5) / (tot + 0.5 * nA)

    def obs_trans(self, ctx, a):
        for j, wm in enumerate(self.models): self.ll[j] += self.tt * np.log(self._p_next(wm, ctx, a))
        self.ll[-1] += self.tt * np.log(1.0 / 8)
        self.n_trans += 1

    def obs_hit(self, a, ti, di, ai, hit):
        for j, wm in enumerate(self.models):
            t = wm.tab.get(a)
            p = 0.05 if t is None else float(np.clip(t[ti, di, ai], 0.01, 0.99))
            self.ll[j] += self.ht * np.log(p if hit else 1 - p)
        self.ll[-1] += self.ht * np.log(0.05 if hit else 0.95)
        self.n_hit += 1

    def end_fight(self):
        self.hist.append(dict(zip(self.names + ["unknown"], np.round(self.w(), 3).tolist())))
        self.nf += 1
        if self.half > 0:
            f = 0.5 ** (self.nf / self.half); self.k, self.kt = self.k0 * f, self.kt0 * f

    # -- prior for the planner ---------------------------------------------------------------------------------
    def refresh_draw(self):
        w = self.w()
        self.draw = int(self.rng.choice(len(w), p=w)) if self.ts else None

    def _weights(self):
        w = self.w()
        if self.draw is not None:
            w = np.zeros_like(w); w[self.draw] = 1.0
        return w

    def prior_tab(self, a):
        w = self._weights(); acc = None; ws = 0.0
        for j, wm in enumerate(self.models):
            t = wm.tab.get(a)
            if t is None or w[j] < 1e-4: continue
            acc = w[j] * t if acc is None else acc + w[j] * t; ws += w[j]
        if acc is None: return None
        u = w[-1] + (1 - ws - w[-1])                  # unknown + models without this move: flat 5%
        return acc + u * 0.05

    def prior_next(self, ctx):
        """Posterior-predictive pseudo-counts over the next move in this context (kt in total)."""
        w = self._weights(); out = {}
        for j, wm in enumerate(self.models):
            if w[j] < 1e-4: continue
            c = dict(wm.trans.get(ctx, {}))
            for k, v in wm.trans.items():
                if k[:2] == ctx[:2] and k != ctx:
                    for b, n in v.items(): c[b] = c.get(b, 0) + 0.3 * n
            tot = sum(c.values())
            if tot <= 0: continue
            for b, n in c.items(): out[b] = out.get(b, 0.0) + self.kt * w[j] * n / tot
        return out

    def known_moves(self):
        s = set()
        for wm in self.models: s |= set(wm.tab)
        return s
