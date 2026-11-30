"""A cloned style prior for piKL-style planning (reviewer note 3, Nov 29).

pi_ref(kind | context) is a smoothed table fitted on a reference player's traces (a human, or the scripted expert as a
stand-in). The planner adds lam * log pi_ref(kind(a) | ctx) to each action's imagined value, i.e. it maximises reward
minus a KL penalty toward the reference player (Jacob et al. 2022, piKL), instead of hand-written style rules.

Contexts use only what any player sees and that transfers across bosses: distance band, bearing band relative to the
boss's facing, and whether the boss is moving about / winding up / late in an attack. No move names.
"""
import json, glob
import numpy as np

KINDS = ["idle", "fwd", "back", "lateral", "roll", "attack", "guard", "heal"]
LOCO = ("idle", "walk", "strafe", "stunned")
D_EDGES = (1.5, 2.5, 3.5, 5.0)


def kind_of_label(act):
    if act.endswith("roll"): return "roll"
    if act.endswith(("light", "heavy")): return "attack"
    if act.endswith("guard"): return "guard"
    if act.endswith("heal"): return "heal"
    if act == "none": return "idle"
    d = act.split("+")[0]
    return {"fwd": "fwd", "back": "back"}.get(d, "lateral")


def kind_of_action(a, n_buttons=6):
    d, b = a // n_buttons, a % n_buttons
    if b == 1: return "roll"
    if b in (2, 5): return "attack"
    if b == 3: return "guard"
    if b == 4: return "heal"
    return "idle" if d == 0 else ("fwd" if d == 1 else "back" if d == 5 else "lateral")


def ctx(d, side_deg, boss_loco, boss_t):
    db = int(np.searchsorted(D_EDGES, d))
    sb = 0 if abs(side_deg) < 45 else (1 if abs(side_deg) < 135 else 2)
    bs = 0 if boss_loco else (1 if boss_t < 0.5 else 2)
    return (db, sb, bs)


class StylePrior:
    def __init__(self, alpha=1.0):
        self.alpha = alpha; self.n = {}; self.nd = {}; self.n0 = np.zeros(len(KINDS))

    def fit_rows(self, rows):
        for r in rows:
            if r.get("summary") or not r.get("free") or r.get("act", "-") == "-": continue
            c = ctx(r["d"], r["side"], r["boss"] in LOCO, r["boss_t"]); k = KINDS.index(kind_of_label(r["act"]))
            self.n.setdefault(c, np.zeros(len(KINDS)))[k] += 1
            self.nd.setdefault(c[0], np.zeros(len(KINDS)))[k] += 1
            self.n0[k] += 1
        return self

    def fit(self, tag):
        rows = []
        for fn in sorted(glob.glob(f"results/hl/{tag}_s[0-9].trace.jsonl")):
            rows += [json.loads(l) for l in open(fn)]
        return self.fit_rows(rows)

    def probs(self, c):
        # hierarchical smoothing: context counts, backed off to the distance band, backed off to the marginal
        p0 = (self.n0 + 1) / (self.n0.sum() + len(KINDS))
        nd = self.nd.get(c[0], np.zeros(len(KINDS))); pd = (nd + 5 * p0) / (nd.sum() + 5)
        nc = self.n.get(c, np.zeros(len(KINDS))); return (nc + 5 * self.alpha * pd) / (nc.sum() + 5 * self.alpha)

    def logp(self, c, kind):
        # floored so the prior nudges rather than forbids (a near-deterministic reference would otherwise veto actions)
        return float(np.log(max(self.probs(c)[KINDS.index(kind)], float(__import__("os").environ.get("LP_PIKL_FLOOR", 0.02)))))


# ---- a style prior cloned from real players in Elden Ring footage (scripts/footage_player.py annotations) --------------
# Footage gives, every 0.2 s, the player's state, a coarse distance (close / mid / far, in body lengths) and the boss's
# phase (moving / wind-up / strike-or-recovery), plus the frames where rolls, attacks and heals start. Movement kinds are
# counted from free frames; presses from start events (halved, since our decisions come every 0.1 s, not 0.2 s).
FOOT_MOVE = {"idle": "idle", "guard": "guard", "walk_toward": "fwd", "run": "fwd", "walk_away": "back", "circle": "lateral"}
FOOT_BOSS = {"idle_or_walking": 0, "windup": 1, "strike": 2, "recovery": 2}
FOOT_DIST = {"close": 0, "mid": 1, "far": 2}


def foot_ctx(d, side_deg, boss_loco, boss_t, close=3.5, far=8.0):
    return (0 if d < close else 2 if d > far else 1, 0 if boss_loco else (1 if boss_t < 0.5 else 2))


class FootagePrior(StylePrior):
    def fit_dirs(self, dirs):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
        from footage_player import load_frames
        for out in dirs:
            F, E = load_frames(out)
            def cx(f): return (FOOT_DIST.get(f.get("dist")), FOOT_BOSS.get(f.get("boss")))
            for t, f in F.items():
                c = cx(f); k = FOOT_MOVE.get(f.get("player"))
                if None in c or k is None: continue
                self._add(c, k, 2.0)          # one 0.2 s frame = two 0.1 s decision rows
            for t, typ in E:
                kind = {"roll_start": "roll", "attack_start": "attack", "heal_start": "heal"}.get(typ)
                f = F.get(t)
                if kind is None or f is None or None in cx(f): continue
                self._add(cx(f), kind, 1.0)
        return self

    def _add(self, c, k, w):
        i = KINDS.index(k)
        self.n.setdefault(c, np.zeros(len(KINDS)))[i] += w
        self.nd.setdefault(c[0], np.zeros(len(KINDS)))[i] += w
        self.n0[i] += w

    def ctx_of(self, d, side_deg, boss_loco, boss_t):
        return foot_ctx(d, side_deg, boss_loco, boss_t)
