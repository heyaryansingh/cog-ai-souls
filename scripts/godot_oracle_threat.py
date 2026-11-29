"""Diagnostic: the learned planner with an *oracle* threat model (true active windows, a reach radius) in place of
its learned hit table; everything else (boss move/transition library, my body, damage tables) stays learned.
If this closes the gap to the scripted expert, the learned hit table is the bottleneck.
usage: python scripts/godot_oracle_threat.py SEED LOG [REACH]
"""
import json, sys
import numpy as np
import godot_env.agent as A
from arena3d.learned_planner import WorldModel, LearnedPlanner
from godot_env import GodotArena
from godot_env.script_bot import ACTIVE, SPEED

ACTIVE = dict(ACTIVE, leap=(0.578, 0.778))     # boss v3
seed, log = int(sys.argv[1]), sys.argv[2]; REACH = float(sys.argv[3]) if len(sys.argv) > 3 else 3.2
NAME = {}


class OracleWM(WorldModel):
    def p_hit(self, a, tau, rel):
        if not NAME: NAME.update({v: k for k, v in A.MOVE_IDS.items()})
        m = NAME.get(a)
        if m not in ACTIVE: return 0.0
        t = tau * self.dt / 30.0 * SPEED[m]
        a0, a1 = ACTIVE[m]
        return 0.9 if (a0 - 0.03 <= t <= a1 + 0.03 and float(np.hypot(*rel)) < REACH) else 0.0


wm = OracleWM(seed=seed, dt=A.DT); pl = LearnedPlanner(wm, seed=seed, K=8, H=45)
g = GodotArena(port=12100 + seed, seed=seed, boss=3); rng = np.random.default_rng(seed)
with open(log, "a") as f:
    for k in range(33):
        r = A.fight(g, wm, pl, 1000 * seed + k, scout=k < 3, rng=rng); r["reach"] = REACH
        f.write(json.dumps(r) + "\n"); f.flush()
g.close()
