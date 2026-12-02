"""Fairness probe for arena v2 bosses: a scripted player with oracle timing (the engine's strike_in = seconds until the
current swing becomes active). Rolls sideways 0.07-0.2 s before each strike, punishes with one light after a string,
keeps ~3 m otherwise, heals at range. If this cannot win, the boss is unfair, not the agent weak.
usage: ARENA_PROJECT=godot_arena2 python scripts/oracle_v2.py --boss 10 --fights 5 --seed 1"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from godot_env import GodotArena
ap = argparse.ArgumentParser(); ap.add_argument("--boss", type=int, default=10); ap.add_argument("--fights", type=int, default=5)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--port", type=int, default=13100); ap.add_argument("--lead", type=float, default=0.15)
a = ap.parse_args(); g = GodotArena(port=a.port, boss=a.boss); rng = np.random.default_rng(a.seed); res = []
INFO = g._rpc({"cmd": "info"}); ACT = INFO["active"]; MV = INFO["moves"]      # oracle: true active windows per clip
for k in range(a.fights):
    o = g.reset(1000 * a.seed + 500 + k); prev = None; side = 3
    while not o["done"]:
        d = float(np.linalg.norm(np.subtract(o["boss_xy"], o["player_xy"]))); si = o["strike_in"]; act = 0
        ring = any(abs(float(np.hypot(o["player_xy"][0] - r[0], o["player_xy"][1] - r[1])) - r[2]) < 1.2 for r in o["rings"])
        if o["free"]:
            if (0.03 < si <= a.lead + 0.05 and d < 6.5) or ring:
                side = 3 if rng.random() < 0.5 else 7; act = side * 6 + 1
            elif d < 2.8 and o["stamina"] > 20 and (si > 50 or (o["boss_move"] in MV and o["boss_anim_time"] > ACT[MV[o["boss_move"]]["anim"]][1] + 0.05)):
                # boss idle, or its swing's active frames are over (recovery): punish
                act = 1 * 6 + 2
            elif o["player_hp"] < 50 and o["flasks"] > 0 and d > 6 and si > 1.0:
                act = 4
            elif si < 50 and si > 0.4:
                act = 0
            else:
                act = (1 * 6 if d > 2.2 else 0)
        o = g.step(act, 3)
    res.append(dict(outcome=o["outcome"], dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3), hp=o["player_hp"]))
    print(json.dumps(res[-1]), flush=True)
g.close()
print("SUMMARY", a.boss, "wins", sum(r["outcome"] == "win" for r in res), "/", len(res), "dmg", round(float(np.mean([r["dmg"] for r in res])), 3))
