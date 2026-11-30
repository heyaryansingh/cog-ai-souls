"""Is each boss move dodgeable? Replay the same fight (deterministic reset) up to the onset of the boss's Nth attack,
then roll at onset+k frames (k = 0..K) in a given direction, and check whether the player is hit before the move ends.
usage: python scripts/dodge_oracle.py --boss 5 --seed 900 --n 8
"""
import argparse, json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from godot_env import GodotArena

ATK = ("slice", "chop", "spin", "stab", "leap", "whirl")


def base_policy(o):
    d = np.linalg.norm(np.array(o["boss_xy"]) - np.array(o["player_xy"]))
    return 6 if d > 2.0 else 0


def run_to(g, seed, nth):
    """Play the base policy until the nth attack onset; return the step index of that onset and the move."""
    o = g.reset(seed); seen = 0; last = None; step = 0
    while not o["done"] and step < 3000:
        mv = o["boss_move"]
        if mv in ATK and (mv != last or o["boss_anim_time"] < 0.05 and last == mv and prev_t > 0.2):
            if seen == nth: return step, mv
            seen += 1
        prev_t = o["boss_anim_time"]; last = mv
        o = g.step(base_policy(o), 1); step += 1
    return None, None


def trial(g, seed, onset, k, a_roll):
    o = g.reset(seed); step = 0; hp0 = None; serial = None
    while not o["done"]:
        if step == onset: hp0 = o["player_hp"]; serial = o["boss_serial"]
        after = int(os.environ.get("DO_AFTER", 0))      # what to do after the roll: 0 stand, 30 walk back, 31 keep rolling back
        a = a_roll if step == onset + k else ((after if step > onset + k else 0) if step > onset else base_policy(o))
        o = g.step(a, 1); step += 1
        if hp0 is not None:
            if o["player_hp"] < hp0 - 0.5: return "hit"
            if o["boss_serial"] != serial or o["boss_move"] not in ATK or step > onset + 120: return "safe"
    return "safe" if o["outcome"] != "death" else "hit"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--boss", type=int, default=5); ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--port", type=int, default=15100); ap.add_argument("--K", type=int, default=36)
    a = ap.parse_args()
    g = GodotArena(port=a.port, seed=1, boss=a.boss); out = []
    for i in range(a.n):
        seed = a.seed + i
        onset, mv = run_to(g, seed, 0)
        if onset is None: continue
        base = trial(g, seed, onset, 10 ** 6, 0)
        res = {}
        for name, act in (("back", 5 * 6 + 1), ("side", 3 * 6 + 1)):
            res[name] = "".join("." if trial(g, seed, onset, k, act) == "safe" else "x" for k in range(0, a.K, 2))
        r = dict(seed=seed, move=mv, stand=base, **res); out.append(r); print(json.dumps(r), flush=True)
    g.close()
