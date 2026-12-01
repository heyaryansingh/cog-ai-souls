"""Hit-coverage probe for arena v2: the boss does each move at a standing player placed at distance d and bearing ang
(degrees from the boss's facing); records whether it hits and the closest blade-to-body distance in the active window.
Finds 'safe pockets' (e.g. point-blank immunity) that no real souls boss has.
usage: ARENA_PROJECT=godot_arena2 python scripts/hit_probe.py --boss 9 --out results/probe/b9.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from godot_env import GodotArena

ap = argparse.ArgumentParser(); ap.add_argument("--boss", type=int, default=9); ap.add_argument("--out", default="results/probe/b9.json")
ap.add_argument("--port", type=int, default=11090); ap.add_argument("--moves", default="slice,chop,spin,stab,leap,whirl,stomp")
a = ap.parse_args()
g = GodotArena(port=a.port, boss=a.boss)
R = []
for m in a.moves.split(","):
    for d in [0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        for ang in [0, 30, 60, 90, 135, 180, -90, -45]:
            r = g._rpc({"cmd": "probe", "move": m, "d": d, "ang": ang, "seed": 1}); r.update(move=m, d=d, ang=ang); R.append(r)
    row = {d: "".join("X" if r["hit"] else "." for r in R if r["move"] == m and r["d"] == d) for d in sorted({r["d"] for r in R})}
    print(m, " ".join(f"{d}:{v}" for d, v in row.items()), flush=True)
g.close(); os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(R, open(a.out, "w"))
