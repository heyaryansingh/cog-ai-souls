"""Record the boss's visible pose stream (bones, blade, root) with the true move labels, for building and scoring
a label-free move recogniser offline. usage: python scripts/godot_record_poses.py OUT.npz FIGHTS SEED"""
import sys, pickle
import numpy as np
from godot_env import GodotArena
from godot_env.script_bot import act
out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); blend = int(sys.argv[4]) if len(sys.argv) > 4 else 0
g = GodotArena(port=12200 + seed + 10 * blend, seed=seed, boss=int(sys.argv[5]) if len(sys.argv) > 5 else 3, blend=blend); rows = []
for k in range(n):
    o = g.reset(1000 * seed + k); mem = {}
    while not o["done"] and o["t"] < 7000:
        rows.append(dict(f=k, t=o["t"], bones=np.array(o["boss_bones"]), blade=np.array(o["blade"]), bxy=np.array(o["boss_xy"]),
                         byaw=o["boss_yaw"], pxy=np.array(o["player_xy"]), move=o["boss_move"], at=o["boss_anim_time"], serial=o["boss_serial"]))
        o = g.step(act(o, mem, 0.12, 2.2, False), 1)
pickle.dump(rows, open(out, "wb")); g.close(); print(len(rows))
