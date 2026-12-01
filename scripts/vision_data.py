"""Vision dataset from the arena: the agent fights in rendered mode; every step saves the frame (320x180) with labels:
boss move, time into the move, distance, my bearing in the boss's frame, player state, projected boss / player / weapon
boxes, and threat = "I get hit within the next 0.3 s".
usage: python scripts/vision_data.py --model M --boss 6 --seed 1 --fights 4 --out data/vision/b6_s1 --port 21000"""
import argparse, json, os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import godot_env.agent as A
from arena3d.learned_planner import LearnedPlanner
from godot_env import GodotArena

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--boss", type=int, default=6); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--fights", type=int, default=4); ap.add_argument("--k0", type=int, default=700); ap.add_argument("--out")
ap.add_argument("--port", type=int, default=21000); ap.add_argument("--every", type=int, default=1); ap.add_argument("--max", type=int, default=2400)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
wm = pickle.load(open(a.model, "rb")); A.MOVE_IDS.update(getattr(wm, "move_ids", {}))
pl = LearnedPlanner(wm, seed=a.seed, K=8, H=45)
g = GodotArena(port=a.port, seed=a.seed, boss=a.boss, render=True)
rows = []
for k in range(a.k0, a.k0 + a.fights):
    o = g.reset(1000 * a.seed + k); oo = A.convert(o); pl.o_prev = None; wm.cur = None; wm._press = None; wm.refresh()
    pl.bhp, pl.dmg_t = oo["boss_hp"], 0; st = 0; fr = []; tk = {}
    while not o["done"] and st < a.max:
        if st % a.every == 0:
            path = os.path.abspath(os.path.join(a.out, f"f{k}_{st:05d}.png")); box = g.shot(path)  # abspath: Godot runs in godot_arena/
            bxy, pxy = np.array(o["boss_xy"]), np.array(o["player_xy"]); d = float(np.linalg.norm(bxy - pxy))
            rel = np.arctan2(*(pxy - bxy)[::-1]) - (np.pi / 2 - o["boss_yaw"])
            fr.append(dict(img=os.path.basename(path), fight=k, step=st, boss=o["boss_move"], boss_t=round(o["boss_anim_time"], 3),
                           d=round(d, 3), side=int(round(np.degrees((rel + np.pi) % (2 * np.pi) - np.pi))), me=o["player_state"],
                           hp=o["player_hp"], **box))
        act = pl.decide(oo, A.acts_for(oo)) if oo["free"] else A.NONE
        wm.note_dir(act); hp0 = o["player_hp"]
        o = g.step(A.to_godot(act), A.DT); st += 1
        oo = A.convert(o); wm.observe(oo, pl.o_prev); pl.o_prev = oo
        tk[st - 1] = float(o["player_hp"] < hp0)     # every step, not only captured ones (threat needs all)
        if fr and fr[-1]["step"] == st - 1: fr[-1]["took"] = tk[st - 1]
    for r in fr:      # bone extents miss the (large) head mesh: grow boxes (checked by eye on rendered frames)
        for kk in ("boss_box", "player_box"):
            if r.get(kk):
                x0, y0, x1, y1 = r[kk]; w, h = x1 - x0, y1 - y0
                r[kk] = [max(0, x0 - 0.2 * w), max(0, y0 - 0.75 * h), min(320, x1 + 0.2 * w), min(180, y1 + 0.05 * h)]
    for r in fr: r["threat"] = float(any(tk.get(r["step"] + j, 0) for j in (0, 1, 2)))   # hit during the next 0.3 s
    with open(os.path.join(a.out, "labels.jsonl"), "a") as f:     # appended per fight (restart-safe)
        for r in fr: f.write(json.dumps(r) + "\n")
    print(k, o["outcome"], len(fr), flush=True)
g.close() if hasattr(g, "close") else None
