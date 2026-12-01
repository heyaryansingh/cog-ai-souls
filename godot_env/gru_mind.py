"""H15b: a recurrent world model as the boss-mind module of the planner (LP_GRU=path.pt, LP_GRU_K pseudo-counts).

Online filtering: every 0.1 s step the GRU reads the same features the fight traces log (boss move and its clock,
distance, my bearing in the boss's frame, my state and button, my HP, whether I was hit last step) and keeps a latent
state summarising the fight so far. Its head predicts the move the boss will choose when the current one ends. The
planner's imagined futures draw that next move from its transition counts plus LP_GRU_K pseudo-counts from this
prediction (first transition of each imagined future only; later ones fall back to the counts).
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from wm_next import Net                       # noqa: E402
from wm_neural import MOVES, ME               # noqa: E402

DIRS = {0: "", 1: "fwd", 2: "fwd-left", 3: "left", 4: "back-left", 5: "back", 6: "back-right", 7: "right", 8: "fwd-right"}
BTN = {0: "none", 1: "roll", 2: "light", 3: "guard", 4: "heal", 5: "heavy"}


class GRUMind:
    def __init__(self, path):
        ck = torch.load(path, weights_only=False)
        self.acts = ck["acts"]; self.net = Net(ck["d_in"]); self.net.load_state_dict(ck["state"]); self.net.eval()
        self.d_in = ck["d_in"]; self.reset()

    def reset(self):
        self.h = None; self.p = None; self.took_prev = 0.0

    def step(self, p, a, o):
        """p: raw observation before the step, a: godot action sent, o: raw observation after."""
        x = np.zeros(self.d_in, np.float32)
        m = p["boss_move"]; x[MOVES.index(m) if m in MOVES else 0] = 1
        me = p["player_state"]; x[len(MOVES) + (ME.index(me) if me in ME else 0)] = 1
        s = (DIRS[a // 6] + "+" if a // 6 else "") + BTN[a % 6] if p["free"] else "-"
        if s in self.acts: x[len(MOVES) + len(ME) + self.acts.index(s)] = 1
        bxy, pxy = np.array(p["boss_xy"]), np.array(p["player_xy"]); d = float(np.linalg.norm(bxy - pxy))
        rel = np.arctan2(*(pxy - bxy)[::-1]) - (np.pi / 2 - p["boss_yaw"])
        side = round(np.degrees((rel + np.pi) % (2 * np.pi) - np.pi))
        j = len(MOVES) + len(ME) + len(self.acts)
        x[j:j + 5] = [min(p["boss_anim_time"], 3) / 3, min(d, 12) / 12, side / 180.0, p["player_hp"] / 100, self.took_prev]
        self.took_prev = float(o["player_hp"] < p["player_hp"])
        with torch.no_grad():
            lo, self.h = self.net(torch.from_numpy(x)[None, None], self.h)
        self.p = torch.softmax(lo[0, 0], -1).numpy()

    def next_dist(self):
        return None if self.p is None else {MOVES[i]: float(v) for i, v in enumerate(self.p)}
