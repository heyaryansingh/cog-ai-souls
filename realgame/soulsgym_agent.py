"""Drive SoulsGym's Dark Souls III Iudex Gundyr env with the learned-model planner (arena3d/learned_planner.py).

The planner sees what SoulsGym's memory interface gives at each 0.1 s step (the game is paused between steps):
player and boss pose, HP, the boss's animation and the time since it started, the player's animation. It
learns everything about Iudex online (animation library, transitions, hit table, own body) and never sees a
simulator. Actions are SoulsGym's 20 (8 walk, 8 roll directions, light, heavy, parry, nothing); with lock-on
the directions are relative to the boss, which matches the planner's boss-relative action encoding.

usage (Windows, Dark Souls III running offline, loaded at the Cemetery of Ash, SoulsGym key bindings set):
    python -m realgame.soulsgym_agent --scout 600 --episodes 50 --log results/iudex_run.jsonl
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np

from arena3d.learned_planner import WorldModel, LearnedPlanner
from arena3d.env import NONE, ROLL, LIGHT, HEAVY, BACKSTEP, N_BUTTONS

DT_FRAMES = 3     # one SoulsGym step = 0.1 s = 3 frames at 30 fps
# our boss-relative direction index (1 = toward the boss, counter-clockwise in 45 degree steps) -> SoulsGym walk id
DIR2SG = {1: 0, 2: 7, 3: 6, 4: 5, 5: 4, 6: 3, 7: 2, 8: 1}


def to_sg(a):
    d, b = divmod(int(a), N_BUTTONS)
    if b == ROLL: return 8 + DIR2SG[d or 5]
    if b == LIGHT: return 16
    if b == HEAVY: return 17
    if d: return DIR2SG[d]
    return 19


def player_act(name):
    """Map a DS3 player animation name to the planner's action classes (and whether the player is staggered)."""
    if name.startswith("Rolling"): return ROLL
    if name.startswith("BackStep"): return BACKSTEP
    if name.startswith("AttackRightLight"): return LIGHT
    if name.startswith("AttackRightHeavy"): return HEAVY
    return NONE


class Adapter:
    def __init__(self, env):
        self.env = env; self.t = 0; self.prev_name = None; self.act_t = 0

    def obs(self, o, info):
        gs = self.env._game_state
        name = gs.player_animation if isinstance(gs.player_animation, str) else str(gs.player_animation)
        self.act_t = self.act_t + DT_FRAMES if name == self.prev_name else int(float(o["player_animation_duration"][0]) * 30)
        self.prev_name = name
        mask = info.get("action_mask")
        return dict(player_xy=np.array(o["player_pose"][:2], float), boss_xy=np.array(o["boss_pose"][:2], float),
                    boss_yaw=float(o["boss_pose"][3]), boss_anim=int(o["boss_animation"]),
                    boss_anim_t=float(o["boss_animation_duration"][0]), player_hp=float(o["player_hp"][0]),
                    boss_hp=float(o["boss_hp"][0]), player_act=player_act(name), player_act_t=self.act_t,
                    free=bool(mask is None or mask.sum() > 1), stamina=float(o["player_sp"][0]), flasks=0,
                    t=self.t, phase=int(o["phase"]) == 2, player_anim_name=name)


ACTS = [NONE, 1 * N_BUTTONS, 5 * N_BUTTONS, 3 * N_BUTTONS, 7 * N_BUTTONS, LIGHT, HEAVY,
        1 * N_BUTTONS + ROLL, 3 * N_BUTTONS + ROLL, 5 * N_BUTTONS + ROLL, 7 * N_BUTTONS + ROLL,
        2 * N_BUTTONS + ROLL, 8 * N_BUTTONS + ROLL, 4 * N_BUTTONS + ROLL, 6 * N_BUTTONS + ROLL]


def run(args):
    import gymnasium
    import soulsgym  # noqa: F401  registers the envs
    env = gymnasium.make("SoulsGymIudex-v0", game_speed=args.speed)
    play(env, env.unwrapped, args)


def play(env, raw, args):
    """env: reset() -> (obs, info), step(sg_action) -> (obs, r, term, trunc, info); raw exposes _game_state."""
    wm = pickle.load(open(args.model, "rb")) if args.model and args.resume else WorldModel(seed=0, dt=DT_FRAMES)
    pl = LearnedPlanner(wm, seed=0, K=args.K, H=args.H)
    ad = Adapter(raw); rng = np.random.default_rng(0)
    log = open(args.log, "a")
    for ep in range(args.episodes + (1 if args.scout else 0)):
        scouting = args.scout and ep == 0
        o, info = env.reset(); ad.t = 0; ad.prev_name = None
        oo = ad.obs(o, info); pl.o_prev = None; wm.cur = None; wm._press = None; wm.refresh()
        pl.bhp, pl.dmg_t = oo["boss_hp"], 0
        done, t0, steps = False, time.time(), 0
        while not done and (not scouting or steps < args.scout):
            if scouting:      # random exploration: walk, roll and swing at varying ranges
                a = ACTS[int(rng.integers(len(ACTS)))] if rng.random() < 0.3 else 1 * N_BUTTONS
            else:
                a = pl.decide(oo, ACTS) if oo["free"] else NONE
            wm.note_dir(a)
            o, r, term, trunc, info = env.step(to_sg(a)); ad.t += DT_FRAMES; steps += 1
            oo = ad.obs(o, info); wm.observe(oo, pl.o_prev); pl.o_prev = oo
            done = term or trunc
        out = dict(ep=ep, scout=bool(scouting), win=bool(oo["boss_hp"] <= 0), outcome=info.get("outcome"), player_hp=oo["player_hp"],
                   boss_hp=oo["boss_hp"], steps=steps, secs=round(time.time() - t0, 1),
                   anims=len(wm.lib), hits=int(sum(h.sum() for h in wm.hh.values())))
        print(json.dumps(out), flush=True); log.write(json.dumps(out) + "\n"); log.flush()
        if args.model: pickle.dump(wm, open(args.model, "wb"))
    if hasattr(env, "close"): env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--scout", type=int, default=600, help="steps of random exploration first (0 = none)")
    ap.add_argument("--speed", type=float, default=1.0, help="SoulsGym game_speed (1-3 recommended)")
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--H", type=int, default=45)
    ap.add_argument("--model", default="checkpoints/iudex_wm.pkl"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log", default="results/iudex_run.jsonl")
    run(ap.parse_args())
