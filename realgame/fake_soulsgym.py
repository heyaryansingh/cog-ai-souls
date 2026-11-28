"""A stand-in for SoulsGym's Iudex env built on our arena, with the same observation dict, the same 20 actions,
0.1 s (3-frame) steps and an action mask, so realgame/soulsgym_agent.py can be tested end to end without the
game. Player animation names follow DS3's ("RollingMedium", "AttackRightLight1", "Idle", ...)."""
from __future__ import annotations

import types

import numpy as np

from arena3d.env import NONE, ROLL, LIGHT, HEAVY, BACKSTEP, HEAL, GUARD, N_BUTTONS
from arena3d.boss import heading
from arena3d.learned_planner import anim_id

SG2DIR = {0: 1, 7: 2, 6: 3, 5: 4, 4: 5, 3: 6, 2: 7, 1: 8}
NAMES = {NONE: "Idle", GUARD: "Idle", ROLL: "RollingMedium", LIGHT: "AttackRightLight1", HEAVY: "AttackRightHeavy1Sta",
         BACKSTEP: "BackStepNomal", HEAL: "Idle"}


class FakeIudex:
    def __init__(self, make_env):
        self.make_env = make_env; self.k = 0
        self._game_state = types.SimpleNamespace(player_animation="Idle")

    def _obs(self):
        e = self.e; a = anim_id(e)
        if a != self._ba: self._ba, self._bt = a, 0.0
        if e.act != self._pa or e.act_t < self._pt: self._pd = 0.0
        self._pa, self._pt = e.act, e.act_t
        self._game_state.player_animation = NAMES.get(e.act, "Idle") if e.act != NONE else ("Move" if np.any(e.act_dir) else "Idle")
        o = {"phase": 2 if e.phase else 1, "player_hp": np.array([e.hp], np.float32), "player_sp": np.array([e.stamina], np.float32),
             "boss_hp": np.array([e.boss_hp], np.float32),
             "player_pose": np.array([*e.p_xy, 0.0, e.p_yaw], np.float32),
             "boss_pose": np.array([*e.boss.root, 0.0, heading(e.d.qpos[3:7])], np.float32),
             "boss_animation": a, "boss_animation_duration": np.array([self._bt], np.float32),
             "player_animation_duration": np.array([self._pd], np.float32)}
        mask = np.ones(20, bool) if e.player_free() else np.eye(20, dtype=bool)[19]
        return o, {"action_mask": mask}

    def reset(self):
        self.e = self.make_env(self.k); self.k += 1; self.e.reset()
        self._ba, self._bt, self._pa, self._pt, self._pd = None, 0.0, None, 0, 0.0
        return self._obs()

    def step(self, sg):
        if sg < 8: a = SG2DIR[sg] * N_BUTTONS
        elif sg < 16: a = SG2DIR[sg - 8] * N_BUTTONS + ROLL
        elif sg == 16: a = LIGHT
        elif sg == 17: a = HEAVY
        else: a = NONE
        done, info = False, {}
        for i in range(3):
            _, _, done, info = self.e.step(a if i == 0 or a % N_BUTTONS == NONE else a // N_BUTTONS * N_BUTTONS)
            self._bt += 1 / 30; self._pd += 1 / 30
            if done: break
        o, inf = self._obs(); inf["outcome"] = info.get("outcome")
        return o, 0.0, done, False, inf
