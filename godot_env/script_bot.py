"""Scripted 'expert' with oracle knowledge of the boss's move, its animation clock and the measured active windows.

An upper-bound probe for the Godot arena: is boss v2 reliably beatable with this action set and the reaction
granularity of a frame? Rules (what a practised souls player does):
  roll sideways ~ROLL_LEAD s before a swing's active window starts (not during a held wind-up),
  roll through a shockwave ring as its front reaches me, punish with one light after the boss's string ends,
  heal at a safe distance, otherwise keep about 3 m away (outside near-strings, inside leap range).
usage: python -m godot_env.script_bot --boss 2 --fights 30 [--lead 0.12] [--n 1]
"""
import argparse, json
import numpy as np
from godot_env import GodotArena

ACTIVE = {"slice": (0.367, 0.435), "chop": (0.681, 0.851), "spin": (0.600, 1.300), "stab": (0.033, 0.433),
          "leap": (0.028, 0.778), "whirl": (0.0, 0.667)}
SPEED = {"slice": 0.75, "chop": 0.7, "spin": 0.8, "stab": 0.8, "leap": 0.55, "whirl": 0.9}
NONE, ROLL, LIGHT, GUARD, HEAL, HEAVY = range(6)


def configure(boss):
    """Per-boss strike windows (animation seconds). Boss 5: measured contact times (docs H4), since with the wider hit
    radius the first contact, not the start of the fast swing, is what a roll must cover."""
    if boss in (3, 4, 5, 6): ACTIVE["leap"] = (0.578, 0.778)
    if boss == 4:
        ACTIVE.update(d_diag=(0.25, 0.4375), d_stab=(0.333, 0.433), d_chop=(0.533, 0.613), d_dual=(0.535, 0.802), d_leap=(0.578, 0.778))
        SPEED.update(d_diag=0.9, d_stab=0.9, d_chop=0.8, d_dual=0.9, d_leap=0.7)
    if boss in (5, 6):
        ACTIVE.update(slice=(0.36, 0.44), chop=(0.74, 0.97), spin=(1.10, 1.25), whirl=(0.55, 0.65), leap=(0.90, 0.97))
    if boss == 6: ACTIVE["whirl"] = (0.30, 0.65)


def act(o, mem, lead, keep, fwd=True):
    mem.setdefault("fwd", fwd); mem.setdefault("side", 1)
    p, b = np.array(o["player_xy"]), np.array(o["boss_xy"]); d = float(np.linalg.norm(b - p))
    mv = o["boss_move"]; t = o["boss_anim_time"]; spd = SPEED.get(mv, 1) * (1.15 if o["phase"] == 2 else 1.0)
    frozen = mv == mem.get("mv") and abs(t - mem.get("t", -1)) < 1e-6
    side = (2 if mem.setdefault("side", 1) > 0 else 8) if mem.get("fwd", True) else (3 if mem["side"] > 0 else 7)
    mem.update(mv=mv, t=t)
    if not o["free"]: return NONE
    for cx, cz, r in o["rings"]:                       # shockwave: roll as the front arrives (9 m/s)
        gap = float(np.hypot(p[0] - cx, p[1] - cz)) - r
        if 0 < gap < 9.0 * 0.1 + 0.2:                  # roll *through* the front, toward its centre
            to_c = np.array([cx, cz]) - p; fb = (b - p) / max(d, 1e-6)
            return (1 if float(np.dot(to_c, fb)) >= 0 else 5) * 6 + ROLL
    if mv in ACTIVE:
        a0, a1 = ACTIVE[mv]
        mem["string_end"] = False
        if t < a1 and not frozen and (a0 - t) / spd < lead and d < 6.5:
            mem["side"] *= -1; return side * 6 + ROLL
        if t > a1 + 0.05 and d < mem.get("pun_d", 2.4) and mem.get("pun") != o["boss_serial"] and mv in mem.get("enders", ("chop", "leap", "spin", "d_chop", "d_leap")):
            mem["pun"] = o["boss_serial"]; return 1 * 6 + LIGHT              # punish the swing's follow-through
        return (5 * 6 if d < keep - 0.5 else 1 * 6 if d > keep + 0.5 else 0)
    if o["boss_stun"] > 0 and d < 3.0: return 1 * 6 + LIGHT
    if mv == "idle" and not mem.get("string_end"):              # one punish per recovery: close in, one light
        if d < 2.3: mem["string_end"] = True; return 1 * 6 + LIGHT
        if o["boss_t"] < 12: return 1 * 6
    if mv == "idle" and o["boss_t"] == 0: mem["string_end"] = False
    if o["player_hp"] < 50 and o["flasks"] and d > 5.0: return HEAL
    if d > keep + 0.6: return 1 * 6
    if d < keep - 0.6: return 5 * 6
    return 3 * 6 if mem["side"] > 0 else 7 * 6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boss", type=int, default=2); ap.add_argument("--fights", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--port", type=int, default=11700)
    ap.add_argument("--lead", type=float, default=0.12); ap.add_argument("--keep", type=float, default=2.2); ap.add_argument("--side", action="store_true")
    ap.add_argument("--n", type=int, default=1); ap.add_argument("--log", default="")
    a = ap.parse_args()
    configure(a.boss)
    g = GodotArena(port=a.port, seed=a.seed, boss=a.boss)
    log = open(a.log, "a") if a.log else None
    for k in range(a.fights):
        o = g.reset(1000 * a.seed + k); mem = {"pun_d": 1.9} if a.boss == 4 else {}; steps = 0
        while not o["done"] and steps < 7200 // a.n:
            o = g.step(act(o, mem, a.lead, a.keep, not a.side), a.n); steps += 1
        r = dict(seed=1000 * a.seed + k, outcome=o["outcome"] or "timeout", player_hp=round(o["player_hp"], 1),
                 dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3), frames=steps * a.n, lead=a.lead, keep=a.keep)
        print(json.dumps(r), flush=True)
        if log: log.write(json.dumps(r) + "\n"); log.flush()
    g.close()


if __name__ == "__main__":
    main()
