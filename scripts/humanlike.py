"""Fight traces + human-likeness metrics for the Godot arena, and snippets for an LLM critic.

usage: python scripts/humanlike.py --model results/models/v3_s1.pkl --seed 1 --fights 6 --out results/hl/base_s1
writes OUT.trace.jsonl (one row per 0.1 s step) and OUT.metrics.json
"""
import argparse, json, os
import numpy as np
import godot_env.agent as A
from arena3d.learned_planner import WorldModel, LearnedPlanner
from arena3d.env import N_BUTTONS
from godot_env import GodotArena
import pickle

BTN = {0: "none", 1: "roll", 2: "light", 3: "guard", 4: "heal", 5: "heavy"}
# d = 1 toward the boss, then counter-clockwise in yaw; with the camera behind the player +90 degrees is screen-left
# (labels before Nov 29 22:30 had left and right swapped; only the text of old traces is affected, not any metric)
DIRS = {0: "", 1: "fwd", 2: "fwd-left", 3: "left", 4: "back-left", 5: "back", 6: "back-right", 7: "right", 8: "fwd-right"}
REACH = 2.2      # the knight's light attack lands only inside about this distance (from the land table)


def run(model, seed, fights, boss, port, k0=200):
    wm = pickle.load(open(model, "rb")) if model else WorldModel(seed=seed, dt=A.DT)
    A.MOVE_IDS.update(getattr(wm, "move_ids", {}))
    pl = LearnedPlanner(wm, seed=seed, K=8, H=45)
    if os.environ.get("LP_PIKL_REF"):          # cloned style prior for piKL (arena3d/policy_prior.py)
        from arena3d.policy_prior import StylePrior
        ref = os.environ["LP_PIKL_REF"]
        pl.prior = pickle.load(open(ref, "rb")) if ref.endswith(".pkl") else StylePrior().fit(ref)
    g = GodotArena(port=port, seed=seed, boss=boss); rng = np.random.default_rng(seed)
    rows, res = [], []
    og_step, og_decide = g.step, pl.decide
    state = {"a": 0}

    def decide(o, acts):
        a = og_decide(o, acts); state["a"] = a; return a
    pl.decide = decide

    def step(a, n):
        p = state.get("o"); o = og_step(a, n)
        if p is not None:
            bxy, pxy = np.array(p["boss_xy"]), np.array(p["player_xy"]); d = float(np.linalg.norm(bxy - pxy))
            rel = np.arctan2(*(pxy - bxy)[::-1]) - (np.pi / 2 - p["boss_yaw"])
            rows.append(dict(fight=state["f"], t=p["t"], d=round(d, 2), side=int(round(np.degrees((rel + np.pi) % (2 * np.pi) - np.pi))),
                             boss=p["boss_move"], boss_t=round(p["boss_anim_time"], 2), me=p["player_state"], free=p["free"],
                             act=(DIRS[a // 6] + "+" if a // 6 else "") + BTN[a % 6] if p["free"] else "-",
                             hp=round(p["player_hp"]), bhp=round(p["boss_hp"]), pr=round(float(np.linalg.norm(pxy)), 2), br=round(float(np.linalg.norm(bxy)), 2),
                             took=round(p["player_hp"] - o["player_hp"]) if o["player_hp"] < p["player_hp"] else 0,
                             dealt=round(p["boss_hp"] - o["boss_hp"]) if o["boss_hp"] < p["boss_hp"] else 0,
                             si=round(p.get("strike_in", 99), 2), ev=",".join(k for k in o.get("events", {}))))
        state["o"] = o; return o
    g.step = step
    for k in range(fights):
        state["f"] = k; state["o"] = None
        r = A.fight(g, wm, pl, 1000 * seed + k0 + k, scout=False, rng=rng); res.append(r)
    g.close()
    return rows, res


def metrics(rows, res):
    free = [r for r in rows if r["free"]]
    att = [i for i, r in enumerate(rows) if r["act"].endswith(("light", "heavy"))]
    whiff = 0; far = 0
    for i in att:
        far += rows[i]["d"] > REACH
        if sum(r["dealt"] for r in rows[i:i + 9] if r["fight"] == rows[i]["fight"]) == 0: whiff += 1
    idle = sum(r["act"] == "none" for r in free); lateral = sum(any(s in r["act"] for s in ("left", "right")) for r in free)
    rolls = sum(r["act"].endswith("roll") for r in free)
    took = sum(r["took"] for r in rows)
    # punish rate: share of boss attack instances after which I land a hit before its next attack starts
    NA = ("idle", "walk", "strafe", "stunned")
    inst, cur = [], None
    for i, r in enumerate(rows):
        key = (r["fight"], r["boss"])
        if r["boss"] not in NA and (cur is None or key != cur[0] or r["boss_t"] < rows[i - 1]["boss_t"]):
            cur = [key, i]; inst.append(cur)
    pun = 0
    for j, (key, i0) in enumerate(inst):
        i1 = inst[j + 1][1] if j + 1 < len(inst) and inst[j + 1][0][0] == key[0] else len(rows)
        pun += any(r["dealt"] > 0 for r in rows[i0:i1] if r["fight"] == key[0])
    return dict(fights=len(res), wins=sum(r["outcome"] == "win" for r in res), dmg=round(float(np.mean([r["dmg"] for r in res])), 3),
                attacks=len(att), whiff_rate=round(whiff / max(1, len(att)), 3), attack_out_of_range=round(far / max(1, len(att)), 3),
                idle_frac=round(idle / max(1, len(free)), 3), lateral_frac=round(lateral / max(1, len(free)), 3),
                roll_frac=round(rolls / max(1, len(free)), 3), punish_rate=round(pun / max(1, len(inst)), 3), dmg_taken_per_min=round(took / max(1, len(rows)) * 600, 1),
                **_arena_use(rows), **_timing(rows))


def _timing(rows):
    """Roll timing and crowding (Aryan, Dec 1: 'they crowd the boss and roll really late'). si = seconds until the boss's
    swing becomes active when I pressed. The roll's i-frames cover 0.07-0.47 s after the press, so a press with si < 0.07
    is late (the blade is already moving), si > 0.47 is early (the i-frames run out first). Pros roll ~0.1-0.3 s before."""
    R = [r for r in rows if "si" in r]
    if not R: return {}
    rl = [r["si"] for r in R if r["act"].endswith("roll") and -0.6 < r["si"] < 2.0]
    close = [r for r in R if r["d"] < 2.2]
    took = sum(r["took"] for r in R)
    return dict(roll_lead_med=round(float(np.median(rl)), 3) if rl else None, n_rolls_vs_swing=len(rl),
                late_roll_frac=round(sum(x < 0.07 for x in rl) / max(1, len(rl)), 3),
                early_roll_frac=round(sum(x > 0.47 for x in rl) / max(1, len(rl)), 3),
                close_frac=round(len(close) / len(R), 3),
                took_close_share=round(sum(r["took"] for r in close) / max(1, took), 3),
                dodged=sum("dodged" in r.get("ev", "") for r in R))


def _arena_use(rows):
    """H19: where in the arena I fight (radius 13.5 m). Pros fight in open ground: wall_frac = share of time within 2 m of
    the wall, pinned_frac = share with the boss between me and the centre while I am near the wall (cornered)."""
    P = [r for r in rows if "pr" in r]
    if not P: return {}
    near = [r for r in P if r["pr"] > 11.5]
    return dict(wall_frac=round(len(near) / len(P), 3), mean_r=round(float(np.mean([r["pr"] for r in P])), 2),
                pinned_frac=round(sum(r["br"] < r["pr"] for r in near) / len(P), 3))


def run_policy(kind, seed, fights, boss, port, k0=200, n=3):
    """Traces for reference players in the same format: 'expert' (godot_env.script_bot, oracle) or 'random'."""
    from godot_env.script_bot import act as expert_act, configure
    configure(boss)
    g = GodotArena(port=port, seed=seed, boss=boss); rng = np.random.default_rng(seed); rows, res = [], []
    for k in range(fights):
        o = g.reset(1000 * seed + k0 + k); mem = {}; steps = 0
        while not o["done"] and steps < 2400:
            if kind == "expert": a = expert_act(o, mem, 0.12, 2.2, False)
            else: a = int(rng.integers(9)) * 6 + int(rng.choice([0, 0, 0, 1, 2, 3, 5])) if o["free"] else 0
            p = o; o = g.step(a, n); steps += 1
            bxy, pxy = np.array(p["boss_xy"]), np.array(p["player_xy"]); d = float(np.linalg.norm(bxy - pxy))
            rel = np.arctan2(*(pxy - bxy)[::-1]) - (np.pi / 2 - p["boss_yaw"])
            rows.append(dict(fight=k, t=p["t"], d=round(d, 2), side=int(round(np.degrees((rel + np.pi) % (2 * np.pi) - np.pi))),
                             boss=p["boss_move"], boss_t=round(p["boss_anim_time"], 2), me=p["player_state"], free=p["free"],
                             act=(DIRS[a // 6] + "+" if a // 6 else "") + BTN[a % 6] if p["free"] else "-",
                             hp=round(p["player_hp"]), bhp=round(p["boss_hp"]), pr=round(float(np.linalg.norm(pxy)), 2), br=round(float(np.linalg.norm(bxy)), 2),
                             took=round(p["player_hp"] - o["player_hp"]) if o["player_hp"] < p["player_hp"] else 0,
                             dealt=round(p["boss_hp"] - o["boss_hp"]) if o["boss_hp"] < p["boss_hp"] else 0))
        res.append(dict(outcome=o["outcome"] or "timeout", dmg=1 - o["boss_hp"] / o["boss_hp_max"]))
    g.close(); return rows, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=""); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fights", type=int, default=6); ap.add_argument("--boss", type=int, default=3)
    ap.add_argument("--port", type=int, default=12800); ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="planner", help="planner | expert | random")
    ap.add_argument("--k0", type=int, default=200, help="fight seeds are 1000*seed + k0 + k (200 = the H1 protocol)")
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows, res = (run(a.model, a.seed, a.fights, a.boss, a.port, k0=a.k0) if a.policy == "planner"
                 else run_policy(a.policy, a.seed, a.fights, a.boss, a.port, k0=a.k0))
    with open(a.out + ".trace.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    m = metrics(rows, res); json.dump(m, open(a.out + ".metrics.json", "w"), indent=1); print(json.dumps(m))
