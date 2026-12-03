"""The learned-model planner (arena3d/learned_planner.py) fighting in the Godot souls arena.

It reads what a game-memory interface gives (positions, facings, HP, stamina, the boss's current move and the
time since it started, its own state) every 0.1 s, learns the boss online (move library, transitions given
distance and its own behaviour, a hit table over time-in-move x distance x bearing, its own body) and plans
by imagining futures in that learned model. No simulator access.

usage: python -m godot_env.agent --scout 3 --fights 20 [--movie out_dir/f.png --movie-fights 1]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

# H5/H7 (Nov 30): animation-clock world model by default (v3: 30/30 wins with fresh animation-clock models, gap 0.42).
# Models trained before Nov 30 (results/models/v3_s*, b5*, b6_s*) use the observation clock: run them with LP_ACLOCK=0.
if os.environ.get("LP_STYLE", "1") == "1": os.environ.setdefault("LP_ACLOCK", "1")

from arena3d.learned_planner import WorldModel, LearnedPlanner
from arena3d.env import N_BUTTONS
from godot_env.percept import Recogniser, LOCO as PERCEPT_LOCO
from godot_env import GodotArena, NONE, ROLL, LIGHT, GUARD, HEAL, HEAVY

DT = 3
os.environ.setdefault("LP_NORM", "0.5")     # G6: risk weight from the HP-race exchange rate (replicated)
# human-style defaults (docs H1-H3, round 10): critic-loop priors + piKL toward a style prior cloned from real Elden Ring
# players. LP_STYLE=0 restores the pre-H1 planner.
if os.environ.get("LP_STYLE", "1") == "1":
    for _k, _v in dict(LP_C_ROLL="8", LP_C_ATK="6", LP_SIDE="8", LP_GATE="0.15", LP_GATE_NB="1", LP_SPACE="3.2", LP_REACH="2.2",
                       LP_STICK="1.5", LP_RGATE="0.05", LP_MAXCHAIN="2", LP_NEXT="1", LP_RGATE_D="0", LP_OPEN="1", LP_PIKL="6",
                       LP_PIKL_REF=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "footage_prior.pkl")).items():
        os.environ.setdefault(_k, _v)
MIRROR = {0: 0, 1: 1, 2: 8, 3: 7, 4: 6, 5: 5, 6: 4, 7: 3, 8: 2}     # planner dirs are counter-clockwise, Godot's clockwise
STATE2ACT = {"idle": NONE, "move": NONE, "guard": GUARD, "roll": ROLL, "light": LIGHT, "heavy": HEAVY, "heal": HEAL,
             "hitstun": NONE, "guardbreak": NONE, "dead": NONE}
MOVE_IDS = {}
NAMES = {}                        # id -> move name (for the LLM strategist's debrief)
GM = None                         # godot_env.gru_mind.GRUMind when LP_GRU is set (H15b)
PERCEPT = None                    # godot_env.percept.Recogniser when perception is honest
TRACE = open(os.environ["LP_TRACE"], "a") if os.environ.get("LP_TRACE") else None
VISION = None                     # godot_env.vision_mind.VisionMind when the agent sees from pixels (H23, LP_VISION)
LOCO = ("idle", "walk", "strafe", "stunned")


def to_godot(a):
    d, b = divmod(int(a), N_BUTTONS)
    return MIRROR[d] * 6 + b


def convert(o):
    mv = o["boss_move"]; anim_t = float(o["boss_anim_time"]); inst = None
    if PERCEPT is not None:          # name the move from the noisy pose; the clock is time since onset
        mv, anim_t = PERCEPT.observe(o)
        inst = ("atk", o["boss_serial"]) if o["boss_move"] not in PERCEPT_LOCO else ("loco", mv)
    pxy = np.array(o["player_xy"], float); bxy = np.array(o["boss_xy"], float); byaw = float(np.pi / 2 - o["boss_yaw"])
    if VISION is not None and VISION.p is not None:     # H23: boss move, clock, distance and facing read from pixels
        v = VISION.p; mv, anim_t = v["move"], v["clock"]; inst = ("vis", 0)
        u = bxy - pxy; u = u / max(np.linalg.norm(u), 1e-6)        # lock-on: the direction to the boss is known
        bxy = pxy + v["d"] * u; byaw = float(np.arctan2(*(pxy - bxy)[::-1]) - v["side"])
        inst = None
    if mv not in MOVE_IDS: MOVE_IDS[mv] = len(MOVE_IDS); NAMES[MOVE_IDS[mv]] = mv
    return dict(player_xy=pxy, boss_xy=bxy,
                boss_yaw=byaw, boss_anim=MOVE_IDS[mv], boss_anim_t=anim_t, inst=inst,
                player_hp=float(o["player_hp"]), boss_hp=float(o["boss_hp"]), player_act=STATE2ACT.get(o["player_state"], NONE),
                player_act_t=int(o["player_t"]), free=bool(o["free"]), stamina=float(o["stamina"]), flasks=int(o["flasks"]),
                t=int(o["t"]), phase=o["phase"] == 2, contact=bool({"dodged", "blocked"} & set(o.get("events", {}) or {})),
                blade3=o.get("blade") if VISION is None else None, hand3=o["boss_bones"][1] if VISION is None and o.get("boss_bones") else None,
                boss_loco=((mv if VISION is not None else o["boss_move"]) in LOCO) if inst is None else inst[0] == "loco")


def acts_for(o):
    A = [NONE, 1 * N_BUTTONS, 5 * N_BUTTONS, 3 * N_BUTTONS, 7 * N_BUTTONS, LIGHT, HEAVY, GUARD, 5 * N_BUTTONS + GUARD,
         1 * N_BUTTONS + ROLL, 3 * N_BUTTONS + ROLL, 5 * N_BUTTONS + ROLL, 7 * N_BUTTONS + ROLL, 2 * N_BUTTONS + ROLL,
         8 * N_BUTTONS + ROLL, 4 * N_BUTTONS + ROLL, 6 * N_BUTTONS + ROLL]
    if o["flasks"] and o["player_hp"] < 55: A.append(HEAL)
    return A


ACT_NAME = {NONE: "idle/moving", ROLL: "roll", LIGHT: "light", GUARD: "guard", HEAL: "heal", HEAVY: "heavy"}


def fight(g, wm, pl, seed, scout=False, rng=None, max_steps=None, deb=None):
    max_steps = max_steps or int(os.environ.get("LP_MAXSTEPS", 2400))
    o = g.reset(seed)
    co = getattr(pl, "coach", None) if not scout else None
    if co is not None: co.bhp_max = float(o["boss_hp_max"]); co.start_fight()
    if VISION is not None: VISION.reset(); VISION.capture(g)
    oo = convert(o); pl.o_prev = None
    if os.environ.get("LP_ADAPT") == "1" and not scout: wm.forget()      # H26: recency weighting
    wm.cur = None; wm._press = None; wm.refresh()          # (fixed Dec 1: was only run when LP_GRU was set)
    if GM is not None: GM.reset(); wm.gru_next = None
    pl.bhp, pl.dmg_t = oo["boss_hp"], 0
    steps = 0
    react = int(os.environ.get("LP_REACT", 0)); from collections import deque; hist = deque([oo], maxlen=react + 1)
    # H18: affect. Arousal z jumps by 1 each time I am hit and decays (half-life LP_TILT_HL s). Players who were just
    # hit play scared: more weight on not being hit again, and rolls released earlier (panic); LP_TILT = gain.
    tilt = float(os.environ.get("LP_TILT", 0)); z = 0.0; hl = float(os.environ.get("LP_TILT_HL", 3.0))
    risk0 = float(os.environ.get("LP_RISK", 2.5)); lr0 = float(os.environ.get("LP_LATEROLL", 0))
    jit = float(os.environ.get("LP_JITTER", 0))     # H18: motor timing noise: a press slips by one step with prob jit
    while not o["done"] and steps < max_steps:
        if scout:
            d = np.linalg.norm(oo["boss_xy"] - oo["player_xy"]); want = [2.0, 3.5, 6.0][(steps // 100) % 3]
            if oo["free"] and rng.random() < 0.15:
                a = int(rng.choice([ROLL + N_BUTTONS * k for k in (1, 3, 5, 7)] + [LIGHT, HEAVY, GUARD]))
            else:
                a = (1 if d > want + 0.5 else 5 if d < want - 0.5 else int(rng.choice([3, 7]))) * N_BUTTONS
        else:
            if react:                      # H13: human reaction delay: decide on what was seen `react` steps ago,
                seen = hist[0]             # but my own body state (free to act, stamina, HP) is felt now
                seen = dict(seen, free=oo["free"], player_act=oo["player_act"], player_act_t=oo["player_act_t"],
                            stamina=oo["stamina"], player_xy=oo["player_xy"], flasks=oo["flasks"], player_hp=oo["player_hp"])
            else: seen = oo
            if tilt > 0:
                os.environ["LP_RISK"] = str(risk0 * (1 + tilt * z))
                if lr0 > 0: os.environ["LP_LATEROLL"] = str(lr0 + 0.15 * min(z, 1.0) * tilt)
            a = pl.decide(seen, acts_for(seen)) if oo["free"] else NONE
            if jit > 0 and a % N_BUTTONS != 0 and rng.random() < jit: a = (a // N_BUTTONS) * N_BUTTONS   # keep moving, press slips
        wm.note_dir(a)
        p_raw, ga = o, to_godot(a)
        o = g.step(ga, DT); steps += 1
        if VISION is not None: VISION.capture(g)
        if GM is not None:                     # H15b: recurrent boss-mind filter, fed the raw step
            GM.step(p_raw, ga, o); nd = GM.next_dist()
            wm.gru_next = {MOVE_IDS[k]: v for k, v in nd.items() if k in MOVE_IDS and v > 0.01} if nd else None
        if tilt > 0: z = z * 0.5 ** (DT / 30.0 / hl) + float(o["player_hp"] < p_raw["player_hp"] - 0.5)
        oo = convert(o); hist.append(oo)
        ob = hist[0] if react else oo          # the mind (world model, boss clock) runs on delayed perception
        wm.observe(ob, pl.o_prev)
        if deb is not None: deb.step(ob, pl.o_prev, NAMES, wm, lambda x: ACT_NAME.get(x, "other"))
        if co is not None: co.step(p_raw, o, a)
        if getattr(wm, "habit", None) is not None and not scout:      # H29: what that step actually earned
            wm.habit.reward(max(0.0, p_raw["boss_hp"] - o["boss_hp"]) - getattr(pl, "risk", 2.5) * max(0.0, p_raw["player_hp"] - o["player_hp"]))
        if TRACE is not None:                  # per-step telemetry aligned with movie frames (3 frames per step)
            TRACE.write(json.dumps(dict(seed=seed, step=steps, d=round(float(np.linalg.norm(np.subtract(o["boss_xy"], o["player_xy"]))), 2),
                                        si=round(p_raw.get("strike_in", 99), 2), boss=p_raw["boss_move"], me=p_raw["player_state"], pt=p_raw["player_t"],
                                        act=int(a), ev=list(o.get("events", {})), hp=round(o["player_hp"]), bhp=round(o["boss_hp"]),
                                        pr=round(float(np.linalg.norm(o["player_xy"])), 2))) + "\n")
        if os.environ.get("LP_LEARN_IFR") == "1" and p_raw["player_state"] == "roll":
            # H25: learn my own body's i-frames (versatile across embodiments): a swing that passes through me mid-roll
            # (dodged) or hits me mid-roll marks that roll frame; window = the frames that dodged, trimmed by later hits
            ev = o.get("events", {}); tt = int(p_raw["player_t"]) + 1
            if "dodged" in ev or "hit_taken" in ev:
                L = wm.__dict__.setdefault("ifr_obs", []); L.append((tt, "dodged" in ev)); del L[:-80]
                dg = [x for x, ok in L if ok]; ht = [x for x, ok in L if not ok]
                if len(dg) >= 3:
                    i0, i1 = max(1, min(dg) - 1), max(dg) + 1
                    late = [x for x in ht if x > np.median(dg)]
                    if late: i1 = max(int(np.median(dg)), min(i1, min(late) - 1))
                    wm.ifr = (i0, i1)
        pl.o_prev = ob
    if tilt > 0:                                # restore the base dials (the next fight re-reads them)
        os.environ["LP_RISK"] = str(risk0)
        if lr0 > 0: os.environ["LP_LATEROLL"] = str(lr0)
    if getattr(wm, "habit", None) is not None: wm.habit.end()
    res = dict(seed=seed, scout=scout, outcome=o["outcome"] or "timeout", player_hp=round(o["player_hp"], 1),
               boss_hp=o["boss_hp"], dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3))
    if co is not None:
        co.end_fight(res); co.end_fight_log(res)
        if len(co.outcomes) >= co.n: co.review(f"to {seed}")
    return dict(seed=seed, scout=scout, outcome=o["outcome"] or "timeout", player_hp=round(o["player_hp"], 1),
                boss_hp=o["boss_hp"], dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3), steps=steps,
                anims=len(wm.lib), hits=int(sum(h.sum() for h in wm.hh.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scout", type=int, default=3); ap.add_argument("--fights", type=int, default=20)
    ap.add_argument("--port", type=int, default=11020); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--H", type=int, default=45)
    ap.add_argument("--model", default=""); ap.add_argument("--save", default="")
    ap.add_argument("--movie", default=""); ap.add_argument("--log", default=""); ap.add_argument("--k0", type=int, default=0); ap.add_argument("--boss", type=int, default=1)
    ap.add_argument("--honest", type=float, default=-1, help="pose-noise sigma (m) for honest move recognition; <0 = told the move")
    ap.add_argument("--blend", type=int, default=0, help="boss animation cross-fade frames")
    ap.add_argument("--thr", type=float, default=0.08, help="recogniser: distance that opens a new move")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    wm = pickle.load(open(a.model, "rb")) if a.model else WorldModel(seed=a.seed, dt=DT)
    MOVE_IDS.update(getattr(wm, "move_ids", {}))      # the model's move names -> ids (ids are only meaningful with it)
    global GM
    if os.environ.get("LP_GRU"):
        from godot_env.gru_mind import GRUMind
        GM = GRUMind(os.environ["LP_GRU"])
    if os.environ.get("LP_TOM"):          # H11: library of other bosses' models as hypotheses about this boss
        from arena3d.boss_tom import BossToM
        wm.tom = BossToM(os.environ["LP_TOM"].split(","), MOVE_IDS, seed=a.seed)
    pl = LearnedPlanner(wm, seed=a.seed, K=a.K, H=a.H)
    if os.environ.get("LP_PIKL_REF", "").endswith(".pkl") and float(os.environ.get("LP_PIKL", 0)) > 0:
        pl.prior = pickle.load(open(os.environ["LP_PIKL_REF"], "rb"))
    global PERCEPT
    if a.honest >= 0: PERCEPT = Recogniser(sigma=a.honest, thr=a.thr, min_steps=2, cmp_steps=4, seed=a.seed)
    if os.environ.get("LP_VISION"):
        global VISION
        from godot_env.vision_mind import VisionMind
        VISION = VisionMind(*os.environ["LP_VISION"].split(","))
    g = GodotArena(port=a.port, movie=a.movie or None, seed=a.seed, boss=a.boss, blend=a.blend, render=bool(VISION) and not a.movie)
    log = open(a.log, "a") if a.log else None
    ts = os.environ.get("LP_TSCUT") == "1"
    if ts and not hasattr(wm, "tscut"):
        # H10: Thompson sampling over the roll cutoff, per boss (this model = this boss). Arms in seconds; 0 = no cutoff.
        # Footage prior: humans roll ~0.3 s before impact -> the 0.3 arm starts with a small optimistic pseudo-observation.
        wm.tscut = {c: [0, 0.0, 0.0] for c in (0.3, 0.4, 0.5, 0.6, 0.0)}      # n, sum r, sum r^2
    if os.environ.get("LP_HABIT") == "1" and getattr(wm, "habit", None) is None:
        from arena3d.habit import Habit
        wm.habit = Habit(a.seed)
    if int(os.environ.get("LP_COACH", 0)):        # H24: LLM coach whose advice is tested as rules (godot_env/llm_coach.py)
        from godot_env.llm_coach import Coach
        os.makedirs("results/coach", exist_ok=True)
        pl.coach = Coach(int(os.environ["LP_COACH"]), NAMES, f"results/coach/{os.path.basename(a.log or 'run').replace('.jsonl', '')}.jsonl")
        NAMES.update({v: kk for kk, v in MOVE_IDS.items()})
    strat_n = int(os.environ.get("LP_LLMSTRAT", 0)); strat = dict(hist=[], sums=[], outs=[], cur=None, log=None)
    if strat_n:
        from godot_env import llm_strategist as LS
        strat["cur"] = dict(LS.DEFAULT)
        for kk, vv in strat["cur"].items(): os.environ[kk] = str(vv)
        os.makedirs("results/llmstrat", exist_ok=True)
        strat["log"] = open(f"results/llmstrat/{os.path.basename(a.log or 'run').replace('.jsonl', '')}.jsonl", "a")
    for k in range(a.k0, a.k0 + a.scout + a.fights):
        arm = None
        deb = None
        if strat_n and k >= a.scout:
            NAMES.clear(); NAMES.update({v: kk for kk, v in MOVE_IDS.items()}); deb = LS.Debrief(MOVE_IDS)
        if ts and k >= a.scout:
            def draw(c, v):
                n0, m0 = (2, 0.15) if c == 0.3 else (2, 0.0)              # prior pseudo-count / mean (reward scale 0..1.3)
                n = v[0] + n0; m = (v[1] + n0 * m0) / n
                return rng.normal(m, 0.25 / np.sqrt(n))
            arm = max(wm.tscut, key=lambda c: draw(c, wm.tscut[c]))
            os.environ["LP_LATEROLL"] = str(arm)
        r = fight(g, wm, pl, 1000 * a.seed + k, scout=k < a.scout, rng=rng, deb=deb)
        if deb is not None:
            NAMES.update({v: kk for kk, v in MOVE_IDS.items()})
            strat["sums"].append(deb.summary()); strat["outs"].append((r["dmg"], r["outcome"], r["player_hp"]))
            r["dials"] = dict(strat["cur"])
            if len(strat["sums"]) == strat_n:
                tom = getattr(wm, "tom", None)
                outs = [f"dmg {d:.2f} {o} hp_left {h:.0f}" for d, o, h in strat["outs"]]
                j, prompt = LS.ask(strat_n, strat["hist"], strat["cur"], outs, LS.merge(strat["sums"]),
                                   tom=tom.hist[-1] if tom is not None and tom.hist else None)
                strat["hist"].append(dict(fights=f"{k - strat_n + 2}-{k + 1}", dials=dict(strat["cur"]),
                                          dmg=float(np.mean([d for d, _, _ in strat["outs"]])),
                                          wins=sum(o == "win" for _, o, _ in strat["outs"])))
                strat["log"].write(json.dumps(dict(fight=k, debrief=LS.merge(strat["sums"]), reply=j)) + "\n"); strat["log"].flush()
                strat["cur"] = dict(j["dials"])
                for kk, vv in strat["cur"].items(): os.environ[kk] = str(int(vv) if kk == "LP_MAXCHAIN" else vv)
                strat["sums"], strat["outs"] = [], []
        if getattr(wm, "tom", None) is not None:
            wm.tom.end_fight(); r["tom"] = wm.tom.hist[-1]
        if arm is not None:
            rew = r["dmg"] + 0.3 * r["player_hp"] / 100.0
            v = wm.tscut[arm]; v[0] += 1; v[1] += rew; v[2] += rew * rew; r["cut"] = arm
        print(json.dumps(r), flush=True)
        if a.save and os.environ.get("LP_CKPT", "1") == "1":     # checkpoint every fight so a restart can resume
            wm.move_ids = dict(MOVE_IDS); tom_ = getattr(wm, "tom", None); wm.tom = None
            pickle.dump(wm, open(a.save + ".tmp", "wb")); os.replace(a.save + ".tmp", a.save); wm.tom = tom_
        if log: log.write(json.dumps(r) + "\n"); log.flush()
    if a.save:
        wm.move_ids = dict(MOVE_IDS); tom = getattr(wm, "tom", None); wm.tom = None
        pickle.dump(wm, open(a.save, "wb")); wm.tom = tom
    g.close()


if __name__ == "__main__":
    main()
