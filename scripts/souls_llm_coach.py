"""LLM coach between fights (slow loop) on top of the final hybrid agent (fast loop).

After every fight, each boss's fight is summarised as text (per move: read timings, uses, hits taken and what the player
was doing, rolls through, blocks; damage dealt in openings vs during strikes; outcome). A coach turns the history of
summaries and its own previous advice into a small JSON of strategy knobs, which the agent applies in the next fight:
  plan_moves      moves on which the planner may be used (default: every read move)
  no_attack_moves moves during whose wind-up the agent must not start an attack
  punish_bias     logit bonus for light attacks while the boss is recovering (an opening), 0..3
  heal_below      heal only when HP fraction is below this, 0.2..1
Coaches: none (the plain hybrid agent; same seed, so fight 1 is identical in every arm), rule (a fixed hand-written
policy over the same knobs), llm (Claude via headless `claude -p`, one call per boss per fight, in parallel).

usage: PYTHONPATH=. READ_OBS=1 READ_BAYES=1 V3_OFF=balance,longfight COUNTER_X=2.0 \
       python scripts/souls_llm_coach.py --coach llm --n 48 --fights 4 --out results/souls_sim/coach_llm.json
"""
import argparse, json, os, re, subprocess, time, concurrent.futures as cf
import torch
from souls_sim.planner import Planner, sim_search
from souls_sim.reader import BossReader
from souls_sim.sim import SoulsSim, nobs, NB, B_ATK, B_REC, SEG_HOLD, IDLE, ROLL, LIGHT, HEAVY, GUARD, HEAL, STUN

ap = argparse.ArgumentParser()
ap.add_argument("--coach", default="none", choices=["none", "rule", "llm"]); ap.add_argument("--n", type=int, default=48)
ap.add_argument("--fights", type=int, default=4); ap.add_argument("--ckpt", default="results/souls_sim/final_b.pt")
ap.add_argument("--ids0", type=int, default=10**6 + 500); ap.add_argument("--diff", type=float, default=0.8); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--particles", type=int, default=4); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--model", default=""); ap.add_argument("--out", default="")
a = ap.parse_args(); torch.set_num_threads(a.threads)
net = Planner(nobs("v3")); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
n = a.n; ids = torch.arange(a.ids0, a.ids0 + n); ar = torch.arange(n)
sim = SoulsSim(n, seed=a.seed, rules="v3", difficulty=a.diff, boss_seed=lambda m: ids[:m]); sim.keep_reader = True
reader = BossReader(n); sim.recorder = reader.observe
K = reader.seen.shape[1]; PST = {IDLE: "idle/moving", ROLL: "rolling", LIGHT: "light attack", HEAVY: "heavy attack", GUARD: "guarding", HEAL: "healing", STUN: "staggered"}
DEFAULT = dict(plan_moves="all", no_attack_moves=[], punish_bias=0.0, heal_below=1.0)


def knobs_tensors(KN):
    plan = torch.ones(n, K, dtype=torch.bool); noatk = torch.zeros(n, K, dtype=torch.bool); pb = torch.zeros(n); hb = torch.ones(n)
    for i, k in enumerate(KN):
        if k.get("plan_moves", "all") != "all":
            plan[i] = False
            for m in k["plan_moves"]:
                if 0 <= int(m) < K: plan[i, int(m)] = True
        for m in k.get("no_attack_moves", []):
            if 0 <= int(m) < K: noatk[i, int(m)] = True
        pb[i] = float(min(3.0, max(0.0, k.get("punish_bias", 0.0)))); hb[i] = float(min(1.0, max(0.2, k.get("heal_below", 1.0))))
    return plan, noatk, pb, hb


ATK = torch.zeros(9 * NB, dtype=torch.bool); ATK[2::NB] = True; ATK[5::NB] = True
LT = torch.zeros(9 * NB, dtype=torch.bool); LT[2::NB] = True
HL = torch.zeros(9 * NB, dtype=torch.bool); HL[4::NB] = True


def run_fight(KN):
    plan, noatk, pb, hb = knobs_tensors(KN)
    sim.reset(ar); o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); win = torch.zeros(n, dtype=torch.bool)
    S = [dict(moves={}, dealt_open=0, dealt_strike=0, dealt_other=0, heals=0, steps=0) for _ in range(n)]
    while not fin.all():
        with torch.no_grad():
            l, hx2 = net.belief(o, hx); lg = net.heads(l)[0].clone()
        mv = sim.b_move.clone(); winding = (sim.b_state == B_ATK) & (sim.b_seg <= SEG_HOLD)
        lg = lg.masked_fill((winding & noatk[ar, mv])[:, None] & ATK[None], -1e9)
        lg = lg + ((sim.b_state == B_REC).float() * pb)[:, None] * LT[None].float()
        lg = lg.masked_fill((sim.p_hp / 100.0 > hb)[:, None] & HL[None], -1e9)
        act = lg.argmax(1)
        known = (reader.seen[ar, mv] > 0) & (sim.b_state == B_ATK) & plan[ar, mv] & ~fin
        if known.any():
            ki = known.nonzero().squeeze(1)
            pa = sim_search(net, sim, ki, o, hx, 6, 10, reader=reader, particles=a.particles)
            ok = ~((winding[ki] & noatk[ki, mv[ki]]) & ATK[pa]); act[ki[ok]] = pa[ok]
        pst = sim.p_state.clone(); bst = sim.b_state.clone()
        hx = hx2; o, r, d, info = sim.step(act)
        for i in (~fin).nonzero().squeeze(1).tolist():
            s = S[i]; s["steps"] += 1; m = int(mv[i])
            if info["hit_taken"][i] > 0 or info["roll_dodge"][i] > 0 or info["blocked"][i] > 0:
                e = s["moves"].setdefault(m, dict(hits=0, rolled=0, blocked=0, hit_while={}))
                if info["hit_taken"][i] > 0:
                    e["hits"] += 1; w_ = PST.get(int(pst[i]), "other"); e["hit_while"][w_] = e["hit_while"].get(w_, 0) + 1
                e["rolled"] += int(info["roll_dodge"][i] > 0); e["blocked"] += int(info["blocked"][i] > 0)
            if info["hit_dealt"][i] > 0:
                k_ = "dealt_open" if int(bst[i]) == B_REC else ("dealt_strike" if int(bst[i]) == B_ATK else "dealt_other"); s[k_] += 1
            s["heals"] += int(info["heal"][i] > 0)
        win |= info["win"] & ~fin; fin |= d
    for i in range(n):
        S[i]["won"] = bool(win[i]); S[i]["boss_hp_left"] = round(float(sim.b_hp[i].clamp_min(0) / sim.bp_hp[i]), 2)
        S[i]["player_hp_left"] = round(float(sim.p_hp[i].clamp_min(0)), 0); S[i]["seconds"] = round(S[i]["steps"] / 10, 1)
        S[i]["read"] = {m: dict(windup_s=round(float(reader.wind[i, m]) / 30, 2), hold_s=round(float(reader.holdmin[i, m]) / 30, 2) if reader.holdmin[i, m] < 1e8 else None,
                                 seen=int(reader.seen[i, m])) for m in range(K) if reader.seen[i, m] > 0}
    return win, S


def summary(f, s):
    lines = [f"Fight {f}: {'WIN' if s['won'] else 'LOSS'} after {s['seconds']} s; boss HP left {s['boss_hp_left']:.0%}, your HP left {s['player_hp_left']:.0f}/100, heals used {s['heals']}.",
             f"  Your hits on the boss: {s['dealt_open']} in openings (boss recovering), {s['dealt_strike']} while the boss was mid-attack, {s['dealt_other']} at other times."]
    for m in sorted(set(s["read"]) | set(s["moves"])):
        rd = s["read"].get(m, {}); e = s["moves"].get(m, dict(hits=0, rolled=0, blocked=0, hit_while={}))
        hw = ", ".join(f"{v} while {k}" for k, v in e["hit_while"].items()) or "-"
        lines.append(f"  move {m}: wind-up {rd.get('windup_s', '?')} s, delayed release {rd.get('hold_s', '?')} s, seen {rd.get('seen', 0)}x | "
                     f"hit you {e['hits']}x ({hw}); you rolled through {e['rolled']}x, blocked {e['blocked']}x")
    return "\n".join(lines)


PROMPT = """You are coaching an AI agent fighting a boss in a souls-like game. The agent already reacts every 0.1 s on its own:
it reads wind-ups, rolls, and uses a short look-ahead planner. You act only BETWEEN fights, by setting a few strategy
knobs for the next fight against this same boss. You cannot change its reflexes directly.

Knobs:
- plan_moves: "all" or a list of move ids on which the look-ahead planner may be used (it is slower but careful; on
  other moves the agent uses instinct).
- no_attack_moves: list of move ids during whose wind-up the agent must NOT start an attack (use when that move keeps
  hitting the agent while it is attacking).
- punish_bias: 0 to 3, how strongly to attack when the boss is recovering after a move (an opening). 0 = default.
- heal_below: 0.2 to 1.0, heal only when HP is below this fraction (1.0 = default, heal whenever the agent wants).

History of fights against this boss (most recent last), with the knobs used in each:
{history}

Think briefly about what is killing the agent and what it is wasting, then answer with ONLY a JSON object on the last
line, e.g. {{"plan_moves": "all", "no_attack_moves": [2], "punish_bias": 1.0, "heal_below": 0.6, "why": "..."}}"""


def ask_llm(hist):
    cmd = ["claude", "-p", PROMPT.format(history=hist)] + (["--model", a.model] if a.model else [])
    for _ in range(2):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=240, cwd="/tmp").stdout
            js = re.findall(r"\{[^{}]*\}", out, re.S)
            if js: k = json.loads(js[-1]); return {**DEFAULT, **k}
        except Exception: pass
    return dict(DEFAULT, why="(no valid answer; defaults)")


def rule_coach(S_hist, prev):
    s = S_hist[-1]; k = dict(DEFAULT)
    k["no_attack_moves"] = sorted({m for m, e in s["moves"].items() if sum(v for w, v in e["hit_while"].items() if "attack" in w) >= 2} | set(prev.get("no_attack_moves", [])))
    k["punish_bias"] = 1.0 if s["dealt_open"] < s["dealt_strike"] else 0.0
    k["heal_below"] = 0.6
    return k


wins, KN = [], [dict(DEFAULT) for _ in range(n)]; HIST = [[] for _ in range(n)]; LOG = []; t0 = time.time()
for f in range(1, a.fights + 1):
    w, S = run_fight(KN); wins.append(w.int().tolist())
    for i in range(n): HIST[i].append((summary(f, S[i]), dict(KN[i]), S[i]))
    print(json.dumps(dict(coach=a.coach, fight=f, win=round(float(w.float().mean()), 3), min=round((time.time() - t0) / 60, 1))), flush=True)
    if f == a.fights: break
    if a.coach == "llm":
        hs = ["\n".join(h + "\n  knobs used: " + json.dumps({x: y for x, y in k.items() if x != "why"}) for h, k, _ in HIST[i]) for i in range(n)]
        with cf.ThreadPoolExecutor(a.workers) as ex: KN = list(ex.map(ask_llm, hs))
    elif a.coach == "rule":
        KN = [rule_coach([s for _, _, s in HIST[i]], KN[i]) for i in range(n)]
    LOG.append(dict(after_fight=f, knobs=KN))
res = dict(coach=a.coach, ckpt=a.ckpt, ids0=a.ids0, wins=wins, per_fight=[round(sum(x) / n, 3) for x in wins], log=LOG,
           examples=[HIST[i][0][0] for i in range(3)])
if a.out: json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(dict(coach=a.coach, per_fight=res["per_fight"])))
