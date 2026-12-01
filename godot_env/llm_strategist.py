"""H12: an LLM strategist in the training loop (LP_LLMSTRAT=N: consult every N fights).

The planner is fast and numeric; what it lacks is the slow, verbal reasoning a player does between attempts: "I keep
getting caught by the delayed chop when I roll early; he never punishes my heal at range; stop greeding after the
spin". Every N fights the strategist gets a compact, factual debrief of the last N fights (how each hit on me happened,
roll timing vs the move's strike, how my attacks went, the theory-of-mind posterior if any, and the outcome of each
past setting it chose), states hypotheses about the boss's mind, and picks the planner's high-level dials for the next
N fights from a fixed menu. It sees numbers the agent computed, never the simulator.
"""
from __future__ import annotations

import json, os, re, subprocess
from collections import Counter, defaultdict

MENU = {
    "LP_LATEROLL": ([0.0, 0.3, 0.4, 0.5, 0.6], "never roll earlier than this many seconds before the move's learned strike time (0 = no limit)"),
    "LP_RISK": ([1.5, 2.5, 4.0], "weight on expected damage taken vs damage dealt when planning (higher = more cautious)"),
    "LP_MAXCHAIN": ([1, 2, 3], "max attacks per opening before resetting"),
    "LP_SPACE": ([2.5, 3.2, 4.0], "distance (m) kept from the boss while waiting for an opening"),
    "LP_C_ROLL": ([4.0, 8.0, 12.0], "fixed cost per roll (higher = fewer, more deliberate rolls)"),
}
DEFAULT = {"LP_LATEROLL": 0.0, "LP_RISK": 2.5, "LP_MAXCHAIN": 2, "LP_SPACE": 3.2, "LP_C_ROLL": 8.0}


class Debrief:
    """Per-fight event collector, filled from the agent's observation stream."""

    def __init__(self, move_ids=None):
        self.move_ids = move_ids if move_ids is not None else {}
        self.hits = []          # (move, my action, lead s to strike at my last roll or None, distance)
        self.rolls = []         # (move, lead s, caught)
        self.atks = []          # (landed, traded)
        self._pend = []

    def step(self, oo, op, names, wm, act_name):
        if op is None: return
        if oo["boss_anim"] not in names: names.update({v: k for k, v in self.move_ids.items()})
        mv = names.get(oo["boss_anim"], str(oo["boss_anim"]))
        if oo["player_hp"] < op["player_hp"] - 0.5 and act_name(op["player_act"]) != "heal":
            d = float(((oo["player_xy"] - oo["boss_xy"]) ** 2).sum() ** 0.5)
            self.hits.append((mv, act_name(op["player_act"]), round(d, 1)))
            for p in self._pend: p["hit"] = 1
        if act_name(oo["player_act"]) in ("roll", "light", "heavy") and (oo["player_act"] != op["player_act"] or oo["player_act_t"] < op["player_act_t"]):
            c = wm.cur; lead = None
            if c is not None and c.get("ta"):
                st = wm.strike_ta(c["a"])
                if st is not None: lead = round((st - c["ta"][-1]) * wm.dt / 30.0, 2)
            self._pend.append(dict(kind=act_name(oo["player_act"]), mv=mv, lead=lead, n=0, hit=0, dmg=0, bhp=op["boss_hp"]))
        keep = []
        for p in self._pend:
            p["n"] += 1
            if p["n"] >= 8:          # 8 steps of 0.1 s
                if p["kind"] == "roll": self.rolls.append((p["mv"], p["lead"], p["hit"]))
                else: self.atks.append((p["bhp"] - oo["boss_hp"] > 0.5, p["hit"]))
            else: keep.append(p)
        self._pend = keep

    def summary(self):
        hm = Counter((m, a) for m, a, _ in self.hits)
        rb = defaultdict(lambda: [0, 0])
        for m, lead, caught in self.rolls:
            b = "unknown" if lead is None else ("late(<0.2s)" if lead < 0.2 else "mid(0.2-0.5s)" if lead < 0.5 else "early(>0.5s)")
            rb[(m, b)][0] += 1; rb[(m, b)][1] += caught
        return dict(hits_on_me={f"{m} while {a}": n for (m, a), n in hm.most_common(8)},
                    rolls_by_move_timing={f"{m} {b}": f"hit within 0.8 s after the roll in {v[1]} of {v[0]}" for (m, b), v in sorted(rb.items())},
                    my_attacks=dict(n=len(self.atks), landed=sum(l for l, _ in self.atks), i_got_hit_within_0_8s=sum(t for _, t in self.atks)))


def merge(sums):
    out = dict(hits_on_me=Counter(), rolls=defaultdict(lambda: [0, 0]), atk=Counter())
    for s in sums:
        out["hits_on_me"].update(s["hits_on_me"])
        for k, v in s["rolls_by_move_timing"].items():
            w = v.split(); c, n = int(w[-3]), int(w[-1]); out["rolls"][k][0] += n; out["rolls"][k][1] += c
        out["atk"].update(s["my_attacks"])
    return dict(hits_on_me=dict(out["hits_on_me"].most_common(10)),
                rolls_by_move_timing={k: f"hit within 0.8 s after the roll in {v[1]} of {v[0]}" for k, v in sorted(out["rolls"].items()) if v[0] >= 2},
                my_attacks=dict(out["atk"]))


PROMPT = """You are coaching an AI player through a souls-like boss fight (third-person melee, dodge-roll with
invincibility frames, light/heavy attacks, stamina, limited heals). Between attempts, reason like an experienced
player: form hypotheses about how this boss thinks (its timing, delays, whether it reacts to the player's rolls, what
it punishes) from the evidence, then choose the AI's high-level dials for the next {n} fights.

Dials (choose one value each from the allowed list):
{menu}

History of your previous choices and what happened (damage = fraction of boss HP removed, 1.0 = win):
{history}

Debrief of the last {n} fights with the current dials {cur}:
outcomes: {outcomes}
{debrief}
(Roll timing buckets = how long before the move's learned strike time the roll was pressed; "hit within 0.8 s after
the roll" counts failures. Moves are the boss's animation names.)
{tom}
Answer with ONLY a JSON object: {{"hypotheses": ["...", "..."], "reasoning": "one or two sentences", "dials": {{"LP_LATEROLL": x, "LP_RISK": x, "LP_MAXCHAIN": x, "LP_SPACE": x, "LP_C_ROLL": x}}}}"""


def ask(n, history, cur, outcomes, debrief, tom=None, timeout=300):
    menu = "\n".join(f"- {k}: {v[0]}  ({v[1]})" for k, v in MENU.items())
    hist = "\n".join(f"- fights {h['fights']}: dials {h['dials']} -> mean damage {h['dmg']:.2f}, wins {h['wins']}" for h in history) or "- none yet"
    t = f"Theory-of-mind posterior (which previously fought boss this one resembles): {tom}" if tom else ""
    p = PROMPT.format(n=n, menu=menu, history=hist, cur=cur, outcomes=outcomes, debrief=json.dumps(debrief, indent=1), tom=t)
    try:
        out = subprocess.run(["claude", "-p", p], capture_output=True, text=True, timeout=timeout, cwd="/tmp").stdout
        j = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
    except Exception as e:
        return dict(error=str(e)[:200], dials=dict(cur)), p
    d = dict(cur)
    for k, (vals, _) in MENU.items():
        v = j.get("dials", {}).get(k)
        try:
            v = float(v); d[k] = min(vals, key=lambda x: abs(x - v))
        except Exception: pass
    j["dials"] = d
    return j, p
