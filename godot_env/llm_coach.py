"""H24: an LLM coach whose advice the player integrates as testable hypotheses (LP_COACH=N: a review every N fights).

Aryan, Dec 1: "the llm critic should be more versatile, it can't just flag a few things, and its comments should be
integrated intelligently by the player". The old critics either picked values from a fixed menu of dials (H12) or wrote
prose a human had to turn into code (H19). Here:

1. The coach watches a full replay log, the way a coach watches a video: every boss swing with where I stood, what I
   pressed and when relative to the swing's true strike, what happened (hit / dodged / blocked / whiffed / swing
   passing through me without a hit), plus where in the arena I fought, distance bands, damage taken per band, idle
   time, heals, attack outcomes, and the pros' numbers for the same quantities (Elden Ring footage). Nothing is
   pre-flagged; it is asked to find every way the play differs from a strong human, ranked, any category, and to flag
   anything that looks wrong with the GAME itself (e.g. swings that pass through the player).
2. Each piece of advice comes back as a RULE in a small language the planner can execute:
   {"when": {conditions on what the player can perceive}, "prefer": [action kinds], "avoid": [action kinds], "w": 1-3}.
   The planner adds +/- w * B * trust to the imagined value of matching candidate actions (a soft prior, like piKL),
   so advice biases choices without overriding the world model.
3. Trust is learned (the player does not just obey): every fight each rule is switched on or off at random, with
   on-probability = posterior P(rule helps) (Thompson sampling on fight reward = damage dealt + 0.3 * HP left). Rules
   whose evidence turns negative are retired; the coach sees each rule's measured effect at the next review and can
   refine, replace or drop it. Advice is a hypothesis about how to play, tested like any other.
"""
from __future__ import annotations

import json, math, os, re, subprocess
from collections import Counter, defaultdict
import numpy as np

KINDS = ["roll_away", "roll_side", "roll_toward", "attack", "heavy", "guard", "heal", "idle", "approach", "back_off", "strafe"]
CONDS = {"d_lt": "distance to boss (m) below", "d_gt": "distance above", "moves": "boss move name in list",
         "boss_attacking": "boss is mid-attack (true/false)", "strike_lt": "my estimate of seconds until the swing lands below",
         "strike_gt": "estimate of seconds until the swing lands above", "hp_lt": "my HP below (of 100)",
         "stamina_lt": "my stamina below (of 100)", "near_wall": "I am within 2.5 m of the arena wall (true/false)",
         "behind": "I am behind the boss (more than 110 deg off its facing) (true/false)",
         "boss_hp_lt": "boss HP fraction below (0-1)"}
PRO = dict(idle_frac=0.21, roll_lead_s="0.10-0.30 before the strike", close_lt2m_frac="~0.15 (pros step in to punish, then out)",
           wall_frac="<0.05", rolls_toward_or_side="most rolls go through or beside the swing, few straight back",
           punish="1-2 hits after a boss string ends, then reset", heal="at range, after a boss string ends")


def kind_of(a, nb=5):          # planner action codes: dir * 5 + button
    d, b = a // nb, a % nb
    if b == 1: return "roll_toward" if d in (1, 2, 8) else ("roll_away" if d in (5, 4, 6, 0) else "roll_side")
    if b == 2: return "attack"
    if b == 5: return "heavy"
    if b == 3: return "guard"
    if b == 4: return "heal"
    return "idle" if d == 0 else ("approach" if d == 1 else "back_off" if d == 5 else "strafe")


class Rule:
    def __init__(self, j, rid):
        self.id = rid; self.j = j; self.when = j.get("when", {}) or {}
        self.prefer = [k for k in j.get("prefer", []) if k in KINDS]; self.avoid = [k for k in j.get("avoid", []) if k in KINDS]
        self.w = float(np.clip(float(j.get("w", 1) or 1), 0.5, 3)); self.on_r = []; self.off_r = []; self.fires = 0
        self.retired = False; self.active = True

    def match(self, f):
        w = self.when
        try:
            if "d_lt" in w and not f["d"] < float(w["d_lt"]): return False
            if "d_gt" in w and not f["d"] > float(w["d_gt"]): return False
            if "moves" in w and w["moves"] and f["move"] not in w["moves"]: return False
            if "boss_attacking" in w and bool(w["boss_attacking"]) != f["attacking"]: return False
            if "strike_lt" in w and not (f["strike"] is not None and f["strike"] < float(w["strike_lt"])): return False
            if "strike_gt" in w and not (f["strike"] is not None and f["strike"] > float(w["strike_gt"])): return False
            if "hp_lt" in w and not f["hp"] < float(w["hp_lt"]): return False
            if "stamina_lt" in w and not f["stamina"] < float(w["stamina_lt"]): return False
            if "near_wall" in w and bool(w["near_wall"]) != f["near_wall"]: return False
            if "behind" in w and bool(w["behind"]) != f["behind"]: return False
            if "boss_hp_lt" in w and not f["boss_hp"] < float(w["boss_hp_lt"]): return False
        except (TypeError, ValueError): return False
        return True

    def effect(self):
        """Posterior mean and sd of reward(on) - reward(off) (Gaussian, prior sd 0.3 on the difference)."""
        def ms(x): return (np.mean(x), np.var(x) / len(x) if len(x) > 1 else 0.1) if x else (0.0, 0.1)
        (m1, v1), (m0, v0) = ms(self.on_r), ms(self.off_r)
        pv = 0.09; v = v1 + v0 + 0.02; post_v = 1 / (1 / pv + 1 / v); post_m = post_v * ((m1 - m0) / v)
        return post_m, math.sqrt(post_v)

    def p_helps(self):
        m, s = self.effect(); return 0.5 * (1 + math.erf(m / (s * math.sqrt(2))))

    def summary(self):
        m, s = self.effect()
        return dict(id=self.id, rule=self.j, fights_on=len(self.on_r), fights_off=len(self.off_r), fired_steps=self.fires,
                    effect_on_reward=round(m, 3), sd=round(s, 3), p_helps=round(self.p_helps(), 2), retired=self.retired)


class Coach:
    def __init__(self, n, names, log_path=None, B=None):
        self.n = n; self.names = names; self.rules = []; self.next_id = 1; self.B = B if B is not None else float(os.environ.get("LP_COACH_B", 1.5))
        self.rng = np.random.default_rng(int(os.environ.get("LP_COACH_SEED", 0))); self.reviews = []
        self.log = open(log_path, "a") if log_path else None; self.reset_log()
        if os.environ.get("LP_COACH_RULES"):          # rules from an offline (visual) review, integrated the same way
            for j in json.load(open(os.environ["LP_COACH_RULES"])).get("rules", []): self._add(j)

    def _add(self, j):
        r = Rule(j, self.next_id); self.next_id += 1
        if r.prefer or r.avoid: self.rules.append(r)

    # ---- per fight -------------------------------------------------------------------------------------------
    def start_fight(self):
        for r in self.rules:
            if r.retired: r.active = False; continue
            p = float(np.clip(r.p_helps(), 0.15, 0.9))        # explore both arms while evidence is thin
            r.active = bool(self.rng.random() < p)

    def end_fight(self, res):
        rew = res["dmg"] + 0.3 * res["player_hp"] / 100.0
        for r in self.rules:
            if r.retired: continue
            (r.on_r if r.active else r.off_r).append(rew)
            if len(r.on_r) >= 4 and len(r.off_r) >= 3 and r.p_helps() < 0.1: r.retired = True

    # ---- planner hook ----------------------------------------------------------------------------------------
    def bias(self, f, acts, nb=5):
        out = np.zeros(len(acts))
        for r in self.rules:
            if not r.active or r.retired or not r.match(f): continue
            r.fires += 1
            tr = 0.5 + r.p_helps()                             # trust grows with evidence that the rule helps
            for i, a in enumerate(acts):
                k = kind_of(a, nb)
                if k in r.prefer: out[i] += r.w * self.B * tr
                if k in r.avoid: out[i] -= r.w * self.B * tr
        return out

    # ---- replay log (true game state, as a coach watching the video would see it) ----------------------------
    def reset_log(self):
        self.swings = []; self.cur = None; self.steps = 0; self.dband = Counter(); self.took_band = Counter(); self.wall = 0
        self.idle = 0; self.free = 0; self.kinds = Counter(); self.atk = Counter(); self.heals = []; self.outcomes = []
        self.pend_atk = []

    def step(self, p, o, a, acts_ok=True):
        if p is None: return
        self.steps += 1
        bxy, pxy = np.array(p["boss_xy"]), np.array(p["player_xy"]); d = float(np.linalg.norm(bxy - pxy))
        band = "<2m" if d < 2 else "2-3.5m" if d < 3.5 else "3.5-6m" if d < 6 else ">6m"
        self.dband[band] += 1; self.wall += float(np.linalg.norm(pxy)) > 11.0
        took = max(0.0, p["player_hp"] - o["player_hp"]); self.took_band[band] += took if p["player_state"] != "heal" else 0
        if p["free"]:
            self.free += 1; k = kind_of(a); self.kinds[k] += 1; self.idle += k == "idle"
            if k == "heal": self.heals.append(dict(d=round(d, 1), boss=p["boss_move"]))
            if k in ("attack", "heavy"): self.pend_atk.append([k, round(d, 1), p["boss_hp"], 0, 0])
        for q in self.pend_atk: q[3] += 1; q[4] += took
        for q in [q for q in self.pend_atk if q[3] >= 9]:
            self.atk[(q[0], "landed" if o["boss_hp"] < q[2] else "whiffed", "hit_back" if q[4] > 0 else "safe")] += 1
        self.pend_atk = [q for q in self.pend_atk if q[3] < 9]
        # one record per boss swing (attack instance)
        ser = p.get("boss_serial"); attacking = p["boss_move"] not in ("idle", "walk", "strafe", "stunned")
        if attacking and (self.cur is None or self.cur["serial"] != ser):
            self._close(); self.cur = dict(serial=ser, move=p["boss_move"], d_start=round(d, 1), d_strike=None, my=[],
                                            roll_lead=None, roll_kind=None, result="no contact", took=0.0)
        if self.cur is not None and attacking:
            si = p.get("strike_in", 99)
            if self.cur["d_strike"] is None and si <= 0: self.cur["d_strike"] = round(d, 1)
            if p["free"] and a % 5 != 0:
                k = kind_of(a); self.cur["my"].append(f"{k}@{si:+.2f}s")
                if k.startswith("roll") and self.cur["roll_lead"] is None: self.cur["roll_lead"] = round(si, 2); self.cur["roll_kind"] = k
            ev = o.get("events", {})
            if "hit_taken" in ev: self.cur["result"] = "hit me"; self.cur["took"] += took
            elif "dodged" in ev and self.cur["result"] == "no contact": self.cur["result"] = "dodged (i-frames)"
            elif "blocked" in ev and self.cur["result"] == "no contact": self.cur["result"] = "blocked"
        elif self.cur is not None and not attacking: self._close()

    def _close(self):
        if self.cur is None: return
        c = self.cur
        if c["result"] == "no contact" and c["d_strike"] is not None and c["d_strike"] < 2.5: c["result"] = "no contact although I stood within 2.5 m at the strike"
        self.swings.append(c); self.cur = None

    def end_fight_log(self, res):
        self._close(); self.outcomes.append(f"dmg {res['dmg']:.2f} {res['outcome']} hp_left {res['player_hp']:.0f}")

    def digest(self):
        S = self.swings; F = max(1, self.free); T = max(1, self.steps)
        by_move = defaultdict(Counter)
        for s in S: by_move[s["move"]][s["result"]] += 1
        rl = [s["roll_lead"] for s in S if s["roll_lead"] is not None and -1 < s["roll_lead"] < 2]
        hist = Counter("late (blade already moving, <0.07s)" if x < 0.07 else "good (0.07-0.35s)" if x < 0.35 else
                       "early (0.35-0.6s)" if x < 0.6 else "very early (>0.6s)" for x in rl)
        caught = Counter((("late" if s["roll_lead"] < 0.07 else "good" if s["roll_lead"] < 0.35 else "early"), s["result"] == "hit me")
                         for s in S if s["roll_lead"] is not None and -1 < s["roll_lead"] < 2)
        idx = self.rng.permutation(len(S))[:40]
        sample = [S[i] for i in sorted(idx)]
        return dict(
            outcomes=self.outcomes, n_swings=len(S),
            swing_results_by_move={m: dict(c) for m, c in by_move.items()},
            roll_timing_hist=dict(hist), roll_caught={f"{k[0]} roll, {'caught' if k[1] else 'safe'}": v for k, v in caught.items()},
            roll_directions=dict(Counter(s["roll_kind"] for s in S if s["roll_kind"])),
            time_by_distance={k: round(v / T, 3) for k, v in self.dband.items()},
            damage_taken_by_distance={k: round(v) for k, v in self.took_band.items()},
            wall_time_frac=round(self.wall / T, 3), idle_frac=round(self.idle / F, 3),
            action_mix={k: round(v / F, 3) for k, v in self.kinds.most_common()},
            my_attacks={" ".join(k): v for k, v in self.atk.most_common()}, heals=self.heals[:12],
            swing_log_sample=sample)

    # ---- review ----------------------------------------------------------------------------------------------
    def review(self, fights_label, images=None, timeout=420):
        dg = self.digest()
        prev = [r.summary() for r in self.rules]
        p = PROMPT.format(digest=json.dumps(dg, indent=1, default=str), pro=json.dumps(PRO, indent=1), rules=json.dumps(prev, indent=1),
                          conds=json.dumps(CONDS, indent=1), kinds=KINDS, imgs=("Also look at these frames with the Read tool:\n" +
                          "\n".join(f"- {x}" for x in images)) if images else "")
        try:
            out = subprocess.run(["claude", "-p", p] + (["--allowedTools", "Read"] if images else []), capture_output=True, text=True,
                                 timeout=timeout, cwd="/tmp").stdout
            j = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
        except Exception as e:
            j = dict(error=str(e)[:300])
        for rid in j.get("retire", []) or []:      # honoured only once the rule has some evidence both ways
            for r in self.rules:
                if r.id == rid and len(r.on_r) >= 3 and len(r.off_r) >= 3: r.retired = True
        for rj in j.get("rules", []) or []:
            if isinstance(rj, dict): self._add(rj)
        rec = dict(fights=fights_label, digest=dg, reply=j, rules_after=[r.summary() for r in self.rules])
        self.reviews.append(rec)
        if self.log: self.log.write(json.dumps(rec, default=str) + "\n"); self.log.flush()
        self.reset_log()
        return j


PROMPT = """You are an expert souls-like coach (Elden Ring / Dark Souls level) reviewing replays of an AI player
fighting a big axe boss (third-person melee; the player has a sword, dodge-roll with invincibility from 0.07 s to 0.47 s
after the press, guard, light/heavy attacks, stamina, a few heals). Your job is to make it play like a strong human.

REPLAY DIGEST (true game state, as if you watched the video). In the swing log, "my" lists what I pressed during each
boss swing with the time relative to the swing becoming active (+0.30s = pressed 0.3 s before the blade starts moving,
negative = after it started). results: hit me / dodged / blocked / no contact.
{digest}

PRO REFERENCE (Elden Ring footage, same quantities):
{pro}

RULES ALREADY IN PLAY, each switched on or off at random per fight, with its measured effect on reward
(reward = boss damage fraction + 0.3 * my HP left fraction; p_helps = posterior probability it helps):
{rules}
{imgs}
Do a thorough review. Do NOT limit yourself to a checklist: find every way this play differs from a strong human,
in any category (timing, spacing, positioning, roll direction, greed, punish windows, healing, stamina, reading of
specific moves, rhythm, arena use, anything else), ranked by how much it costs. Also flag anything that looks wrong
with the GAME itself rather than the player (for example a swing that passes through a player standing close without
hitting, or a boss that cannot hit a player hugging it) under "game_issues".

Then turn your advice into executable rules. A rule fires when ALL of its conditions hold; conditions available
(use only these keys): {conds}
Action kinds: {kinds}
A rule raises (prefer) or lowers (avoid) the planner's value of those action kinds by w (1 = nudge, 3 = strong). The
player tests each rule and keeps it only if it helps, so be specific and give at most 6 new rules. Retire or replace
rules whose measured effect is clearly negative; keep the ones that help. Effects are noisy (one fight
changes them by ~0.05): a rule needs at least 3 fights on and 3 off before its effect means anything, and the player
ignores retirements before that. If a condition never fires (see fired_steps), fix the condition, e.g. the player's
strike-time estimate is missing for moves it believes cannot hit it.

Answer ONLY with JSON:
{{"human_score": <1-10>,
  "issues": [{{"rank": 1, "category": "...", "issue": "...", "evidence": "<numbers from the digest>", "pro_instead": "..."}}],
  "game_issues": ["..."],
  "rules": [{{"why": "...", "when": {{...}}, "prefer": [...], "avoid": [...], "w": 1}}],
  "retire": [<rule ids>]}}"""
