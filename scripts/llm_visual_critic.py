"""H19 / H24b: visual LLM coach. v1 compared 12-frame contact sheets of the agent with pro Elden Ring footage and
listed at most 6 issues as prose. It caught wall-hugging but missed what happens inside an exchange (Aryan, Dec 1:
bosses not hitting a player standing close, rolls pressed late). v2:
- also reads exchange sheets (scripts/exchange_sheets.py): 5 telemetry-stamped frames around each swing's strike;
- is open-ended: every difference from a strong human in any category, plus problems with the GAME itself;
- returns its advice as executable rules in the coach language (godot_env/llm_coach.py), which the player integrates
  with learned trust (each rule switched on/off at random, kept only if it helps): LP_COACH_RULES=<out>.
usage: python scripts/llm_visual_critic.py --agent data/critic/agent_*.jpg --pro data/critic/pro_*.jpg
         [--exchanges results/exch/x/exchange_*.jpg] --out results/critic/x.json
"""
import argparse, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from godot_env.llm_coach import CONDS, KINDS

PROMPT = """You are an expert Elden Ring coach. Use the Read tool to look at every image listed.

PRO players (real Elden Ring, top players fighting Margit / Godrick), contact sheets of 12 frames evenly spaced
through a fight (left to right, top to bottom; ignore menus):
{pros}

AI player (a souls-like arena: a knight with sword and shield vs a big axe-wielding boss, round walled courtyard
27 m across, lock-on camera behind the player), whole-fight contact sheets:
{agent}
{exch}
Review it like a coach watching tape. Do NOT limit yourself to a checklist or a fixed number of points: list every way
the AI plays differently from the pros, in any category (spacing, where it stands relative to the weapon, roll timing
and direction, greed, punish windows, healing, rhythm, camera, arena use, anything un-human), most costly first, each
with the frames that show it. Separately list anything that looks wrong with the GAME itself{game_eg}.

Then turn the advice into executable rules for the AI's planner. A rule fires when ALL its conditions hold.
Condition keys (use only these): {conds}
Action kinds: {kinds}
"prefer"/"avoid" raise/lower the planner's value of those actions by w (1 nudge .. 3 strong). The AI tests every rule
(on/off at random per fight) and keeps it only if it helps, so make rules specific. At most 8 rules.

Answer ONLY with JSON:
{{"human_score": <1-10>,
  "issues": [{{"rank": 1, "category": "...", "issue": "...", "pros_instead": "...", "evidence": "<which frames/exchanges>"}}],
  "game_issues": ["..."],
  "rules": [{{"why": "...", "when": {{...}}, "prefer": [...], "avoid": [...], "w": 1}}],
  "good": ["..."]}}"""


SPEC = ("Design rules of this game (what SHOULD happen): a roll is invincible on frames 2-14 of its 24 (knight); a flask "
        "restores 45 HP; a boss swing hits a player inside the reach of its weapon or body; boss lunges move the boss as far as "
        "the animation shows.")


def ask(agent, pros, exch=None, timeout=900, blind=False, traces=None):
    L = lambda xs: "\n".join(f"- {os.path.abspath(x)}" for x in xs)
    ex = ("\nAI exchange sheets: each row is one boss swing, 5 frames from 0.6 s before its strike to 0.4 s after, "
          "stamped with distance, time to strike, my state, HP and events (hit_taken / dodged / blocked):\n" + L(exch) + "\n") if exch else ""
    if traces:                      # H24c: counts from this footage, so rule bugs that frames cannot show are testable
        from telemetry_digest import digest
        ex += ("\nTELEMETRY: counts measured over this footage (the same fights). Compare them with the design rules; a count "
               "that breaks a rule is a GAME issue, and say so if a rule was never tested in this footage.\n" + SPEC + "\n" +
               json.dumps([digest([json.loads(l) for l in open(t)]) for t in traces], indent=1) + "\n")
    p = PROMPT.format(pros=L(pros), agent=L(agent), exch=ex, conds=json.dumps(CONDS), kinds=KINDS,
                      game_eg="" if blind else " (e.g. a swing visibly passing through the player without a hit, a boss that cannot reach a player hugging it, animations that do not match the damage)")
    out = subprocess.run(["claude", "-p", p, "--allowedTools", "Read"], capture_output=True, text=True, timeout=timeout).stdout
    try: return json.loads(re.search(r"\{.*\}", out, re.S).group(0))
    except Exception: return dict(error="unparsed", raw=out[-2000:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--agent", nargs="+"); ap.add_argument("--pro", nargs="+")
    ap.add_argument("--exchanges", nargs="*", default=None); ap.add_argument("--out"); ap.add_argument("--blind", action="store_true"); ap.add_argument("--traces", nargs="*", default=None)   # no example game bugs in the prompt (blind test)
    a = ap.parse_args(); r = ask(a.agent, a.pro, a.exchanges, blind=a.blind, traces=a.traces); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1); print(json.dumps(r, indent=1))
