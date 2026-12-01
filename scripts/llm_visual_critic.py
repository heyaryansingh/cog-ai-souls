"""H19: visual LLM critic. The text critic (llm_critic.py) only saw per-step numbers (distance, bearing, inputs), so it
could never notice WHERE in the arena the agent fights; Aryan spotted wall-hugging by eye in one video. This critic
looks at pictures: contact sheets (12 frames, evenly spaced) of the agent's fight next to sheets of pro players'
Elden Ring fights, and lists the visible differences a coach would point out, ranked, each with a concrete fix.
usage: python scripts/llm_visual_critic.py --agent data/critic/agent_*.jpg --pro data/critic/pro_*.jpg --out results/critic/x.json
"""
import argparse, json, os, re, subprocess

PROMPT = """You are an expert Elden Ring coach. Use the Read tool to look at these contact sheets (each is 12 frames
evenly spaced through one fight, left to right, top to bottom; ignore menus and end screens).

PRO players (real Elden Ring, top players fighting Margit / Godrick):
{pros}

AI player (a simplified souls-like arena: a knight with sword and shield vs a big axe-wielding skeleton boss, round
walled courtyard 27 m across, lock-on camera behind the player):
{agent}

Compare the AI to the pros on everything you can SEE: where in the arena they fight (open ground vs walls/corners),
distance to the boss, which side of the boss they stand on, camera framing, how often they are mid-dodge or mid-attack,
movement and rhythm, use of space, anything that makes the AI look un-human. Judge only behaviour the AI could change
(not the art style). Answer ONLY with JSON:
{{"human_score": <1-10, how much the AI plays like the pros>,
  "issues": [{{"rank": 1, "issue": "<what the AI does>", "pros_instead": "<what the pros do>", "evidence": "<which frames>",
              "fix": "<a concrete change to the AI's decision rule or cost>"}}],
  "good": ["<things the AI already does like a pro>"]}}
At most 6 issues, most important first."""


def ask(agent, pros, timeout=600):
    p = PROMPT.format(pros="\n".join(f"- {os.path.abspath(x)}" for x in pros), agent="\n".join(f"- {os.path.abspath(x)}" for x in agent))
    out = subprocess.run(["claude", "-p", p, "--allowedTools", "Read"], capture_output=True, text=True, timeout=timeout).stdout
    try: return json.loads(re.search(r"\{.*\}", out, re.S).group(0))
    except Exception: return dict(error="unparsed", raw=out[-2000:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--agent", nargs="+"); ap.add_argument("--pro", nargs="+"); ap.add_argument("--out")
    a = ap.parse_args(); r = ask(a.agent, a.pro); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1); print(json.dumps(r, indent=1))
