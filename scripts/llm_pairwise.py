"""Blind pairwise LLM judge: which of two 5 s snippets shows the more skilled, human-like souls player?
Order is randomised; reports how often set X is preferred over set Y (with a 95% Wilson interval).
usage: python scripts/llm_pairwise.py --x results/hl/r5 --y results/hl/base --n 24 --out results/hl/pair_r5_base.json
"""
import argparse, json, math, random, re, subprocess, concurrent.futures as cf
from llm_critic import table, snippets, facts

PROMPT = """You are an expert Dark Souls / Elden Ring coach. Below are two 5-second snippets (A and B) of players fighting
the same huge axe boss (moves slice/chop/spin/stab/leap/whirl; boss_t = seconds into the move; idle = recovering, the safe
time to punish). The knight's light attack reaches about 2.2-2.5 m and commits ~0.8 s; rolls are invincible roughly
0.07-0.47 s after the press. side = bearing relative to the boss's facing (0 front, 180 behind). act "-" = locked in an action.

A:
{a}

B:
{b}

Which snippet looks more like a skilled human player (good spacing, dodges timed to the swing, punishes recovery,
no wasted rolls or whiffs)? Answer ONLY with JSON: {{"better": "A" or "B", "why": "<short>"}}"""


def load(prefix):
    rows = []
    for s in (1, 2, 3):
        R = [json.loads(l) for l in open(f"{prefix}_s{s}.trace.jsonl")]
        for r in R: r["fight"] = (s, r["fight"])
        rows += R
    return rows


def judge(pair):
    x, y, flip = pair
    a, b = (y, x) if flip else (x, y)
    out = subprocess.run(["claude", "-p", PROMPT.replace("\n\nA:\n", facts() + "\n\nA:\n", 1).format(a=table(a), b=table(b))], capture_output=True, text=True, timeout=240, cwd="/tmp").stdout
    m = re.search(r"\{.*\}", out, re.S)
    try: ans = json.loads(m.group(0))["better"].strip().upper()
    except Exception: return None
    return (ans == "B") if flip else (ans == "A")      # True = X preferred


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--x", required=True); ap.add_argument("--y", required=True)
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = random.Random(a.seed)
    X = snippets(load(a.x), a.n, rng); Y = snippets(load(a.y), a.n, rng)
    pairs = [(X[i], Y[i], rng.random() < 0.5) for i in range(min(len(X), len(Y)))]
    with cf.ThreadPoolExecutor(4) as ex: res = [r for r in ex.map(judge, pairs) if r is not None]
    k, n = sum(res), len(res); p = k / max(1, n); z = 1.96
    lo = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n) if n else 0
    hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n) if n else 0
    out = dict(x=a.x, y=a.y, judged=n, x_preferred=k, rate=round(p, 3), ci95=[round(lo, 3), round(hi, 3)])
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))
