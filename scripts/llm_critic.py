"""LLM critic: cut fight traces into 5 s snippets and ask Claude (headless `claude -p`) what a skilled souls player
would not have done. Aggregates the flagged issues into counts per category.

usage: python scripts/llm_critic.py results/hl/base_s1.trace.jsonl [...] --out results/hl/base.critique.json [--n 12]
"""
import argparse, collections, concurrent.futures as cf, json, os, random, re, subprocess

CATS = ["whiff_out_of_range", "greedy_attack_into_swing", "no_dodge", "panic_roll_early", "late_roll", "standing_still",
        "no_spacing_or_strafing", "missed_punish", "unsafe_heal", "pointless_roll", "other"]

RUBRIC = """You are an expert Dark Souls / Elden Ring coach reviewing a 5-second snippet of an AI player fighting a boss.
Game facts: the player is a knight with a sword (light attack lands only within about 2.2 m and commits it for ~0.8 s;
roll has invincibility frames 2-14 of 24 at 30 fps, i.e. roughly 0.07-0.47 s after pressing). The boss is a huge
axe skeleton: moves slice/chop/spin/stab/leap/whirl; `boss_t` is how far into the move it is (seconds of animation);
`idle` means it is recovering between strings (the safe time to punish). `side` is the player's bearing in degrees
relative to the boss's facing (0 = in front, +/-180 = behind). `act` is the player's input at that 0.1 s step
("-" = locked in an action), `took`/`dealt` are damage taken/dealt that step.

Snippet (one row per 0.1 s):
{table}

List what a skilled human would NOT have done here. Answer ONLY with JSON:
{{"score": <1-10 how human/skilled this looks>, "issues": [{{"cat": one of {cats}, "t": <row time>, "why": "<short>"}}]}}
Use at most 4 issues; an empty list is fine if the play looks good."""


# critic v2 (CRITIC_V2=1): what a human sees on screen but the trace table does not show, i.e. when each swing is
# actually dangerous. v1 critics flagged every hit during a move's recovery as "attacking into the swing".
FACTS = """
Strike windows (boss_t, seconds into the move's animation): slice 0.37-0.44, chop 0.68-0.85,
spin 0.60-1.30, stab 0.03-0.43, leap lands at ~0.78, whirl 0.00-0.67. Before the window the move is winding up; after it
the boss is RECOVERING, and hitting it then is a correct punish (not greedy) unless the next move of its string is
already starting. A well-timed roll is pressed just before the strike window, not during the wind-up's start."""


def facts():
    return FACTS if os.environ.get("CRITIC_V2") == "1" else ""


def table(rows):
    t0 = rows[0]["t"]; out = ["t   dist side boss@t        me        act            took dealt"]
    for r in rows:
        out.append(f"{(r['t'] - t0) / 30:4.1f} {r['d']:4.1f} {r['side']:4d} {r['boss'] + '@' + str(r['boss_t']):<14} {r['me']:<9} {r['act']:<14} {r['took']:4d} {r['dealt']:4d}")
    return "\n".join(out)


def snippets(rows, n, rng, L=50):
    by = collections.defaultdict(list)
    for r in rows: by[r["fight"]].append(r)
    cands = []
    for f, R in by.items():
        for i in range(0, max(1, len(R) - L), L // 2): cands.append(R[i:i + L])
    hot = [c for c in cands if any(r["took"] for r in c) or any(r["act"].endswith(("light", "heavy")) for r in c)]
    rng.shuffle(hot); rng.shuffle(cands)
    pick = hot[: (2 * n) // 3]; pick += [c for c in cands if c not in pick][: n - len(pick)]
    return pick


def ask(snip):
    prompt = RUBRIC.replace("Snippet (one row", facts().strip() + "\n\nSnippet (one row").format(table=table(snip), cats=CATS)
    try:
        out = subprocess.run(["claude", "-p", prompt], capture_output=True, text=True, timeout=240, cwd="/tmp").stdout
        m = re.search(r"\{.*\}", out, re.S); return json.loads(m.group(0)) if m else None
    except Exception:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("traces", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed); snips = []
    for p in a.traces:
        rows = [json.loads(l) for l in open(p)]; snips += snippets(rows, a.n // len(a.traces) or 1, rng)
    with cf.ThreadPoolExecutor(4) as ex: answers = list(ex.map(ask, snips))
    cnt = collections.Counter(); scores = []; notes = []
    for s, ans in zip(snips, answers):
        if not ans: continue
        scores.append(ans.get("score", 0))
        for it in ans.get("issues", []):
            cnt[it.get("cat", "other")] += 1; notes.append(dict(fight=s[0]["fight"], cat=it.get("cat"), why=it.get("why")))
    res = dict(snippets=len(snips), answered=len(scores), mean_score=round(sum(scores) / max(1, len(scores)), 2),
               issues=dict(cnt.most_common()), notes=notes)
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "notes"}))
