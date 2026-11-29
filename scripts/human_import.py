"""Import a human play trace (godot_arena mode=human) into results/hl/ so every analysis script treats it like a round.

usage: python scripts/human_import.py path/to/human_trace.jsonl [--tag human]
Fights are split across three pseudo-seeds (s1..s3) to match the agent rounds' file layout.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from humanlike import metrics

ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("--tag", default="human"); a = ap.parse_args()
R = [json.loads(l) for l in open(a.trace) if l.strip()]
rows = [r for r in R if not r.get("summary")]; summ = {r["fight"]: r for r in R if r.get("summary")}
fights = sorted({r["fight"] for r in rows if r["fight"] in summ})       # only finished fights
for s in (1, 2, 3):
    fs = fights[s - 1::3]
    rr = [r for r in rows if r["fight"] in fs]
    res = [dict(outcome=summ[f]["outcome"], dmg=summ[f]["dmg"]) for f in fs]
    with open(f"results/hl/{a.tag}_s{s}.trace.jsonl", "w") as f:
        for r in rr: f.write(json.dumps(r) + "\n")
    json.dump(metrics(rr, res) if rr else {}, open(f"results/hl/{a.tag}_s{s}.metrics.json", "w"), indent=1)
print(len(fights), "fights imported as", a.tag)
