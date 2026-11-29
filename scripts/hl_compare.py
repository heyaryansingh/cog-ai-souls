"""Recompute human-likeness metrics from saved traces for several rounds. usage: python scripts/hl_compare.py base r1 r2 ..."""
import json, sys
sys.path.insert(0, "scripts")
from humanlike import metrics
for tag in sys.argv[1:]:
    rows, res = [], []
    for s in (1, 2, 3):
        R = [json.loads(l) for l in open(f"results/hl/{tag}_s{s}.trace.jsonl")]
        for r in R: r["fight"] = (s, r["fight"])
        rows += R
        m = json.load(open(f"results/hl/{tag}_s{s}.metrics.json")); res += [dict(outcome="win", dmg=m["dmg"])] * m["wins"] + [dict(outcome="loss", dmg=m["dmg"])] * (m["fights"] - m["wins"])
    out = metrics(rows, res); print(tag, json.dumps(out))
