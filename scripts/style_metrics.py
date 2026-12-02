"""H31b: style metrics from a per-step trace (LP_TRACE or rl_generalist --trace), to compare against how people play.
trade   = share of boss swings that came near (d<3 m at strike) where I was attacking/healing in the 0.6 s before strike
hit     = share of near swings that hit me;  dodge = share dodged by a roll;  heal_in_range = heals started within 3 m of
          a boss that is mid-swing;  roll_lead = median seconds before strike that rolls were pressed (pros ~0.2-0.4 s).
usage: python scripts/style_metrics.py TRACE.jsonl [...]"""
import json, sys, numpy as np

def metrics(R):
    near = trade = hit = dod = 0; leads = []; heals = heal_bad = 0
    for i in range(1, len(R)):
        a, b = R[i - 1], R[i]
        if b["me"] == "heal" and a["me"] != "heal":
            heals += 1; heal_bad += b["d"] < 3 and b["si"] < 1.0
        if a["si"] > 0 >= b["si"] and b["d"] < 3:
            near += 1; pre = R[max(0, i - 6):i]
            trade += any(x["me"] in ("light", "heavy", "heal") for x in pre)
            w = R[i - 1:i + 4]; hit += any("hit_taken" in x["ev"] for x in w); dod += any("dodged" in x["ev"] for x in w)
            r = next((x for x in R[max(0, i - 8):i + 1] if x["me"] == "roll" and x["pt"] <= 3), None)
            if r: leads.append(r["si"])
    f = lambda x: round(x / max(near, 1), 2)
    return dict(near_swings=near, trade=f(trade), hit=f(hit), dodge=f(dod), roll_lead=round(float(np.median(leads)), 2) if leads else None,
                heals=heals, heal_in_range=round(heal_bad / max(heals, 1), 2))

if __name__ == "__main__":
    for p in sys.argv[1:]: print(p, json.dumps(metrics([json.loads(l) for l in open(p)])))
