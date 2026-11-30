"""How far each player's statistics are from real Elden Ring players (footage, scripts/footage_player.py).

usage: python scripts/human_gap.py base r6f expertfit ...   (reads results/hl/footage_stats.json)
Rates are normalised per boss strike, because bosses differ in tempo. gap = mean |log(x / human)| over the features
(0 = human; 0.69 = off by 2x on average).
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from footage_player import sim_stats

FEATS = ["rolls_per_strike", "attacks_per_strike", "roll_lead_s", "punish_delay_s", "attacks_per_opening", "idle_openings", "idle_frac"]


def feats(S, idle=None):
    return dict(rolls_per_strike=S["rolls_per_strike"], attacks_per_strike=S["attacks_per_min"] / max(S["strikes_per_min"], 1e-6),
                roll_lead_s=S["roll_lead_s"]["median"], punish_delay_s=S["punish_delay_s"]["median"],
                attacks_per_opening=S["attacks_per_opening"]["mean"], idle_openings=S["attacks_per_opening"]["zero_frac"],
                idle_frac=idle if idle is not None else S.get("player_state_frac", {}).get("idle"))


def idle_frac(tag):
    import glob
    n = k = 0
    for fn in glob.glob(f"results/hl/{tag}_s[0-9].trace.jsonl"):
        for l in open(fn):
            r = json.loads(l)
            if r.get("free") and r.get("act", "-") != "-": n += 1; k += r["act"] in ("none", "guard")
    return k / max(1, n)


if __name__ == "__main__":
    H = json.load(open("results/hl/footage_stats.json"))
    # footage idle share among labelled fighting frames (unknown excluded)
    ps = {k: v for k, v in H["player_state_frac"].items() if k not in ("unknown",)}
    h = feats(H, idle=(ps.get("idle", 0) + ps.get("guard", 0)) / sum(ps.values()))
    print("human", json.dumps({k: round(v, 2) for k, v in h.items()}))
    out = {"human": h}
    for tag in sys.argv[1:]:
        f = feats(sim_stats(tag), idle=idle_frac(tag))
        gap = float(np.mean([abs(np.log(max(f[k], 0.02) / max(h[k], 0.02))) for k in FEATS]))
        out[tag] = dict(f, gap=round(gap, 3))
        print(tag, json.dumps({k: round(v, 2) for k, v in out[tag].items()}))
    json.dump(out, open("results/hl/human_gap.json", "w"), indent=1)
