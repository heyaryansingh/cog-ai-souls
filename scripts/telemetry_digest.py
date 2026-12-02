"""H24c: numeric tests of the game's rules from a per-step trace, for the visual coach. The blind test (review item 8)
showed the coach cannot see rule bugs in frames: with a no-hit pocket planted and the agent inside it half the fight,
it reported nothing about it. People find such bugs by noticing counts (I stood here 50 times and never got hit), so
the coach gets the counts:
- near swings by distance at strike: how many, how many hit me, dodged, blocked
- heals: HP before and 2.5 s after each flask (no hit taken in between)
- rolls that overlapped a strike, by roll frame at the strike: hit vs dodged
usage: python scripts/telemetry_digest.py TRACE.jsonl"""
import json, sys, collections

BANDS = [(0, 1.5), (1.5, 2.2), (2.2, 3.0), (3.0, 4.5), (4.5, 99)]

def digest(R):
    sw = collections.OrderedDict((f"{a}-{b} m", dict(swings=0, hit=0, dodged=0, blocked=0)) for a, b in BANDS)
    rolls = collections.defaultdict(lambda: dict(hit=0, dodged=0)); heals = []
    for i in range(1, len(R)):
        a, b = R[i - 1], R[i]
        if a["si"] > 0 >= b["si"] and a["seed"] == b["seed"] and abs(a["hp"] - b["hp"]) < 60:
            band = next(k for (lo, hi), k in zip(BANDS, sw) if lo <= b["d"] < hi); s = sw[band]; s["swings"] += 1
            w = R[i - 1:i + 3]; ev = {e for x in w for e in x["ev"]}
            s["hit"] += "hit_taken" in ev; s["dodged"] += "dodged" in ev; s["blocked"] += "blocked" in ev
            for x in w:                         # the step whose 3 frames held the contact, if I was rolling then
                if x["me"] == "roll" and ({"hit_taken", "dodged"} & set(x["ev"])):
                    rolls[f"roll frames {x['pt']:02d}-{x['pt'] + 2:02d}"]["hit" if "hit_taken" in x["ev"] else "dodged"] += 1
        if b["me"] == "heal" and a["me"] != "heal":
            w = R[i:i + 26]
            if not any("hit_taken" in x["ev"] for x in w) and len(w) == 26: heals.append(dict(hp_before=a["hp"], hp_after=w[-1]["hp"]))
    return dict(near_swings_by_distance=sw, rolls_overlapping_a_strike=dict(sorted(rolls.items())),
                heals_without_interruption=heals or "none in this footage")

if __name__ == "__main__":
    print(json.dumps(digest([json.loads(l) for l in open(sys.argv[1])]), indent=1))
