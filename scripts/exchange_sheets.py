"""H24b: exchange sheets for the visual coach. The old visual critic saw 12 frames spread over a whole fight, so it
could judge where the agent stood but never what happened in an exchange: it missed swings passing through a player
standing close and rolls pressed after the blade was already moving (Aryan, Dec 1). This cuts the fight video into
exchanges (each boss swing that came near me, every hit I took, every roll) and lays out 5 frames per exchange
(-0.6, -0.3, strike, +0.15, +0.4 s around the swing's strike), each stamped with telemetry: distance, time to strike,
my state and what happened.
usage: python scripts/exchange_sheets.py VIDEO.avi TRACE.jsonl OUTDIR [--max 8]"""
import json, os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw

vid, tr, out = sys.argv[1:4]; MAX = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 8
R = [json.loads(l) for l in open(tr)]
for i, r in enumerate(R): r["frame"] = 3 * (i + 1)          # each step renders 3 frames (movie mode, 30 fps)
# exchanges: the step of each swing's strike (si crosses 0), scored by interest
ex = []
for i in range(1, len(R)):
    a, b = R[i - 1], R[i]
    if a["si"] > 0 >= b["si"] or (a["si"] < 50 and b["si"] < a["si"] - 5):
        w = R[i - 1:i + 8]; hit = any("hit_taken" in x["ev"] for x in w); dod = any("dodged" in x["ev"] for x in w)
        roll = next((x["si"] for x in R[max(0, i - 15):i + 3] if x["me"] == "roll" and x["pt"] <= 3 and x["si"] < 50), None)
        score = 3 * hit + 1.5 * (b["d"] < 2.5 and not hit and not dod) + 1 * (roll is not None) + 0.5 * dod
        ex.append(dict(i=i, hit=hit, dodged=dod, roll=roll, d=b["d"], boss=b["boss"], score=score))
ex = sorted(ex, key=lambda e: -e["score"])[:MAX]; ex.sort(key=lambda e: e["i"])
cap = cv2.VideoCapture(vid); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
def frame(k):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, k))); ok, f = cap.read()
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((384, 216)) if ok else Image.new("RGB", (384, 216))
os.makedirs(out, exist_ok=True); paths = []
for j, e in enumerate(ex):
    sheet = Image.new("RGB", (384 * 5, 216 + 40), (20, 20, 20)); dr = ImageDraw.Draw(sheet)
    res = "HIT ME" if e["hit"] else "dodged (i-frames)" if e["dodged"] else "no contact"
    rl = f"roll pressed {e['roll']:+.2f}s before strike" if e["roll"] is not None else "no roll"
    dr.text((8, 4), f"exchange {j + 1}: boss {e['boss']}, distance at strike {e['d']:.1f} m, {rl}, result: {res}", fill=(255, 255, 255))
    for c, off in enumerate([-6, -3, 0, 2, 4]):
        k = min(len(R) - 1, max(0, e["i"] + off)); r = R[k]
        sheet.paste(frame(r["frame"]), (384 * c, 40))
        dr.text((384 * c + 6, 44), f"{off * 0.1:+.1f}s d={r['d']:.1f} strike_in={r['si']:+.2f}", fill=(255, 255, 0))
        dr.text((384 * c + 6, 58), f"me: {r['me']} {r['pt']}  hp {r['hp']} {','.join(r['ev'])}", fill=(255, 255, 0))
    p = os.path.join(out, f"exchange_{j + 1:02d}.jpg"); sheet.save(p, quality=85); paths.append(p)
json.dump(dict(exchanges=ex, sheets=paths), open(os.path.join(out, "exchanges.json"), "w"), indent=1)
print("\n".join(paths))
