"""Top-down replay of recorded fights (from record_fights.py): every frame of the scored fight, 30 fps, with the boss's
true attack area while it swings, agent and boss states, HP/stamina/flasks. Writes an mp4 through ffmpeg.
usage: python presentation/render_2d.py rec.npz --env 3 --fight 0 --out video.mp4 [--title ...]"""
import argparse, math, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(); ap.add_argument("rec"); ap.add_argument("--env", type=int, required=True); ap.add_argument("--fight", type=int, default=0)
ap.add_argument("--out", required=True); ap.add_argument("--title", default=""); ap.add_argument("--footer", default="network alone (final_c), no scripted moves"); ap.add_argument("--still", default=""); ap.add_argument("--speed", type=float, default=1.0)
a = ap.parse_args()
R = np.load(a.rec); X = R[f"fight{a.fight}"][:, a.env]; e = a.env
reach, arc, ring, arena = R["reach"][e], R["arc"][e], R["ring"][e], float(R["arena"][e])
won = bool(R["wins"][a.fight][e]); bid = int(R["ids"][e])
# columns
PX, PY, PYAW, PST, PT, PHP, PSTA, PFL, BX, BY, BYAW, BST, BSEG, BMV, BHP, BSEGT, DONE = range(17)
end = int(np.argmax(X[:, DONE] > 0)) + 45 if (X[:, DONE] > 0).any() else len(X); X = X[:min(end, len(X))]
W, H, M = 720, 860, 40; S = (W - 2 * M) / (2 * arena); cx, cy = W / 2, 140 + (W - 2 * M) / 2
f_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20); f_r = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
PSN = ["idle", "ROLL", "light attack", "HEAVY attack", "guard", "drinking flask", "staggered", "dead"]
PSC = [(235, 235, 235), (60, 200, 255), (120, 220, 120), (40, 160, 70), (240, 210, 60), (255, 120, 200), (150, 150, 150), (60, 60, 60)]
BSN = {0: "stalking", 2: "recovering", 3: "posture broken", 4: "dead"}; SEGN = ["wind-up", "delay (held)", "swing (active)", "recovery"]
SEGC = [(255, 190, 60), (255, 140, 0), (230, 40, 40), (90, 140, 255)]
def P(x, y): return cx + x * S, cy - y * S
def bar(d, x, y, w, v, col, label):
    d.rectangle([x, y, x + w, y + 16], outline=(200, 200, 200)); d.rectangle([x + 1, y + 1, x + 1 + (w - 2) * max(0, min(1, v)), y + 15], fill=col)
    d.text((x, y - 21), label, font=f_r, fill=(230, 230, 230))
cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(30 * a.speed), "-i", "-",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out]
pr = subprocess.Popen(cmd, stdin=subprocess.PIPE); trail = []
stills = {}
for t, x in enumerate(X):
    im = Image.new("RGB", (W, H), (22, 24, 30)); d = ImageDraw.Draw(im, "RGBA")
    d.ellipse([cx - arena * S, cy - arena * S, cx + arena * S, cy + arena * S], fill=(40, 44, 52), outline=(120, 120, 130), width=3)
    bx, by, byaw = x[BX], x[BY], x[BYAW]; bst, seg, mv = int(x[BST]), int(x[BSEG]), int(x[BMV])
    if bst == 1:   # attacking: the move's true hit area (reach + player radius, half-angle arc or full ring)
        rr = (reach[mv] + 0.4) * S; c = SEGC[seg] + ((110 if seg == 2 else 55),)
        X0, Y0 = P(bx, by)
        if ring[mv] > 0: d.ellipse([X0 - rr, Y0 - rr, X0 + rr, Y0 + rr], fill=c)
        else:
            a0 = -math.degrees(byaw) - math.degrees(arc[mv]); a1 = -math.degrees(byaw) + math.degrees(arc[mv])
            d.pieslice([X0 - rr, Y0 - rr, X0 + rr, Y0 + rr], a0, a1, fill=c)
    X0, Y0 = P(bx, by); br = 0.9 * S
    bcol = SEGC[seg] if bst == 1 else ((170, 90, 230) if bst == 3 else (180, 60, 60))
    d.ellipse([X0 - br, Y0 - br, X0 + br, Y0 + br], fill=bcol, outline=(255, 255, 255), width=2)
    d.line([X0, Y0, X0 + math.cos(byaw) * br * 1.6, Y0 - math.sin(byaw) * br * 1.6], fill=(255, 255, 255), width=4)
    px, py, pyaw, pst = x[PX], x[PY], x[PYAW], int(x[PST]); trail = (trail + [P(px, py)])[-20:]
    for i in range(1, len(trail)): d.line([trail[i - 1], trail[i]], fill=(200, 200, 255, 30 + 8 * i), width=2)
    X1, Y1 = P(px, py); pr_ = 0.55 * S
    d.ellipse([X1 - pr_, Y1 - pr_, X1 + pr_, Y1 + pr_], fill=PSC[pst], outline=(0, 0, 0), width=2)
    d.line([X1, Y1, X1 + math.cos(pyaw) * pr_ * 1.7, Y1 - math.sin(pyaw) * pr_ * 1.7], fill=(0, 0, 0), width=3)
    # HUD
    d.text((M, 12), a.title or f"held-out boss {bid}, fight {a.fight + 1}", font=f_b, fill=(255, 255, 255))
    d.text((W - M - 190, 12), f"t = {t / 30:5.1f} s", font=f_b, fill=(255, 255, 255))
    bar(d, M, 66, 300, x[BHP], (200, 50, 50), "Boss HP"); bar(d, W - M - 300, 66, 300, x[PHP] / 100, (60, 180, 80), f"Agent HP   flasks {int(x[PFL])}")
    bar(d, W - M - 300, 108, 300, x[PSTA] / 100, (220, 200, 60), "")
    bs = SEGN[seg] if bst == 1 else BSN.get(bst, "")
    d.text((M, 96), f"Boss: {bs}", font=f_r, fill=SEGC[seg] if bst == 1 else (220, 220, 220))
    d.text((M, H - 40), f"Agent: {PSN[pst]}", font=f_b, fill=PSC[pst])
    d.text((W - M - 330, H - 40), a.footer, font=f_r, fill=(170, 170, 170))
    if x[DONE] > 0:
        d.text((cx - 60, cy - 15), "WIN" if won else "LOSS", font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44), fill=(255, 255, 255))
    pr.stdin.write(im.tobytes())
    if a.still and (bst == 1 and seg == 2 and pst == 1) and "roll" not in stills: stills["roll"] = im.copy()
    if a.still and t == len(X) // 2: stills["mid"] = im.copy()
pr.stdin.close(); pr.wait()
if a.still:
    ims = list(stills.values()); sheet = Image.new("RGB", (W * len(ims), H)); [sheet.paste(im, (i * W, 0)) for i, im in enumerate(ims)]; sheet.save(a.still)
print(a.out, "frames", len(X), "won", won)
