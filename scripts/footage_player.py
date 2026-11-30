"""Human reference from public Elden Ring footage: annotate the *player's* behaviour with a vision LLM (headless
`claude -p`), then turn the events into statistics comparable with our arena traces.

  python scripts/footage_player.py sheets  VIDEO.mp4 OUTDIR [--fps 5] [--start S] [--end S]
  python scripts/footage_player.py annotate OUTDIR                     # one JSON per sheet (4 parallel workers)
  python scripts/footage_player.py stats OUTDIR [OUTDIR ...] --out results/hl/footage_stats.json

Sheets are 4x3 grids of frames 1/fps s apart (12 frames, 2.4 s at 5 fps), each stamped with its video time.
"""
import argparse, concurrent.futures as cf, glob, json, os, re, subprocess
import numpy as np

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PROMPT = """You are annotating a 4x3 contact sheet from real Elden Ring gameplay (a human player fighting a boss). Frames are
read left-to-right, top-to-bottom; each is stamped with its video time in seconds (top-left, yellow). Frames are {dt} s apart.
Read the image at {path} with the Read tool, then report what the PLAYER character (the one the camera follows) does.
Cues: the player's HP bar is the thin red bar at the top-left; a hit on the player = that bar visibly shrinks (and a flinch).
Drinking a flask = the player raises a flask to the face with an orange/red (HP) or blue glow, standing still ~1 s; this
is "heal", not "attack". A roll = the player tumbles along the ground. The player may have summons (e.g. wolves or a
spirit): boss swings aimed at a summon are still "boss_strike" only if they reach the player's position.

Return ONLY JSON:
{{"boss_visible": true/false, "frames": [{{"t": <stamp>, "dist": "close" (<~2 body lengths) | "mid" | "far" | "unknown",
   "player": one of "idle", "walk_toward", "walk_away", "circle", "run", "roll", "attack", "heal", "guard", "jump", "hit", "dead", "menu_or_cutscene",
   "boss": one of "idle_or_walking", "windup", "strike", "recovery", "unknown"}}, ...one per frame...],
 "events": [{{"t": <stamp>, "type": "roll_start" | "attack_start" | "heal_start" | "player_hit" | "boss_strike"}}]}}
"boss_strike" = the frame where a boss attack makes contact / reaches the player's position (whether or not it hits).
Mark a start only on the first frame where the action is visible. Be literal; use "unknown" when you cannot tell."""


def sheets(video, out, fps=5.0, start=0.0, end=None):
    os.makedirs(out, exist_ok=True)
    vf = (f"fps={fps},scale=480:-2,drawtext=fontfile={FONT}:text='%{{pts\\:hms}}':x=6:y=6:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.6,"
          "tile=4x3")
    # stamp with absolute seconds: shift timestamps so the pts text is video time
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", str(start)] + (["-to", str(end)] if end else []) + \
          ["-copyts", "-i", video, "-vf", vf.replace("%{pts\\:hms}", "%{eif\\:t\\:d}.%{eif\\:mod(t*10\\,10)\\:d}"), "-vsync", "vfr", os.path.join(out, "sheet_%04d.png")]
    subprocess.run(cmd, check=True)
    json.dump(dict(video=video, fps=fps, start=start), open(os.path.join(out, "meta.json"), "w"))


def _ask(args):
    path, dt = args
    jf = path.replace(".png", ".json")
    if os.path.exists(jf): return jf
    try:
        out = subprocess.run(["claude", "-p", PROMPT.format(path=path, dt=dt), "--allowedTools", "Read"],
                             capture_output=True, text=True, timeout=400, cwd="/tmp").stdout
        m = re.search(r"\{.*\}", out, re.S)
        if m: json.loads(m.group(0)); open(jf, "w").write(m.group(0))
    except Exception:
        return None
    return jf


def annotate(out, workers=4):
    meta = json.load(open(os.path.join(out, "meta.json")))
    ps = sorted(glob.glob(os.path.join(out, "sheet_*.png")))
    with cf.ThreadPoolExecutor(workers) as ex:
        done = [r for r in ex.map(_ask, [(p, 1.0 / meta["fps"]) for p in ps]) if r]
    print(len(done), "of", len(ps), "sheets annotated")


def load_frames(out):
    F, E = {}, []
    for jf in sorted(glob.glob(os.path.join(out, "sheet_*.json"))):
        try: j = json.load(open(jf))
        except Exception: continue
        for f in j.get("frames", []):
            try: F[round(float(f["t"]), 1)] = f
            except Exception: pass
        for e in j.get("events", []):
            try: E.append((round(float(e["t"]), 1), e["type"]))
            except Exception: pass
    E = sorted(set(E))
    # merge duplicate starts of the same type within 0.3 s (sheet boundaries)
    M = []
    for t, k in E:
        if M and M[-1][1] == k and t - M[-1][0] < 0.35: continue
        M.append((t, k))
    return F, M


def stats(outs):
    """Per-minute rates and timing distributions, from fighting frames only (boss visible, no menus/cutscenes/death)."""
    R = dict(minutes=0.0, rolls=0, attacks=0, heals=0, hits=0, strikes=0, roll_lead=[], punish_delay=[], heal_since_strike=[],
             attacks_per_opening=[], dist={}, player={})
    for out in outs:
        F, E = load_frames(out)
        fight = {t: f for t, f in F.items() if f.get("player") not in ("menu_or_cutscene", "dead")}
        bf = os.path.join(out, "bossbar.json")
        if os.environ.get("FOOT_BAR", "1") == "1" and os.path.exists(bf):   # boss health bar on screen (scripts/footage_bossbar.py)
            bar = {round(float(k), 1): v[0] for k, v in json.load(open(bf)).items()}
            fight = {t: f for t, f in fight.items() if bar.get(t, 1)}
        if not fight: continue
        dt = 1.0 / json.load(open(os.path.join(out, "meta.json")))["fps"]
        R["minutes"] += len(fight) * dt / 60
        for f in fight.values():
            R["dist"][f.get("dist", "unknown")] = R["dist"].get(f.get("dist", "unknown"), 0) + 1
            R["player"][f.get("player", "unknown")] = R["player"].get(f.get("player", "unknown"), 0) + 1
        ts = sorted(fight)
        live = lambda t: any(abs(t - u) <= dt for u in ts)
        E = [(t, k) for t, k in E if live(t)]
        strikes = [t for t, k in E if k == "boss_strike"]
        R["strikes"] += len(strikes)
        for t, k in E:
            if k == "roll_start":
                R["rolls"] += 1
                nxt = [s for s in strikes if 0 <= s - t <= 1.5]
                if nxt: R["roll_lead"].append(round(nxt[0] - t, 2))     # pressed this long before the strike
            elif k == "attack_start":
                R["attacks"] += 1
                prv = [s for s in strikes if 0 <= t - s <= 3.0]
                if prv: R["punish_delay"].append(round(t - prv[-1], 2))
            elif k == "heal_start":
                R["heals"] += 1
                prv = [s for s in strikes if s <= t]
                R["heal_since_strike"].append(round(t - prv[-1], 2) if prv else None)
            elif k == "player_hit": R["hits"] += 1
        # attacks between consecutive strikes = presses per opening
        for a, b in zip(strikes, strikes[1:] + [1e9]):
            R["attacks_per_opening"].append(sum(1 for t, k in E if k == "attack_start" and a < t < b))
    m = max(R["minutes"], 1e-6)
    S = dict(minutes=round(R["minutes"], 2), rolls_per_min=round(R["rolls"] / m, 1), attacks_per_min=round(R["attacks"] / m, 1),
             heals_per_min=round(R["heals"] / m, 2), hits_taken_per_min=round(R["hits"] / m, 2), strikes_per_min=round(R["strikes"] / m, 1),
             rolls_per_strike=round(R["rolls"] / max(1, R["strikes"]), 2),
             roll_lead_s=dict(median=_q(R["roll_lead"], 50), q25=_q(R["roll_lead"], 25), q75=_q(R["roll_lead"], 75), n=len(R["roll_lead"])),
             punish_delay_s=dict(median=_q(R["punish_delay"], 50), q25=_q(R["punish_delay"], 25), q75=_q(R["punish_delay"], 75), n=len(R["punish_delay"])),
             attacks_per_opening=dict(mean=round(float(np.mean(R["attacks_per_opening"])), 2) if R["attacks_per_opening"] else None,
                                      zero_frac=round(float(np.mean([x == 0 for x in R["attacks_per_opening"]])), 2) if R["attacks_per_opening"] else None),
             dist_frac={k: round(v / sum(R["dist"].values()), 3) for k, v in R["dist"].items()},
             player_state_frac={k: round(v / sum(R["player"].values()), 3) for k, v in sorted(R["player"].items(), key=lambda x: -x[1])},
             raw=dict(roll_lead=R["roll_lead"], punish_delay=R["punish_delay"], heal_since_strike=R["heal_since_strike"],
                      attacks_per_opening=R["attacks_per_opening"]),
             counts=dict(minutes=R["minutes"], rolls=R["rolls"], attacks=R["attacks"], strikes=R["strikes"], player=R["player"]))
    return S


def _q(x, p):
    return round(float(np.percentile(x, p)), 2) if x else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("args", nargs="+")
    ap.add_argument("--fps", type=float, default=5.0); ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None); ap.add_argument("--out", default="results/hl/footage_stats.json")
    a = ap.parse_args()
    if a.cmd == "sheets": sheets(a.args[0], a.args[1], a.fps, a.start, a.end)
    elif a.cmd == "annotate": annotate(a.args[0])
    elif a.cmd == "stats":
        S = stats(a.args); json.dump(S, open(a.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in S.items() if k != "raw"}, indent=1))


def sim_stats(tag, close=3.5, far=8.0):
    """The same statistics from arena traces (results/hl/TAG_s*.trace.jsonl). A boss strike = the first step inside the
    move's strike window (godot_env.script_bot.ACTIVE, animation seconds). Distance bands scaled to body lengths
    (~1.8 m knight: close < 3.5 m, far > 8 m)."""
    import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from godot_env.script_bot import ACTIVE
    rows = []
    for fn in sorted(glob.glob(f"results/hl/{tag}_s[0-9].trace.jsonl")):
        s = fn.split("_s")[-1].split(".")[0]
        rows += [dict(json.loads(l), fight=(s, json.loads(l).get("fight"))) for l in open(fn) if '"summary"' not in l]
    by = {}
    for r in rows: by.setdefault(r["fight"], []).append(r)
    n = dict(rolls=0, attacks=0, heals=0, hits=0, strikes=0); lead, pun, apo, dist = [], [], [], {"close": 0, "mid": 0, "far": 0}
    steps = 0
    for fr in by.values():
        strikes, ev, prev = [], [], None
        for r in fr:
            t = r["t"] / 30.0; steps += 1
            dist["close" if r["d"] < close else "far" if r["d"] > far else "mid"] += 1
            w = ACTIVE.get(r["boss"])
            key = (r["boss"], r["boss_t"] < (prev["boss_t"] if prev and prev["boss"] == r["boss"] else 1e9))
            if w and r["boss_t"] >= w[0] and not (prev and prev["boss"] == r["boss"] and prev["boss_t"] >= w[0] and prev["boss_t"] <= r["boss_t"]):
                strikes.append(t)
            a = r["act"]
            if a.endswith("roll"): ev.append((t, "roll"))
            elif a.endswith(("light", "heavy")): ev.append((t, "attack"))
            elif a.endswith("heal"): ev.append((t, "heal"))
            if r["took"] > 0 and not (prev and prev["took"] > 0): n["hits"] += 1
            prev = r
        n["strikes"] += len(strikes)
        for t, k in ev:
            n[k + "s"] += 1
            if k == "roll":
                nx = [s for s in strikes if 0 <= s - t <= 1.5]
                if nx: lead.append(nx[0] - t)
            if k == "attack":
                pv = [s for s in strikes if 0 <= t - s <= 3.0]
                if pv: pun.append(t - pv[-1])
        for a_, b_ in zip(strikes, strikes[1:] + [1e9]):
            apo.append(sum(1 for t, k in ev if k == "attack" and a_ < t < b_))
    m = steps * 0.1 / 60
    return dict(minutes=round(m, 2), rolls_per_min=round(n["rolls"] / m, 1), attacks_per_min=round(n["attacks"] / m, 1),
                heals_per_min=round(n["heals"] / m, 2), hits_taken_per_min=round(n["hits"] / m, 2), strikes_per_min=round(n["strikes"] / m, 1),
                rolls_per_strike=round(n["rolls"] / max(1, n["strikes"]), 2),
                roll_lead_s=dict(median=_q(lead, 50), q25=_q(lead, 25), q75=_q(lead, 75), n=len(lead)),
                punish_delay_s=dict(median=_q(pun, 50), q25=_q(pun, 25), q75=_q(pun, 75), n=len(pun)),
                attacks_per_opening=dict(mean=round(float(np.mean(apo)), 2) if apo else None, zero_frac=round(float(np.mean([x == 0 for x in apo])), 2) if apo else None),
                dist_frac={k: round(v / max(1, steps), 3) for k, v in dist.items()},
                raw=dict(roll_lead=[round(x, 2) for x in lead], punish_delay=[round(x, 2) for x in pun]))
