"""Review item 8: blind test of the visual coach. Plant one game bug per run (ARENA_BUG), render the planner fighting
boss 10, build whole-fight and exchange sheets, run the coach with no example bugs in its prompt (--blind), under
random codes so file names leak nothing. A separate grader call, which never sees the answer key, maps each report's
game issues onto the bug menu. Score = hits (planted bug named) and false alarms (menu bugs named that were not planted).
usage: python scripts/blind_coach_test.py OUTDIR [--seeds 2]"""
import json, os, random, re, subprocess, sys
out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
TELE = "--telemetry" in sys.argv          # v2: give the coach the telemetry digest (H24c)
GEN = "--generalist" in sys.argv          # v2: render with the RL generalist, which heals and rolls often, so every bug gets exposed
BUGS = ["", "pocket", "noiframe", "slide", "heal"]
MENU = dict(pocket="the boss's attacks cannot hit a player standing very close to it (inside about 2 m)",
            noiframe="rolls sometimes give no invincibility: the player is hit in the middle of a roll",
            slide="the boss slides or lunges much too far during its attacks, covering ground its animation does not show",
            heal="drinking a flask does not restore any HP")
PRO = ["data/critic/pro_margit_01_sheet.jpg", "data/critic/pro_godrick_01_sheet.jpg"]
codes = random.Random(11 if GEN else 7).sample("ABCDEFGHJK", len(BUGS)); key = dict(zip(codes, BUGS))
json.dump(key, open(os.path.join(out, "key.json"), "w"))          # the answer key; never shown to the coach or grader
env0 = dict(os.environ, ARENA_PROJECT="godot_arena2", ARENA_TLIMIT="120", PYTHONPATH=".")
procs = []
for j, (c, bug) in enumerate(key.items()):                          # render all five in parallel
    d = os.path.join(out, c); os.makedirs(d, exist_ok=True)
    env = dict(env0, ARENA_BUG=bug, LP_TRACE=os.path.join(d, "trace.jsonl"))
    if os.path.exists(os.path.join(d, "fight.avi")): continue
    if GEN:
        procs.append(subprocess.Popen(["python", "scripts/rl_generalist.py", "--eval", "results/rl/gen2.pt", "--boss", "10", "--episodes", "3",
            "--seed", "3", "--port", str(35100 + 10 * j), "--movie", os.path.join(d, "fight.avi"), "--trace", os.path.join(d, "trace.jsonl")],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)); continue
    procs.append(subprocess.Popen(["python", "godot_env/agent.py", "--seed", "3", "--fights", "2", "--scout", "0", "--k0", "3000",
        "--boss", "10", "--port", str(35100 + 10 * j), "--model", "results/models/a2b10_s1.pkl", "--movie", os.path.join(d, "fight.avi"),
        "--log", os.path.join(d, "log.jsonl")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
for p in procs: p.wait()
res = {}
for c in key:
    d = os.path.join(out, c)
    subprocess.run(["python", "scripts/contact_sheet.py", os.path.join(d, "fight.avi"), os.path.join(d, "sheet.jpg")])
    subprocess.run(["python", "scripts/exchange_sheets.py", os.path.join(d, "fight.avi"), os.path.join(d, "trace.jsonl"), d, "--max", "6"], stdout=subprocess.DEVNULL)
    ex = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("exchange_") and f.endswith(".jpg"))
    subprocess.run(["python", "scripts/llm_visual_critic.py", "--blind", "--agent", os.path.join(d, "sheet.jpg"), "--pro", *PRO,
                    "--exchanges", *ex, *(["--traces", os.path.join(d, "trace.jsonl")] if TELE else []), "--out", os.path.join(d, "critic.json")], stdout=subprocess.DEVNULL)
    rep = json.load(open(os.path.join(d, "critic.json")))
    g = ("A reviewer watched a game and reported these problems with the GAME itself:\n" + json.dumps(rep.get("game_issues", []), indent=1) +
         "\n\nFor each candidate bug below, say whether any reported problem clearly describes it. Be strict: a vague or different "
         "complaint does not count.\n" + json.dumps(MENU, indent=1) + '\nAnswer ONLY with JSON: {"pocket": true/false, "noiframe": ..., "slide": ..., "heal": ...}')
    o = subprocess.run(["claude", "-p", g], capture_output=True, text=True, timeout=300).stdout
    try: gr = json.loads(re.search(r"\{.*\}", o, re.S).group(0))
    except Exception: gr = {}
    res[c] = dict(planted=key[c] or "none", named=[k for k, v in gr.items() if v], n_game_issues=len(rep.get("game_issues", [])))
    print(c, json.dumps(res[c]), flush=True)
hits = sum(r["planted"] in r["named"] for r in res.values() if r["planted"] != "none")
fa = sum(len([k for k in r["named"] if k != r["planted"]]) for r in res.values())
summ = dict(hits=f"{hits}/4", false_alarms=fa, runs=res); json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1); print(json.dumps(summ))
