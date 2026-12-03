"""Every boss variant id must load a moveset that differs from the base boss and from the other ids
(the Dec 3 bug: ids >= 9000 silently loaded the base boss). Unknown special ids must raise.
usage: python tests/test_variants.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["ARENA_PROJECT"] = "godot_arena2"
from godot_env import GodotArena

IDS = {"normal low": [1, 2, 150], "normal high (train hash range)": [50000, 100099], "normal test": [100100, 100101],
       "wide": [200150, 300100], "rhythm": [400150, 700500], "special": [9001, 9002, 9003, 9004, 9005]}

def main():
    g = GodotArena(port=int(os.environ.get("PORT", 43700)), boss=10)
    base = g.reset(1, var=0)["var_fp"]; fps = {}; bad = []
    for grp, ids in IDS.items():
        for v in ids:
            fp = g.reset(1, var=v)["var_fp"]; fps[v] = fp
            if fp == base: bad.append(f"{grp} {v}: same moveset as the base boss")
    if g.reset(1, var=0)["var_fp"] != base: bad.append("reset to 0 does not restore the base boss")
    dup = {}
    for v, fp in fps.items(): dup.setdefault(fp, []).append(v)
    bad += [f"ids {vs} share one moveset" for vs in dup.values() if len(vs) > 1]
    try:
        g.reset(1, var=9500); bad.append("unknown id 9500 did not raise")
    except ValueError:
        pass
    g.close()
    print("OK: %d ids, all distinct from base and each other" % len(fps) if not bad else "FAIL:\n" + "\n".join(bad))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
