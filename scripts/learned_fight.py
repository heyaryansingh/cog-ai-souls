"""B90: fights with the learned-model planner (arena3d/learned_planner.py), which never clones the simulator and
reads only a SoulsGym-shaped observation. Scout as in mirror_fight (2 x WATCH frames, infinite HP), then N fights
per replicate; the world model keeps learning across fights."""
import os, sys, pickle
sys.path.insert(0, "/home/user/cog-ai-souls"); os.chdir("/home/user/cog-ai-souls")
exec(open("scripts/arena3d_margit.py").read().split('if __name__ == "__main__"')[0].replace("os.path.dirname(os.path.abspath(__file__))", '"scripts"'))
from arena3d.learned_planner import WorldModel, LearnedPlanner
from arena3d.env import N_BUTTONS, NONE, ROLL
CK = os.environ.get("LP_CK", f"checkpoints/lp_{os.environ.get('BOSS', 'margit')}.pkl")


def scout(frames):
    wm = WorldModel(seed=3); pl = LearnedPlanner(wm, seed=3); sp = spec()
    for ep in range(2):
        env = Arena3D(sp, U, clips(), seed=600 + ep, player_strike=pstrike()); env.reset(); pl.reset(env)
        if ep == 1: env.boss_hp = 0.45 * sp.hp; env.phase = True
        rng = np.random.default_rng(ep)
        for t in range(frames):
            dist = np.linalg.norm(env.boss.root - env.p_xy); want = [1.2, 2.0, 3.0, 5.0, 8.0][(t // 240) % 5]
            if env.player_free() and dist < 2.6 and rng.random() < 0.06:     # try attacks at close range
                a = int(rng.choice([2, 5 if N_BUTTONS > 5 else 2]))
            elif env.player_free() and rng.random() < 0.03:
                a = int(rng.choice([0, 1, 3, 5, 7])) * N_BUTTONS + ROLL
            else:
                a = (1 if dist > want + 0.4 else 5 if dist < want - 0.4 else int(rng.choice([3, 7]))) * N_BUTTONS + NONE
            wm.note_dir(a); env.step(a); pl.observe(env)
            if env.hp < 30: env.hp = 100.0; pl.o_prev = None
            if env.boss_hp < 0.3 * sp.hp: env.boss_hp = sp.hp if ep == 0 else 0.45 * sp.hp
    wm.refresh(); return wm


def series(rep):
    wm = pickle.load(open(CK, "rb")); out = []
    pl = LearnedPlanner(wm, seed=rep)
    for k in range(int(os.environ.get("N", 6))):
        seed = 8 + rep * 100 + k if rep else 8 + k
        env = Arena3D(spec(), U, clips(), seed=seed, player_strike=pstrike()); env.reset(); pl.reset(env); done = False
        while not done:
            _, _, done, info = env.step(pl.act(env)); pl.observe(env)
        r = ("learned", rep, seed, info["outcome"], round(1 - env.boss_hp / env.spec.hp, 3), env.t)
        print("FIGHT", *r, flush=True); out.append(r)
        print("WM", rep, k, "anims", len(wm.lib), "inst", sum(len(v) for v in wm.lib.values()),
              "hits", int(sum(h.sum() for h in wm.hh.values())), "body", len(wm.body), flush=True)
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    if not os.path.exists(CK):
        wm = scout(int(os.environ.get("WATCH", 1500))); pickle.dump(wm, open(CK, "wb"))
        print("scouted anims", {a: len(v) for a, v in wm.lib.items()}, "hits", int(sum(h.sum() for h in wm.hh.values())), flush=True)
    with Pool(int(os.environ.get("PROCS", 2))) as p:
        res = sum(p.map(series, range(int(os.environ.get("R0", 0)), int(os.environ.get("R0", 0)) + int(os.environ.get("R", 2)))), [])
    print("learned wins", sum(r[3] == "win" for r in res), "/", len(res), "damage", np.mean([r[4] for r in res]).round(3))
