"""Render mirror-agent fights to mp4 with a HUD (same setup as mirror_fight.series, rep REP).

Each fight goes to OUT_DIR/fight_<k>_<outcome>.mp4; stops after the first win or MAXF fights.
usage: BOSS=margit MIRROR_CK=... [same env as the experiment] OUT_DIR=... python scripts/render_fight.py
"""
import os, sys, pickle, subprocess
sys.path.insert(0, "/home/user/cog-ai-souls"); os.chdir("/home/user/cog-ai-souls")
exec(open("scripts/mirror_fight.py").read().rsplit('if __name__ == "__main__"', 1)[0].replace('sys.path.insert(0, "/home/user/cog-ai-souls"); os.chdir("/home/user/cog-ai-souls")', ""))
import mujoco
from PIL import Image, ImageDraw, ImageFont
from arena3d.env import LIGHT, GUARD, HEAL, HEAVY, BACKSTEP, REAL2

W, H = 960, 540
OUT = os.environ.get("OUT_DIR", "results/video"); os.makedirs(OUT, exist_ok=True)
F = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s)
f_big, f_sm = F(20), F(15)
NAMES = {0: "-", 1: "ROLL", 2: "LIGHT", 3: "GUARD", 4: "HEAL", 5: "HEAVY", 6: "BACKSTEP"}


def bar(dr, x, y, w, h, frac, col, label):
    dr.rectangle([x, y, x + w, y + h], fill=(25, 25, 25), outline=(200, 200, 200))
    dr.rectangle([x + 1, y + 1, x + 1 + int((w - 2) * max(0, min(1, frac))), y + h - 1], fill=col)
    dr.text((x, y - 18), label, font=f_sm, fill=(235, 235, 235))


def hud(img, env, pl, view, k, last_btn):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    bar(dr, 30, 40, 260, 14, env.hp / 100, (180, 30, 30), f"Agent HP {env.hp:.0f}   flasks {env.flasks}")
    bar(dr, 30, 80, 200, 10, env.stamina / 100, (40, 160, 60), "Stamina")
    bmax = env.spec.hp
    bar(dr, W // 2 - 280, H - 70, 560, 16, env.boss_hp / bmax, (150, 20, 20), f"{os.environ.get('BOSS', 'margit').title()}  {env.boss_hp:.0f}/{bmax:.0f}")
    if REAL2:
        sm = max(1e-6, env.stance_max)
        bar(dr, W // 2 - 280, H - 34, 270, 8, env.stance / sm, (220, 180, 40), "")
        dr.text((W // 2 - 280, H - 24), "boss stance (true)", font=f_sm, fill=(220, 180, 40))
        if hasattr(pl, "st_est"):
            bar(dr, W // 2 + 10, H - 34, 270, 8, pl.st_est / max(1e-6, pl.st_max), (120, 160, 230), "")
            dr.text((W // 2 + 10, H - 24), "agent's stance belief", font=f_sm, fill=(120, 160, 230))
        if env.boss_stun > 0:
            dr.text((W // 2 - 70, 60), "STANCE BROKEN", font=f_big, fill=(255, 210, 60))
    t = env.t / 30
    lines = [f"fight {k + 1}   t = {t:5.1f} s", f"agent pressed: {last_btn}", f"doing: {NAMES.get(env.act, env.act)}"]
    if view is not None:
        lines.append(f"perceived boss move: #{view._lab if view._lab is not None else '-'}")
        lines.append(f"honest mode: pose {view.L} fr late, input lag {os.environ.get('ARENA_ACT_LAT', '0')} fr")
    for i, s in enumerate(lines):
        dr.text((W - 400, 24 + 22 * i), s, font=f_sm, fill=(235, 235, 235))
    return np.asarray(im)


def main():
    mem, g = pickle.load(open(CK, "rb")); rep = int(os.environ.get("REP", 0))
    pl = MirrorPlanner(mem, g, seed=rep, n=int(os.environ.get("MIRROR_N", 3))); view = None
    for k in range(int(os.environ.get("MAXF", 6))):
        seed = 8 + rep * 100 + k if rep else 8 + k
        env = Arena3D(spec(), U, clips(), seed=seed, player_strike=pstrike(), width=W, height=H); env.reset(); pl.reset(env)
        R = mujoco.Renderer(env.m, H, W)
        if FAIR:
            view = view or FairView(env, mem, seed=rep); view.attach(env); pl.view = view
        tmp = f"{OUT}/fight_{k}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                               "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", tmp], stdin=subprocess.PIPE)
        done, last = False, "-"
        while not done:
            a = pl.act(env)
            if a % N_BUTTONS != NONE: last = NAMES[a % N_BUTTONS] + (f" (move dir {a // N_BUTTONS})" if a // N_BUTTONS else "")
            _, _, done, info = env.step(a)
            if FAIR: view.update()
            mem.observe(view if FAIR else env)
            ff.stdin.write(hud(env.render(R), env, pl, view, k, last).tobytes())
        for _ in range(45):   # hold the last frame 1.5 s
            ff.stdin.write(hud(env.render(R), env, pl, view, k, last).tobytes())
        ff.stdin.close(); ff.wait()
        out = f"{OUT}/fight_{k}_{info['outcome']}.mp4"; os.replace(tmp, out)
        print("FIGHT", k, seed, info["outcome"], round(1 - env.boss_hp / env.spec.hp, 3), env.t, out, flush=True)
        if info["outcome"] == "win":
            break


if __name__ == "__main__":
    main()
