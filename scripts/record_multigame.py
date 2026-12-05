"""Record the shared agent playing one of the multigame engines to an mp4.

  rotten   : real game frames (headless Chromium screenshots, one per 0.1 s step)
  footsies : schematic 2D render of the C engine's state (the C port has no renderer)
  cats     : real Godot frames via --write-movie (see engines/cats_souls/record.sh)

python scripts/record_multigame.py --game rotten --ckpt results/multigame/joint.pt --fights 3 --out videos/rotten.mp4
"""
import argparse, os, shutil, subprocess, sys, tempfile
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multigame as MG

FONT = ImageFont.load_default()


def font(sz):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(f): return ImageFont.truetype(f, sz)
    return FONT


def caption(img, lines, sz=18):
    d = ImageDraw.Draw(img); f = font(sz); y = 8
    for ln in lines:
        d.text((10, y), ln, fill=(255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0)); y += sz + 6
    return img


def footsies_frame(env, k, info_txt, W=960, H=400):
    f = env.f; x1, x2 = float(f["p1_position_x"][0]), float(f["p2_position_x"][0])
    a1, a2 = int(f["p1_current_action_id"][0]), int(f["p2_current_action_id"][0])
    img = Image.new("RGB", (W, H), (28, 30, 38)); d = ImageDraw.Draw(img); gy = H - 70
    d.rectangle([0, gy, W, H], fill=(60, 52, 44)); sx = lambda x: W / 2 + x * 95
    def col(a):
        if a in (100, 105, 110, 115): return (230, 70, 60)     # attacking
        if a in (301, 305, 306, 350): return (70, 130, 230)    # blocking
        if a in (200, 310): return (240, 210, 60)              # hit / guard break
        if a in (500, 501): return (120, 120, 120)              # dead / KO
        return (200, 200, 200)
    for x, a, name in ((x1, a1, "AGENT"), (x2, a2, "BOT")):
        c = col(a); X = sx(x); d.rectangle([X - 22, gy - 120, X + 22, gy], fill=c); d.ellipse([X - 16, gy - 156, X + 16, gy - 124], fill=c)
        if a in (100, 105, 110, 115):
            dirn = 1 if x == x1 and x1 < x2 or x == x2 and x2 < x1 else -1; xa, xb = sorted((X + dirn * 22, X + dirn * 75)); d.rectangle([xa, gy - 95, xb, gy - 80], fill=c)
        d.text((X - 24, gy + 10), name, fill=(255, 255, 255), font=font(16))
    d.text((sx(x1) - 30, gy + 32), f"guard {int(f['p1_guard_health'][0])}", fill=(200, 200, 200), font=font(14))
    d.text((sx(x2) - 30, gy + 32), f"guard {int(f['p2_guard_health'][0])}", fill=(200, 200, 200), font=font(14))
    d.text((W - 300, H - 24), "red = attack  blue = block  yellow = hit", fill=(170, 170, 170), font=font(14))
    return caption(img, info_txt)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--game", default="rotten"); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spec", default=""); ap.add_argument("--fights", type=int, default=3); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://localhost:5173/?rl&mudo&baixo&rldmg=2.5&rlcd=0.6&rlspd=1.2"); ap.add_argument("--title", default="")
    ap.add_argument("--seed", type=int, default=3); ap.add_argument("--greedy", action="store_true"); ap.add_argument("--maxsteps", type=int, default=900)
    a = ap.parse_args(); torch.manual_seed(a.seed)
    tmp = tempfile.mkdtemp(); n = [0]
    if a.game == "rotten":
        os.environ["RL_VIEW"] = "640x360"; env = MG.RottenEnv(a.url)
        def shot(): n[0] += 1; return os.path.join(tmp, f"f{n[0]:06d}.png")
        env.shot = shot; fps = 10
    elif a.game == "footsies":
        env = MG.FootsiesEnv(a.spec or "battleai", a.seed); fps = 15
    else:   # Cat's: Godot writes the movie itself; we only drive the fights
        avi = os.path.join(tmp, "cats.avi"); os.environ["CATS_MOVIE"] = avi
        env = MG.CatsEnv(47000 + 200 * (a.seed % 20) + 7, a.spec or "ehp=4&ecd=0.5&php=0.5"); fps = None
    net = MG.Agent({env.name: env.raw_dim}); sd = torch.load(a.ckpt); net.load_state_dict(sd, strict=False); net.eval()
    wins = 0
    for k in range(a.fights):
        sm, rw = env.reset(); S, Rw = [sm] * MG.STACK, [rw] * MG.STACK; first = n[0] + 1; steps = 0
        while True:
            with torch.no_grad():
                lg, _ = net(env.name, torch.from_numpy(np.concatenate(S))[None], torch.from_numpy(np.concatenate(Rw).astype(np.float32))[None])
            act = int(lg[0].argmax()) if a.greedy else int(torch.distributions.Categorical(logits=lg[0]).sample())
            sm, rw, r, done, info = env.step(act); S, Rw = S[1:] + [sm], Rw[1:] + [rw]; steps += 1
            txt = [a.title or env.name, f"fight {k + 1}/{a.fights}   wins so far {wins}"]
            if a.game == "footsies":
                n[0] += 1; footsies_frame(env, k, txt).save(os.path.join(tmp, f"f{n[0]:06d}.png"))
            if done or steps >= a.maxsteps: break
        if a.game == "cats":
            wins += int(bool(info and info["win"])); print(f"fight {k + 1}: {'WIN' if info and info['win'] else 'LOSS'} steps {steps}", flush=True); continue
        wins += int(bool(info and info["win"]))
        res = "WIN" if info and info["win"] else ("LOSS" if info else "cut")
        if a.game == "rotten":
            for i in range(first, n[0] + 1):
                p = os.path.join(tmp, f"f{i:06d}.png")
                if os.path.exists(p): caption(Image.open(p).convert("RGB"), [a.title or env.name, f"fight {k + 1}/{a.fights}"]).save(p)
        last = Image.open(os.path.join(tmp, f"f{n[0]:06d}.png")).convert("RGB")
        caption(last, ["", "", f"fight {k + 1}: {res}"], 28)
        for _ in range(fps):    # hold the result card for 1 s
            n[0] += 1; last.save(os.path.join(tmp, f"f{n[0]:06d}.png"))
        print(f"fight {k + 1}: {res} steps {steps}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.game == "cats":
        env.g.close(); title = (a.title or "cats").replace(":", "\\:")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", avi, "-vf", f"drawtext=text='{title}':x=10:y=10:fontsize=20:fontcolor=white:borderw=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out], check=True)
        shutil.rmtree(tmp); print("wrote", a.out, "wins", wins, "/", a.fights); return
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%06d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out], check=True)
    shutil.rmtree(tmp); print("wrote", a.out, "wins", wins, "/", a.fights)


if __name__ == "__main__":
    main()
