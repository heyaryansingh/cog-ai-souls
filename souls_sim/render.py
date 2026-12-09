"""Render SoulsSim fights in 3D: run an agent on a held-out boss, record every 30 Hz frame, replay it in the Godot arena
(godot_arena2, mode=replay) with real character animations, and write an mp4 with the agent's plan on screen.

python -m souls_sim.render --ckpt results/souls_sim/planner.pt --agent planner --boss 1000003 --fights 2 --out videos/sim_planner.mp4
"""
import argparse, json, math, os, shutil, subprocess, tempfile
import torch
from souls_sim.sim import SoulsSim, NB, BTN, nobs, B_STALK, B_ATK, B_BROKEN, B_DEAD, B_REC, IDLE, ROLL, LIGHT, HEAVY, GUARD, HEAL, STUN, DEAD

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
GODOT = os.environ.get("GODOT_BIN", "/tmp/claude-0/-home-user/6cc5a81c-ef61-58a1-9717-ae3548be89e0/scratchpad/engines/Godot_v4.3-stable_linux.x86_64")
PS = {IDLE: "idle", ROLL: "roll", LIGHT: "light", HEAVY: "heavy", GUARD: "guard", HEAL: "heal", STUN: "stun", DEAD: "dead"}
BS = {B_STALK: "stalk", B_ATK: "atk", B_REC: "stalk", B_BROKEN: "broken", B_DEAD: "dead"}
VIS_SEP = 1.7
ANIMS = ["2H_Melee_Attack_Slice", "2H_Melee_Attack_Chop", "2H_Melee_Attack_Stab", "2H_Melee_Attack_Spin", "2H_Melee_Attack_Slice"]
DIRN = ["", "forward", "fwd-left", "left", "back-left", "back", "back-right", "right", "fwd-right"]
BTNN = ["", "roll", "light", "guard", "heal", "heavy"]
SEGN = ["winding up", "holding (delay)", "swinging", "recovering", "idle"]


def aname(a):
    d, b = int(a) // NB, int(a) % NB
    if b: return BTNN[b] + (" " + DIRN[d] if d and b == 1 else "")
    return ("move " + DIRN[d]) if d else "wait"


def gyaw(th):
    return math.atan2(math.cos(th), math.sin(th))     # sim heading (from +x) -> Godot rotation.y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--agent", default="planner")
    ap.add_argument("--boss", type=int, default=1000003); ap.add_argument("--fights", type=int, default=2); ap.add_argument("--out", required=True)
    ap.add_argument("--search", type=int, default=1); ap.add_argument("--rules", default="v2"); ap.add_argument("--k", type=int, default=1); ap.add_argument("--depth", type=int, default=4); ap.add_argument("--beta", type=float, default=0.0); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--title", default=""); ap.add_argument("--diff", type=float, default=1.0); ap.add_argument("--dodge", action="store_true")
    a = ap.parse_args(); torch.manual_seed(a.seed)
    if a.agent in ("planner", "reader"):
        from souls_sim.planner import Planner; net = Planner(nobs(a.rules))
    else:
        from souls_sim.train_ppo import RecPolicy; net = RecPolicy(nobs())
    net.load_state_dict(torch.load(a.ckpt)); net.eval()
    sim = SoulsSim(1, seed=a.seed, boss_seed=a.boss, rules=a.rules, difficulty=a.diff); sim.keep_reader = True
    if a.rules == "v3": sim.bp_arena[:] = 12.0     # the 3D replay arena is 12 m
    frames = []; info_now = {"txt": "", "txt2": ""}; last = {}
    lastpos = [None]

    def rec(s):
        pp = s.p_pos[0].tolist(); bp = s.b_pos[0].tolist(); m = int(s.b_move[0])
        dx, dy = pp[0] - bp[0], pp[1] - bp[1]; dd = math.hypot(dx, dy)
        if 1e-6 < dd < VIS_SEP: pp = [bp[0] + dx / dd * VIS_SEP, bp[1] + dy / dd * VIS_SEP]   # cosmetic: the 2x boss model is wider than its 0.9 m sim body, keep the knight out of its legs
        anim = "1H_Melee_Attack_Jump_Chop" if m == 0 else ("Stomp_AoE" if float(s.bp_ring[0, m]) > 0 else ANIMS[(m - 1) % len(ANIMS)])
        pv = 0.0 if lastpos[0] is None else math.hypot(pp[0] - lastpos[0][0], pp[1] - lastpos[0][1]) * 30
        to_b = math.atan2(bp[1] - pp[1], bp[0] - pp[0]); mvh = math.atan2(pp[1] - lastpos[0][1], pp[0] - lastpos[0][0]) if lastpos[0] and pv > 0.3 else to_b
        lastpos[0] = pp; st = int(s.p_state[0])
        dur = float(s.pp_lstart[0] + s.pp_lact[0] + s.pp_lrec[0]) if st == LIGHT else float(s.pp_hstart[0] + s.pp_hact[0] + s.pp_hrec[0])
        frames.append(dict(pp=pp, bp=bp, py=gyaw(float(s.p_yaw[0])), by=gyaw(float(s.b_yaw[0])), ps=PS[st], pt=float(s.p_t[0]), pv=pv,
                           prel=-(((mvh - to_b) + math.pi) % (2 * math.pi) - math.pi), pdur=dur,
                           bs=BS[int(s.b_state[0])] if float(s.b_hp[0]) > 0 else "dead", bt=float(s.b_t[0]), ba=anim, seg=int(s.b_seg[0]),
                           segt=float(s.b_segt[0]), wind=float(s.bp_wind[0, m]), act=float(s.bp_act[0, m]), rec=float(s.bp_rec[0, m]),
                           bv=float(s.b_vel[0].norm()), php=float(s.p_hp[0]), bhp=float(s.b_hp[0].clamp_min(0) / s.bp_hp[0]), pst=float(s.p_st[0]),
                           fl=int(s.p_fl[0]), **info_now))
    reader = None
    if a.agent == "reader":
        from souls_sim.reader import BossReader; from souls_sim.planner import sim_search
        reader = BossReader(1)
    def rec_all(s_):
        rec(s_)
        if reader is not None: reader.observe(s_)
    sim.recorder = rec_all
    wins = 0
    for f in range(a.fights):
        sim.reset(torch.tensor([0])); sim.bp_arena[:] = 12.0 if a.rules == "v3" else sim.bp_arena; sim.p_hp[0] = 100.0; o = sim.obs(); hx = torch.zeros(1, net.gru.hidden_size); done = False
        while not done:
            with torch.no_grad():
                if a.agent in ("planner", "reader"):
                    hx_prev = hx; l, hx = net.belief(o, hx)
                    if reader is not None:
                        nseen = int((reader.seen[0] > 0).sum())
                        if bool((reader.seen[0, sim.b_move[0]] > 0) & (sim.b_state[0] == 1)):   # hybrid: plan against moves it has read
                            act = sim_search(net, sim, torch.tensor([0]), o, hx_prev, 6, 10, reader=reader, particles=4, no_trade=a.dodge)
                            info_now["txt"] = f"PLAN (4 imagined bosses from its read): {aname(act[0])}   moves learned {nseen}"
                        else:
                            lg0 = net.heads(l)[0]
                            if a.dodge and int(net.aux_seg(l).argmax(1)[0]) <= 1:   # sees a wind-up: don't start an attack into it
                                am = torch.zeros(lg0.shape[1], dtype=torch.bool); am[2::NB] = True; am[5::NB] = True; lg0 = lg0.masked_fill(am[None], -1e9)
                            if a.dodge and int(net.aux_seg(l).argmax(1)[0]) <= 2:   # sees a swing coming: don't drink into it
                                hm2 = torch.zeros(lg0.shape[1], dtype=torch.bool); hm2[4::NB] = True; lg0 = lg0.masked_fill(hm2[None], -1e9)
                            act = lg0.argmax(1); info_now["txt"] = f"instinct: {aname(act[0])}   moves learned {nseen}"
                        if a.dodge:   # reader reflex: the per-boss timing it has read (wind-up length, earliest delayed release) -> roll so the i-frames cover the hit
                            mv = int(sim.b_move[0]); hm = float(reader.holdmin[0, mv]); hm = hm if hm < 1e8 else 0.0
                            tta = (float(reader.wind[0, mv]) - float(reader.segf[0]) + hm) if int(sim.b_seg[0]) == 0 else hm - float(reader.segf[0])
                            if (float(reader.seen[0, mv]) > 0 and int(sim.b_state[0]) == 1 and int(sim.b_seg[0]) <= 1 and 8 <= tta <= 14 and int(sim.p_state[0]) in (IDLE, GUARD)
                                    and float((sim.b_pos[0] - sim.p_pos[0]).norm()) < 6 and float(sim.p_st[0]) > 0):
                                act = torch.tensor([3 * NB + 1]); info_now["txt"] = f"DODGE (read: hit in {tta / 30:.2f} s)   moves learned {nseen}"
                    elif a.search:
                        act, q, top, plan = net.search(l, a.k, a.depth, beta=a.beta)
                        info_now["txt"] = "PLAN: " + "  >  ".join(aname(x) for x in plan[0][:4].tolist())
                    else:
                        act = torch.distributions.Categorical(logits=net.heads(l)[0]).sample(); info_now["txt"] = "policy: " + aname(act[0])
                    tta = float(net.aux_t(l)[0]) * 30 / 30; sg = int(net.aux_seg(l)[0].argmax())
                    info_now["txt2"] = f"reads boss: {SEGN[sg]}" + (f", hits in {tta:.1f} s" if sg <= 1 else "")
                else:
                    lg, _, hx = net(o, hx); act = torch.distributions.Categorical(logits=lg).sample(); info_now["txt"] = "action: " + aname(act[0])
                info_now["txt"] = (a.title + "\n" if a.title else "") + f"fight {f + 1}/{a.fights}   " + info_now["txt"]
            o, r, d, inf = sim.step(act); done = bool(d[0])
        res = "WIN" if bool(inf["win"][0]) else ("LOSS" if bool(inf["lose"][0]) else "TIME")
        wins += res == "WIN"; print(f"fight {f + 1}: {res}  dmg {float(inf['dmg_dealt'][0]):.2f}  t {float(sim.t[0]) / 30:.0f}s", flush=True)
        for _ in range(45): frames.append(dict(frames[-1], txt=frames[-1]["txt"].split("\n")[0] + f"\nfight {f + 1}: {res}", ps=frames[-1]["ps"], pt=frames[-1]["pt"] + 1, bt=frames[-1]["bt"] + 1))
    tmp = tempfile.mkdtemp(); fp = os.path.join(tmp, "fight.jsonl")
    with open(fp, "w") as fh:
        for fr in frames: fh.write(json.dumps(fr) + "\n")
    avi = os.path.join(tmp, "out.avi")
    env = dict(os.environ); env.setdefault("DISPLAY", ":77")
    subprocess.run([GODOT, "--path", os.path.join(ROOT, "godot_arena2"), "--write-movie", avi, "--fixed-fps", "30", "--resolution", "960x540",
                    "--rendering-driver", "opengl3", "--", "mode=replay", f"file={fp}"], env=env, check=False, stdout=subprocess.DEVNULL, stderr=open(os.path.join(tmp, "godot.err"), "w"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", avi, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", a.out], check=True)
    print("wrote", a.out, "wins", wins, "/", a.fights, "frames", len(frames)); shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
