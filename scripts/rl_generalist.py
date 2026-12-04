"""H31: a generalist that reads the swing, trained across many bosses and bodies (PPO).

Aryan (Dec 1): "minor changes in the boss's moveset shouldn't mean it gets no damage or wins. if this happens change
the model and learning architecture". H26-H30 patched the model-based planner (flexible beliefs, weapon geometry, a
habit system, perceived tempo); none made it robust, because its decisions rest on per-move tables and hand-weighted
costs. This is the architectural change:
- No move labels. The observation is what a player sees in the lock-on view: where the boss's hands, head, feet and
  weapon are relative to me and how fast they move (4 stacked steps = 0.4 s of motion), shockwave fronts, my own
  state, stamina, HP. The policy has to read the swing itself, so a re-timed or re-ordered move is still the same
  picture.
- Experience across many bosses and bodies, like a player who has fought dozens: every episode is a fresh variant
  of bosses 9 and 10 (speed, lunge, damage, delays, strings), and the body cycles knight / duelist / greatsword. Held
  out for testing: variants 1-3 and the giant body.
- Learning from what actions earned (PPO, 54 actions every 0.1 s), with no hand-weighted costs: reward = 10 x boss HP
  fraction removed - 6 x my HP fraction lost, +3 for a win, -1 for a death.
The arena runs ~2,200 steps/s per headless process, so millions of steps fit in hours on 4 cores.
usage: python scripts/rl_generalist.py --steps 6000000 --out results/rl/gen1
       python scripts/rl_generalist.py --eval results/rl/gen1.pt --boss 9 --var 3 --emb giant --episodes 10
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATES = ["idle", "move", "guard", "roll", "light", "heavy", "heal", "hitstun", "guardbreak"]
NA, STACK = 54, 4
KD = float(os.environ.get("RL_KD", 20)); KT = float(os.environ.get("RL_KT", 3))   # gen2: dealing pays more; timeouts cost (gen1 learned to run away)
# gen3h: a human weighs its own HP and dying far more than gen2's reward did (taken 6, death -2 < timeout -3, so it traded
# heavies into swings). RL_KH = cost of losing a full HP bar, RL_KDEATH = cost of dying.
KH = float(os.environ.get("RL_KH", 6)); KDEATH = float(os.environ.get("RL_KDEATH", 2))
# gen4/gen5 (KH 14 or 9, boss 10 only) collapsed into fleeing: kept ~8 m away, rolled 60% of steps, 0 damage. Approaching
# costs hits before dodging is learned, so running away is a trap. gen6 adds what a person gets from a fight besides HP:
# a dodge or block through a swing feels good (RL_KDODGE per event), and hanging back is not playing (RL_KFAR per 0.1 s
# beyond 5 m). Both are small next to damage.
KDODGE = float(os.environ.get("RL_KDODGE", 0)); KFAR = float(os.environ.get("RL_KFAR", 0))
# gen7: gen6 healed within reach of a winding-up boss 55-73% of the time; pros heal at range after a string. A small cost
# for starting a flask within 3 m while a swing is coming (strike in < 1 s), RL_KHEAL.
KHEAL = float(os.environ.get("RL_KHEAL", 0))


ORACLE = os.environ.get("RL_ORACLE") == "1"   # H45 (RMA phase 1): privileged boss tempo appended to the policy input
_ORC = [0.0, 0.0]
def feats(o, prev):
    if o.get("var_spd") and os.environ.get("RL_ORACLE_ZERO") != "1": _ORC[0] = float(np.log(o["var_spd"])); _ORC[1] = float(np.log(o.get("var_spdmax") or o["var_spd"]))
    p = np.array(o["player_xy"], float); b = np.array(o["boss_xy"], float)
    f = b - p; d = float(np.linalg.norm(f)); f = f / max(d, 1e-6); s = np.array([-f[1], f[0]])
    def rel(q): r = np.array([q[0] - p[0], q[2] - p[1]]); return [float(r @ f) / 5, float(r @ s) / 5, q[1] / 3]
    pts = list(o["boss_bones"]) + list(o["blade"])
    x = []
    for q in pts: x += rel(q)
    ppts = (list(prev["boss_bones"]) + list(prev["blade"])) if prev is not None else pts
    for i in (1, 6, 7):                 # right hand, blade base, blade tip: velocity in my frame (per 0.1 s)
        a, c = rel(pts[i]), rel(ppts[i]); x += [(a[k] - c[k]) * 5 for k in range(3)]
    by = o["boss_yaw"]; bf = np.array([np.sin(by), np.cos(by)]); tp = -f
    x += [d / 5, float(bf @ tp), float(bf[0] * tp[1] - bf[1] * tp[0])]
    rg = [abs(float(np.hypot(p[0] - r[0], p[1] - r[1])) - r[2]) for r in o["rings"]]
    x += [min(rg) / 5 if rg else 2.0, float(len(rg) > 0)]
    x += [float(o["player_state"] == st) for st in STATES]
    x += [min(o["player_t"], 60) / 30, o["stamina"] / 100, o["player_hp"] / 100, o["flasks"] / 4,
          o["boss_hp"] / o["boss_hp_max"], float(o["phase"] == 2), (13.5 - float(np.linalg.norm(p))) / 13.5, float(o["boss_stun"] > 0)]
    if TAU:     # H31e: time to contact, tau = distance / closing speed (Lee 1976), for hand, blade base and tip. Humans time
        for i in (1, 6, 7):  # interceptions from tau, which stays right when a swing speeds up; gen7 timed rolls from pose
            dn = float(np.hypot(pts[i][0] - p[0], pts[i][2] - p[1])); dp = float(np.hypot(ppts[i][0] - p[0], ppts[i][2] - p[1]))
            v = (dp - dn) / 0.1; tau = dn / v if v > 0.3 else 9.0
            x += [min(tau, 2.0) / 2.0, float(v > 0.3)]
    return np.array(x, np.float32)


TAU = os.environ.get("RL_TAU") == "1"
# H35: perceptual-motor delay. The agent acts on what it saw RL_DELAY steps (x 0.1 s) ago, like a human's ~0.2 s
# visual reaction time. gen6-10 roll at the strike itself (median lead 0.0 s), which only a zero-latency agent can do;
# with a delay, being on time means anticipating, which is what pros do (rolls 0.1-0.3 s early).
DELAY = int(os.environ.get("RL_DELAY", 0))
TRIAL = int(os.environ.get("RL_TRIAL", 0))
# H35b: an internal forward model (Miall & Wolpert 1996; the cerebellum as a Smith predictor). With RL_FWD=1 a head
# predicts the current percept from the delayed stack, trained by supervision (the true current percept arrives
# 0.2 s later, so it is a learnable target), and the policy acts on [delayed stack, prediction]. The target rides at
# the end of the observation vector and is never an input to the policy.
FWD = os.environ.get("RL_FWD") == "1"
# H35c: memory of the boss's string. RL_LONG = extra past frames at these lags (steps before the newest delayed frame),
# e.g. 6,10,15,20 = 0.6-2 s back, so the policy can tell where in a string the boss is (people know when a combo ends).
LONG = [int(x) for x in os.environ.get("RL_LONG", "").split(",") if x]
BUF = STACK + DELAY + (max(LONG) if LONG else 0)
def present(st):
    n = len(st); short = st[n - DELAY - STACK:n - DELAY]; long = [st[n - 1 - DELAY - l] for l in LONG]
    return np.concatenate(short + long + ([st[-1]] if FWD else []) + ([np.array(_ORC, np.float32) * 3] if ORACLE else []))
# H33: perception gap proxy. The generalist reads exact engine bones; a pose net reads them with error (H17c: distance
# MAE 0.64 m, clock MAE 0.5 s on the old arena). RL_PNOISE = sigma (m) of per-keypoint noise, growing with distance
# (sigma * (1 + d/5), like pixels), plus a per-fight bias of the same size and RL_PDROP = share of frames where the
# detector fails and the last reading is held.
PNOISE = float(os.environ.get("RL_PNOISE", 0)); PDROP = float(os.environ.get("RL_PDROP", 0)); _PST = {}

PMODEL = json.load(open(os.environ["RL_PMODEL"])) if os.environ.get("RL_PMODEL") else None   # H34: real pose-net errors

def perceive(o, rng, key=0, new=False):
    if PMODEL is not None:      # per keypoint, axis (forward, side, height) and distance band, as measured on held-out renders
        p = np.array(o["player_xy"], float); b = np.array(o["boss_xy"], float); f = b - p; d = float(np.linalg.norm(f)); f /= max(d, 1e-6)
        sd = np.array([-f[1], f[0]]); k = min(int(np.searchsorted(PMODEL["bands"], d, side="right")) - 1, len(PMODEL["std"]) - 1)
        S = np.array(PMODEL["std"][k]); Bi = np.array(PMODEL["bias"][k]); pts = list(o["boss_bones"]) + list(o["blade"]); out = []
        rho = float(np.sqrt(max(PMODEL.get("rho_0p2s", 0.0), 0.0)))      # per 0.1 s step, from the measured 0.2 s correlation
        st = _PST.setdefault(("pm", key), {})
        if new or "z" not in st or len(st["z"]) != len(pts): st["z"] = rng.normal(0, 1, (len(pts), 3))
        st["z"] = rho * st["z"] + np.sqrt(1 - rho * rho) * rng.normal(0, 1, (len(pts), 3))
        for i, q in enumerate(pts):
            e = Bi[i] + S[i] * st["z"][i]; xy = np.array([q[0], q[2]]) + e[0] * f + e[1] * sd
            out.append([float(xy[0]), float(q[1] + e[2]), float(xy[1])])
        nb = len(o["boss_bones"]); o["boss_bones"], o["blade"] = out[:nb], out[nb:]
        return o
    if not PNOISE and not PDROP: return o
    st = _PST.setdefault(key, {})
    if new or "bias" not in st: st["bias"] = rng.normal(0, PNOISE, 3); st["last"] = None
    if st["last"] is not None and rng.random() < PDROP:
        o["boss_bones"], o["blade"] = st["last"]; return o
    d = float(np.linalg.norm(np.subtract(o["boss_xy"], o["player_xy"]))); sg = PNOISE * (1 + d / 5)
    n = lambda q: [float(q[k] + st["bias"][k] + rng.normal(0, sg)) for k in range(3)]
    o["boss_bones"] = [n(q) for q in o["boss_bones"]]; o["blade"] = [n(q) for q in o["blade"]]
    st["last"] = (o["boss_bones"], o["blade"]); return o
NF = 8 * 3 + 9 + 3 + 2 + len(STATES) + 8 + (6 if TAU else 0)


def ctrl_map(cid):
    """H49: a remapped controller. cid 0 = identity. Otherwise a fixed random scheme: stick rotated by k*45 deg and maybe
    mirrored (directions 1..8 are boss-relative compass steps), and the five buttons shuffled. Returns agent action -> game action."""
    if cid == 0: return np.arange(NA)
    r = np.random.default_rng(10007 * cid); k = int(r.integers(0, 8)); mir = bool(r.integers(0, 2)); bp = np.concatenate([[0], 1 + r.permutation(5)])
    dm = [0] + [1 + ((((-(d - 1)) if mir else (d - 1)) + k) % 8) for d in range(1, 9)]
    return np.array([dm[a // 6] * 6 + bp[a % 6] for a in range(NA)])
CTRL = int(os.environ.get("RL_CTRL", 0)); CTRLMIX = os.environ.get("RL_CTRLMIX") == "1"   # fixed scheme, or a new one per trial


def worker(conn, wid, boss, port, embs, seed):
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_VARMIX"] = "1"
    if os.environ.get("RL_FIXVAR"):          # adaptation runs: one fixed boss variant (e.g. 9001) instead of a fresh one per fight
        os.environ.pop("ARENA_VARMIX"); os.environ["ARENA_VAR"] = os.environ["RL_FIXVAR"]
    from godot_env import GodotArena
    rng = np.random.default_rng(seed); ep = 0; g = None; nst = 0
    def start():
        nonlocal g, nst
        if g is not None:
            try: g.close()
            except Exception: pass
            try: g.proc.kill()
            except Exception: pass
        nst += 1                                     # a fresh port each restart (the old process may hold the last one)
        os.environ["ARENA_EMB"] = str(rng.choice(embs)); g = GodotArena(port=port + 1000 * (nst % 20), boss=boss)
    cmap = ctrl_map(CTRL)
    def reset():
        nonlocal ep, cmap
        for attempt in range(5):
            try:
                if ep % 150 == 0 or attempt > 0: start()
                ep += 1
                if CTRLMIX and (not TRIAL or (ep - 1) % TRIAL == 0): cmap = ctrl_map(int(rng.integers(1, 10**6)))   # held-out schemes use ids >= 10**6
                if TRIAL:      # H38 (RL^2): the same boss variant for TRIAL fights in a row, then a new one
                    tid = (ep - 1) // TRIAL; var = 100 + ((seed * 1000 + tid) * 7919) % 100000; var += 1000 if 9000 <= var < 10000 else 0; var += (200000 if os.environ.get("ARENA_WIDE") == "1" else 0) + (400000 if os.environ.get("ARENA_RHYTHM") == "1" else 0)
                    o = perceive(g.reset(int(seed * 100000 + ep), var=var), rng, new=True)
                else: o = perceive(g.reset(int(seed * 100000 + ep)), rng, new=True)
                fs = feats(o, None)
                return o, [fs] * BUF
            except (ConnectionError, OSError, ValueError, AttributeError, KeyError):     # KeyError: arena sent an error reply
                continue
        raise RuntimeError("arena failed 5 times")
    o, st = reset()
    while True:
        cmd, a = conn.recv()
        if cmd == "close": g.close(); break
        if cmd == "obs": conn.send(present(st)); continue
        try: o2 = perceive(g.step(int(cmap[int(a)]), 3), rng)
        except (ConnectionError, OSError, ValueError, AttributeError):          # arena crashed: end the episode, start a fresh one
            o, st = reset(); conn.send((present(st), 0.0, True, None)); continue
        r = KD * (o["boss_hp"] - o2["boss_hp"]) / o2["boss_hp_max"] - KH * (o["player_hp"] - o2["player_hp"]) / 100
        ev = o2.get("events", {}) or {}
        r += KDODGE * (("dodged" in ev) + 0.5 * ("blocked" in ev)) - KFAR * (np.linalg.norm(np.subtract(o2["boss_xy"], o2["player_xy"])) > 5)
        if KHEAL and o2["player_state"] == "heal" and o["player_state"] != "heal" and o.get("strike_in", 99) < 1.0 \
                and np.linalg.norm(np.subtract(o["boss_xy"], o["player_xy"])) < 3: r -= KHEAL
        info = None
        if o2["done"]:
            r += 5.0 if o2["outcome"] == "win" else (-KDEATH if o2["outcome"] == "death" else -KT)     # running out the clock is a loss too
            info = dict(outcome=o2["outcome"], dmg=1 - o2["boss_hp"] / o2["boss_hp_max"], boss=boss, var_fp=o2.get("var_fp"), trial_end=bool(TRIAL and ep % TRIAL == 0))
            o, st = reset()
        else:
            st = st[1:] + [feats(o2, o)]; o = o2
        conn.send((present(st), r, info is not None, info))


class Net(nn.Module):
    def __init__(s, n_in):
        super().__init__(); s.fwd = FWD and n_in == NF * (STACK + 1); s.aux = torch.zeros(())
        if s.fwd: s.fm = nn.Sequential(nn.Linear(NF * STACK, 256), nn.Tanh(), nn.Linear(256, NF))
        s.body = nn.Sequential(nn.Linear(n_in, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
        s.pi = nn.Linear(256, NA); s.v = nn.Linear(256, 1)

    def forward(s, x):
        if s.fwd:
            xd, y = x[:, :NF * STACK], x[:, NF * STACK:]; pred = s.fm(xd); s.aux = ((pred - y) ** 2).mean()
            x = torch.cat([xd, pred.detach()], 1)
        h = s.body(x); return s.pi(h), s.v(h).squeeze(-1)


def train(a):
    torch.set_num_threads(2); torch.manual_seed(a.seed)
    bl = [int(x) for x in a.bosses.split(",")]; bosses = [bl[i % len(bl)] for i in range(a.envs)]
    pipes, procs = [], []
    for i in range(a.envs):
        c1, c2 = mp.Pipe(); pr = mp.Process(target=worker, args=(c2, i, bosses[i], a.port + i, ["knight", "duelist", "greatsword"], a.seed * 10 + i), daemon=True)
        pr.start(); pipes.append(c1); procs.append(pr)
    for c in pipes: c.send(("obs", None))
    obs = np.stack([c.recv() for c in pipes])
    net = Net(obs.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    if a.init and os.path.exists(a.init):
        sd = torch.load(a.init); w = sd["body.0.weight"]; want = net.state_dict()["body.0.weight"].shape[1]
        if LONG and w.shape[1] == NF * STACK and want == NF * (STACK + len(LONG)):   # long-lag frames added: zero weights
            sd["body.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], NF * len(LONG))], 1); w = sd["body.0.weight"]
        if FWD and w.shape[1] == NF * STACK and want == NF * (STACK + 1):   # forward model added: zero weights on its prediction
            sd["body.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], NF)], 1); w = sd["body.0.weight"]
            sd.update({k: v for k, v in net.state_dict().items() if k.startswith("fm.")})
        if w.shape[1] != want:          # new per-frame features appended (e.g. tau): zero weights for them, old ones kept
            old = w.shape[1] // STACK; new = want // STACK; w2 = torch.zeros(w.shape[0], want)
            for k in range(STACK): w2[:, k * new:k * new + old] = w[:, k * old:(k + 1) * old]
            sd["body.0.weight"] = w2
        net.load_state_dict(sd)
    T = a.rollout; E = a.envs; total = 0; t0 = time.time(); hist = []; upd = 0
    os.makedirs(os.path.dirname(a.out), exist_ok=True); logf = open(a.out + ".log.jsonl", "a")
    while total < a.steps:
        B = dict(o=np.zeros((T, E, obs.shape[1]), np.float32), a=np.zeros((T, E), np.int64), lp=np.zeros((T, E), np.float32),
                 v=np.zeros((T, E), np.float32), r=np.zeros((T, E), np.float32), d=np.zeros((T, E), np.float32))
        for t in range(T):
            with torch.no_grad():
                lg, v = net(torch.from_numpy(obs)); dist = torch.distributions.Categorical(logits=lg); act = dist.sample()
            B["o"][t] = obs; B["a"][t] = act.numpy(); B["lp"][t] = dist.log_prob(act).numpy(); B["v"][t] = v.numpy()
            for c, ac in zip(pipes, act.numpy()): c.send(("step", ac))
            res = [c.recv() for c in pipes]
            obs = np.stack([x[0] for x in res]); B["r"][t] = [x[1] for x in res]; B["d"][t] = [x[2] for x in res]
            for x in res:
                if x[3] is not None:
                    hist.append(x[3])
                    if os.environ.get("RL_EPLOG"):      # per-episode log (deaths-to-first-win)
                        open(os.environ["RL_EPLOG"], "a").write(json.dumps(dict(ep=len(hist), step=total, **x[3])) + "\n")
        total += T * E
        with torch.no_grad(): _, vl = net(torch.from_numpy(obs))
        adv = np.zeros((T, E), np.float32); last = np.zeros(E, np.float32); nv = vl.numpy()
        for t in reversed(range(T)):
            nd = 1 - B["d"][t]; delta = B["r"][t] + a.gamma * nv * nd - B["v"][t]
            last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = B["v"][t]
        ret = adv + B["v"]
        O = torch.from_numpy(B["o"].reshape(T * E, -1)); A = torch.from_numpy(B["a"].reshape(-1)); LP = torch.from_numpy(B["lp"].reshape(-1))
        AD = torch.from_numpy(adv.reshape(-1)); RT = torch.from_numpy(ret.reshape(-1)); AD = (AD - AD.mean()) / (AD.std() + 1e-8)
        for _ in range(int(os.environ.get("RL_EPOCHS", 4))):        # H36d: more passes over each fight's data
            for idx in torch.randperm(T * E).split(int(os.environ.get("RL_MB", 512))):
                lg, v = net(O[idx]); dist = torch.distributions.Categorical(logits=lg); lp = dist.log_prob(A[idx])
                ratio = torch.exp(lp - LP[idx]); s1 = ratio * AD[idx]; s2 = torch.clamp(ratio, 0.8, 1.2) * AD[idx]
                loss = -torch.min(s1, s2).mean() + 0.5 * ((v - RT[idx]) ** 2).mean() - a.ent * dist.entropy().mean() + 5.0 * net.aux
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        upd += 1
        if upd % 10 == 0:
            h = hist[-60:]
            rec = dict(aux=round(float(net.aux), 4), steps=total, sps=round(total / (time.time() - t0)), episodes=len(hist),
                       dmg=round(float(np.mean([x["dmg"] for x in h])), 3) if h else None,
                       wins=sum(x["outcome"] == "win" for x in h), deaths=sum(x["outcome"] == "death" for x in h), n=len(h))
            print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + "\n"); logf.flush()
            torch.save(net.state_dict(), a.out + ".pt")
    torch.save(net.state_dict(), a.out + ".pt")
    for c in pipes: c.send(("close", None))


def evaluate(a):
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_EMB"] = a.emb; os.environ["ARENA_VAR"] = str(a.var)
    os.environ.pop("ARENA_VARMIX", None)
    from godot_env import GodotArena
    PN = None; PNERR = []
    if a.posenet:               # H34 closed loop: render each frame, read the boss's keypoints with the pose net
        from pose_net2 import PoseNet; from PIL import Image
        PN = PoseNet(); PN.load_state_dict(torch.load(a.posenet)); PN.eval(); tmp = os.path.abspath(f"results/.pn_{a.port}.png")
        def see(o):
            if os.environ.get("PN_RESIZE", "1") == "1":     # match training: 320x180 shot, PIL resize (training frames were made this way)
                g.shot(tmp, 320, 180); im = Image.open(tmp).convert("RGB").resize((192, 108))
            else:
                g.shot(tmp, 192, 108); im = Image.open(tmp).convert("RGB")
            x = torch.from_numpy(np.array(im, np.uint8)).permute(2, 0, 1)[None]
            true = list(o["boss_bones"]) + list(o["blade"])
            with torch.no_grad(): y = PN(x)[0].numpy()
            p = np.array(o["player_xy"], float); b = np.array(o["boss_xy"], float); f = b - p; f /= max(np.linalg.norm(f), 1e-6)
            sd = np.array([-f[1], f[0]]); out = []
            for i in range(8):
                xy = p + y[3 * i] * 5 * f + y[3 * i + 1] * 5 * sd; out.append([float(xy[0]), float(y[3 * i + 2] * 3), float(xy[1])])
            PNERR.append(float(np.mean([np.linalg.norm(np.subtract(out[i], true[i])) for i in range(8)])))
            o["boss_bones"], o["blade"] = out[:6], out[6:]; return o
    g = GodotArena(port=a.port, boss=a.boss, movie=a.movie or None, render=bool(a.posenet) and not a.movie); st = torch.load(a.eval); net = Net(st["body.0.weight"].shape[1]); net.load_state_dict(st); net.eval()
    rng = np.random.default_rng(a.seed); out = []; tf = open(a.trace, "w") if a.trace else None
    for k in range(a.episodes):
        o = perceive(g.reset(1000 * a.seed + 3000 + k), rng, new=True); o = see(o) if PN else o; S = [feats(o, None)] * BUF
        while not o["done"]:
            with torch.no_grad(): lg, _ = net(torch.from_numpy(present(S))[None])
            act = int(torch.distributions.Categorical(logits=lg[0]).sample())
            o2 = perceive(g.step(act, 3), rng); o2 = see(o2) if PN else o2
            if a.trace:                    # same telemetry as LP_TRACE, so exchange_sheets.py works on the generalist
                tf.write(json.dumps(dict(seed=1000 * a.seed + k, step=k, d=round(float(np.linalg.norm(np.subtract(o2["boss_xy"], o2["player_xy"]))), 2),
                    si=round(o.get("strike_in", 99), 2), boss=o["boss_move"], me=o["player_state"], pt=o["player_t"], act=act,
                    ev=list(o2.get("events", {})), hp=round(o2["player_hp"]), bhp=round(o2["boss_hp"]),
                    pr=round(float(np.linalg.norm(o2["player_xy"])), 2))) + "\n")
            S = S[1:] + [feats(o2, o)]; o = o2
        out.append(dict(outcome=o["outcome"], dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3), hp=o["player_hp"], var_fp=o.get("var_fp"), var_spd=o.get("var_spd"), var_spdmax=o.get("var_spdmax")))
    g.close()
    r = dict(boss=a.boss, var=a.var, var_fp=sorted({x["var_fp"] for x in out if x["var_fp"] is not None}), var_spd=out[0].get("var_spd") if out else None, var_spdmax=out[0].get("var_spdmax") if out else None, emb=a.emb, episodes=len(out), dmg=round(float(np.mean([x["dmg"] for x in out])), 3),
             wins=sum(x["outcome"] == "win" for x in out), deaths=sum(x["outcome"] == "death" for x in out))
    if PNERR: r["pose_err_m_mean"] = round(float(np.mean(PNERR)), 3); r["pose_err_m_median"] = round(float(np.median(PNERR)), 3)
    print(json.dumps(r))
    if a.log: open(a.log, "a").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6_000_000); ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--rollout", type=int, default=512); ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--port", type=int, default=27000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/rl/gen1"); ap.add_argument("--bosses", default="9,10"); ap.add_argument("--init", default="")
    ap.add_argument("--eval", default=""); ap.add_argument("--boss", type=int, default=9); ap.add_argument("--var", type=int, default=0)
    ap.add_argument("--emb", default="knight"); ap.add_argument("--episodes", type=int, default=10); ap.add_argument("--log", default=""); ap.add_argument("--movie", default=""); ap.add_argument("--trace", default=""); ap.add_argument("--posenet", default="")
    a = ap.parse_args()
    evaluate(a) if a.eval else train(a)
