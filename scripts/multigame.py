"""X2: one agent across games. Every engine is wrapped behind the same semantic interface:

semantic observation (14 per frame, stacked 4): distance, opponent forward/side offset in my frame, opponent facing me,
  opponent attacking, fraction of its wind-up elapsed, in its active window, my hp, its hp, my stamina,
  I am busy (can't act), I am evading (i-frames / dodge), I am attacking, opponent staggered
semantic action (20): move {none, toward, away, left, right} x button {none, light, heavy, evade}
plus each game's own raw features, which go through a small per-game adapter (new games start with a fresh adapter).

The core (shared MLP + policy and value heads) is what should carry over to a held-out game.
Engines: godot (our arena, boss 10, real variants), rotten (Rotten Souls, browser), footsies (FootsiesGym, scripted opponent).
"""
import argparse, collections, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NS, STACK, NAS = 14, 4, 54
MOVES = ["none", "toward", "toward-left", "left", "away-left", "away", "away-right", "right", "toward-right"]   # opponent-relative, counter-clockwise
BUTTONS = ["none", "evade", "light", "guard", "heal", "heavy"]                                              # same order as our arena
DIRV = [(0, 0)] + [(-math.sin(k * math.pi / 4), math.cos(k * math.pi / 4)) for k in range(8)]              # (right, toward) unit stick
KD, KH = 20.0, 9.0


def sem_action(k): return MOVES[k // 6], BUTTONS[k % 6]


def godot_to_sem(a54):
    """Identity: the semantic actions use our arena's layout (9 opponent-relative directions x 6 buttons)."""
    return int(a54)


# ---------------------------------------------------------------- engines
class GodotEnv:
    name = "godot"; TMAX = 2400
    def __init__(s, port, seed):
        os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_EMB"] = "knight"; os.environ["ARENA_VARMIX"] = "1"
        os.environ.setdefault("RL_TAU", "1"); os.environ.setdefault("ARENA_WIDE", "0")
        import rl_generalist as G; from godot_env import GodotArena
        s.G = G; s.g = GodotArena(port=port, boss=10); s.seed = seed; s.ep = 0; s.rng = np.random.default_rng(seed)
        s.raw_dim = G.NF
    def reset(s):
        s.ep += 1; o = s.G.perceive(s.g.reset(int(s.seed * 100000 + s.ep)), s.rng, new=True); s.o = o; s.t = 0
        return s.sem(o), s.G.feats(o, None)
    def sem(s, o):
        p = np.array(o["player_xy"]); b = np.array(o["boss_xy"]); f = b - p; d = float(np.linalg.norm(f)) + 1e-6
        py = o["player_yaw"]; fw = np.array([math.sin(py), math.cos(py)]); rt = np.array([fw[1], -fw[0]])
        by = o["boss_yaw"]; bf = np.array([math.sin(by), math.cos(by)])
        atk = o["boss_move"] not in ("idle", "walk", "strafe", "stunned")
        si = o.get("strike_in", 99.0); wind = (o["boss_t"] / (o["boss_t"] + si)) if (atk and 0 <= si < 50) else (1.0 if atk and si < 0 else 0.0)
        return np.array([d / 4, float(f @ fw) / 4, float(f @ rt) / 4, float(-f @ bf) / d, float(atk), min(1.0, wind), float(atk and -0.35 < si < 0),
                         o["player_hp"] / 100, o["boss_hp"] / o["boss_hp_max"], o["stamina"] / 100, float(not o["free"]),
                         float(o["player_state"] == "roll"), float(o["player_state"] in ("light", "heavy")), float(o["boss_stun"] > 0)], np.float32)
    def step(s, k):
        return s.step_raw(k)
    def step_raw(s, a54):
        o2 = s.G.perceive(s.g.step(int(a54), 3), s.rng); o = s.o; s.t += 1
        r = KD * (o["boss_hp"] - o2["boss_hp"]) / o2["boss_hp_max"] - KH * (o["player_hp"] - o2["player_hp"]) / 100
        done = bool(o2["done"]) or s.t >= s.TMAX; info = None
        if done:
            win = o2.get("outcome") == "win"; r += 5.0 if win else -4.0; info = dict(win=int(win), dmg=round(1 - o2["boss_hp"] / o2["boss_hp_max"], 3))
        raw = s.G.feats(o2, o); s.o = o2
        return s.sem(o2), raw, r, done, info


class RottenEnv:
    name = "rotten"; TMAX = 1500
    def __init__(s, url):
        import rotten_arena as RA
        s.RA = RA; s.g = RA.Game(url); s.raw_dim = RA.NF
    def reset(s):
        s.o = s.g.call({"cmd": "reset"}); s.t = 0; return s.sem(s.o), s.RA.feats(s.o)
    def sem(s, o):
        px, pz = o["p"]; bx, bz = o["b"]; dx, dz = bx - px, bz - pz; d = math.hypot(dx, dz) + 1e-6
        yaw = o["pyaw"]; fw = (math.sin(yaw), math.cos(yaw)); rt = (fw[1], -fw[0]); by = o["byaw"]; bf = (math.sin(by), math.cos(by))
        atk = bool(o["batk"]); w0, w1 = o["bwin"]; pr = o["bprog"]
        return np.array([d / 6, (dx * fw[0] + dz * fw[1]) / 6, (dx * rt[0] + dz * rt[1]) / 6, -(dx * bf[0] + dz * bf[1]) / d, float(atk),
                         min(1.0, pr / max(w0, 1e-3)) if atk else 0.0, float(atk and w0 <= pr <= w1), o["php"], o["bhp"], o["pst"],
                         float(o["pstate"] in ("dodge", "attack", "hit")), float(o["pstate"] == "dodge"), float(o["pstate"] == "attack"),
                         float(o["bstate"] == "hit")], np.float32)
    def step(s, k):
        mx, my = DIRV[k // 6]; bt = BUTTONS[k % 6]       # no guard or flasks in this game: those buttons do nothing
        o2 = s.g.call({"cmd": "step", "a": dict(mx=mx, my=my, run=False, press={"light": "light", "heavy": "heavy", "evade": "dodge"}.get(bt, "")), "n": 3,
                                 **({"shot": s.shot()} if getattr(s, "shot", None) else {})})
        o = s.o; s.t += 1; r = KD * (o["bhp"] - o2["bhp"]) - KH * (o["php"] - o2["php"]); done = o2["bhp"] <= 0 or o2["php"] <= 0 or s.t >= s.TMAX; info = None
        if done:
            win = o2["bhp"] <= 0; r += 5.0 if win else -4.0; info = dict(win=int(win), dmg=round(1 - o2["bhp"], 3))
        s.o = o2; return s.sem(o2), s.RA.feats(o2), r, done, info


class CatsEnv:
    """Cat's Godot 4 souls-like template (public domain): the player vs one of its enemies (engines/cats_souls)."""
    name = "cats"; TMAX = 1200
    def __init__(s, port, knobs):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engines", "cats_souls"))
        from cats_env import CatsGame
        s.g = CatsGame(port, knobs); s.raw_dim = 16; s.ep = 0
    def raw(s, o):
        px, pz = o["p"]; ex, ez = o["e"]
        return np.array([ex - px, ez - pz, math.sin(o["pyaw"]), math.cos(o["pyaw"]), math.sin(o["eyaw"]), math.cos(o["eyaw"]), o["php"], o["ehp"],
                         min(o["estate_t"], 120) / 60] + [float(o["estate"] == k) for k in range(6)] + [float(o["guard"])], np.float32)
    def reset(s):
        s.ep += 1; s.o = s.g.call({"cmd": "reset", "seed": s.ep}); s.t = 0; return s.sem(s.o), s.raw(s.o)
    def sem(s, o):
        px, pz = o["p"]; ex, ez = o["e"]; dx, dz = ex - px, ez - pz; d = math.hypot(dx, dz) + 1e-6
        yaw = o["pyaw"]; fw = (math.sin(yaw), math.cos(yaw)); rt = (fw[1], -fw[0]); ey = o["eyaw"]; ef = (math.sin(ey), math.cos(ey))
        atk = o["estate"] == 3; wind = min(1.0, o["estate_t"] / 30) if atk else 0.0      # Godot-side state ATTACK; ~0.5 s wind-up
        return np.array([d / 4, (dx * fw[0] + dz * fw[1]) / 4, (dx * rt[0] + dz * rt[1]) / 4, -(dx * ef[0] + dz * ef[1]) / d, float(atk), wind,
                         float(atk and 20 <= o["estate_t"] <= 45), o["php"], o["ehp"], 1.0, float(o["pstate"] not in (0, 4)),
                         float(o["pstate"] == 3), float(o["pstate"] == 6), float(o["estate"] == 4)], np.float32)
    def step(s, k):
        mx, my = DIRV[k // 6]; bt = BUTTONS[k % 6]
        o2 = s.g.call({"cmd": "step", "mx": mx, "my": my, "btn": {"none": ""}.get(bt, bt), "n": 6})
        if "ehp" not in o2: raise RuntimeError(f"cats bridge reply: {o2} after {s.o}")
        o = s.o; s.t += 1; r = KD * (o["ehp"] - o2["ehp"]) - KH * (o["php"] - o2["php"]); done = bool(o2["done"]) or s.t >= s.TMAX; info = None
        if done:
            win = bool(o2["win"]); r += 5.0 if win else -4.0; info = dict(win=int(win), dmg=round(1 - o2["ehp"], 3), steps=s.t, lost=o2.get("lost", 0))
        s.o = o2; return s.sem(o2), s.raw(o2), r, done, info


class FootsiesEnv:
    """One Footsies game vs a scripted opponent. One fight = one round."""
    name = "footsies"
    def __init__(s, opp, seed):
        import footsies_arena as FA
        s.FA = FA; s.env = FA.FootsiesCEnv(num_envs=1, max_t=1000); s.opp = FA.Opponent(opp, 1, np.random.default_rng(seed)); s.raw_dim = 88
    def reset(s):
        s.obs = s.env.reset()["p1"][0].copy(); s.f = s.env.raw_fields(); return s.sem(s.f), s.obs
    def sem(s, f):
        x1, x2 = float(f["p1_position_x"][0]), float(f["p2_position_x"][0]); d = abs(x2 - x1) + 1e-6
        a2 = int(f["p2_current_action_id"][0]); a1 = int(f["p1_current_action_id"][0]); atk = a2 in (100, 105, 110, 115)
        fr, fc = float(f["p2_current_action_frame"][0]), max(1.0, float(f["p2_current_action_frame_count"][0])); pr = fr / fc
        return np.array([d / 3, d / 3, 0.0, 1.0, float(atk), min(1.0, pr / 0.3) if atk else 0.0, float(atk and 0.3 <= pr <= 0.6),
                         float(f["p1_vital_health"][0]), float(f["p2_vital_health"][0]), float(f["p1_guard_health"][0]) / 3,
                         float(not f["p1_is_always_cancelable"][0]), float(a1 in (301, 305, 306, 350, 11)), float(a1 in (100, 105, 110, 115)),
                         float(f["p2_is_in_hit_stun"][0])], np.float32)
    def step(s, k):
        d, bt = k // 6, BUTTONS[k % 6]; mv = "toward" if d in (1, 2, 8) else ("away" if d in (4, 5, 6) else "none")   # 1-D game: keep the forward/back part
        if bt == "light": a = {"toward": 5, "away": 4}.get(mv, 3)
        elif bt == "heavy": a = 4
        elif bt in ("evade", "guard"): a = 1           # backing off is both the dodge and the block in Footsies
        else: a = {"toward": 2, "away": 1}.get(mv, 0)
        p2 = s.opp.act(s.f); o, r, term, trunc = s.env.step({"p1": np.array([a]), "p2": p2})
        done = bool(term["p1"][0] or trunc["p1"][0]); rew = float(r["p1"][0]); info = dict(win=int(rew > 0), dmg=float(rew > 0)) if done else None
        s.obs = o["p1"][0].copy(); s.f = s.env.raw_fields()
        return s.sem(s.f), s.obs, 5.0 * rew, done, info


# ---------------------------------------------------------------- agent
class Agent(nn.Module):
    def __init__(s, raw_dims, h=256, ad=64):
        super().__init__()
        s.adapters = nn.ModuleDict({g: nn.Linear(d * STACK, ad) for g, d in raw_dims.items()})
        s.core = nn.Sequential(nn.Linear(NS * STACK + ad, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh()); s.pi = nn.Linear(h, NAS); s.v = nn.Linear(h, 1)
    def add_game(s, g, d, ad=64):
        s.adapters[g] = nn.Linear(d * STACK, ad); nn.init.zeros_(s.adapters[g].weight); nn.init.zeros_(s.adapters[g].bias)
    def forward(s, g, sem, raw):
        z = s.core(torch.cat([sem, torch.tanh(s.adapters[g](raw))], 1)); return s.pi(z), s.v(z).squeeze(-1)


def make_envs(spec, seed, url):
    envs = []; port = 47000 + 200 * (seed % 20)
    for i, g in enumerate(spec.split(",")):
        if g == "godot": envs.append(GodotEnv(port + 10 * i, seed * 10 + i))
        elif g.startswith("rotten"): envs.append(RottenEnv(url if g == "rotten" else url.replace("&rlhard", "") + g[len("rotten"):]))
        elif g.startswith("cats"): envs.append(CatsEnv(port + 10 * i, g[len("cats"):].lstrip(":")))
        elif g.startswith("footsies"): envs.append(FootsiesEnv(g.split(":")[1] if ":" in g else "battleai", seed * 10 + i))
    return envs


def train(a):
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    envs = make_envs(a.envs, a.seed, a.url); games = sorted({e.name for e in envs})
    net = Agent({e.name: e.raw_dim for e in envs})
    if a.init:
        sd = torch.load(a.init); own = net.state_dict()
        keep = {k: v for k, v in sd.items() if k.startswith(("core", "pi", "v")) or (a.keep_adapters and k in own and own[k].shape == v.shape)}
        net.load_state_dict(keep, strict=False)
        for g in games:
            if f"adapters.{g}.weight" not in keep: net.add_game(g, [e for e in envs if e.name == g][0].raw_dim)
    if a.freeze_core:
        for n_, p_ in net.named_parameters():
            if not n_.startswith("adapters"): p_.requires_grad = False
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=a.lr)
    cur = []
    for e in envs:
        sm, rw = e.reset(); cur.append(([sm] * STACK, [rw] * STACK))
    fights = []; upd = 0; t0 = time.time(); logf = open(a.eplog, "a") if a.eplog else None; E = len(envs); best = -1.0
    while len(fights) < a.fights and (a.steps == 0 or upd * a.rollout * E < a.steps):
        B = collections.defaultdict(list)
        for t in range(a.rollout):
            acts, lps, vs = [], [], []
            for i, e in enumerate(envs):
                S = torch.from_numpy(np.concatenate(cur[i][0]))[None]; Rw = torch.from_numpy(np.concatenate(cur[i][1]).astype(np.float32))[None]
                with torch.no_grad(): lg, v = net(e.name, S, Rw)
                d = torch.distributions.Categorical(logits=lg[0]); k = d.sample(); acts.append(int(k)); lps.append(d.log_prob(k)); vs.append(v[0])
                B[("s", i)].append(S[0]); B[("w", i)].append(Rw[0])
            rs, ds = [], []
            for i, e in enumerate(envs):
                sm, rw, r, done, info = e.step(acts[i])
                if done:
                    fights.append(dict(game=e.name, **info))
                    if logf: logf.write(json.dumps(dict(fight=len(fights), upd=upd, game=e.name, **info)) + "\n"); logf.flush()
                    sm, rw = e.reset(); cur[i] = ([sm] * STACK, [rw] * STACK)
                else:
                    cur[i] = (cur[i][0][1:] + [sm], cur[i][1][1:] + [rw])
                rs.append(r); ds.append(float(done))
            B["a"].append(torch.tensor(acts)); B["lp"].append(torch.stack(lps)); B["v"].append(torch.stack(vs)); B["r"].append(torch.tensor(rs)); B["d"].append(torch.tensor(ds))
        nv = []
        for i, e in enumerate(envs):
            with torch.no_grad(): nv.append(net(e.name, torch.from_numpy(np.concatenate(cur[i][0]))[None], torch.from_numpy(np.concatenate(cur[i][1]).astype(np.float32))[None])[1][0])
        nv = torch.stack(nv); T = a.rollout; R = torch.stack(B["r"]).float(); D = torch.stack(B["d"]); V = torch.stack(B["v"]); adv = torch.zeros(T, E); last = torch.zeros(E)
        for t in reversed(range(T)):
            nd = 1 - D[t]; delta = R[t] + a.gamma * nv * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = V[t]
        ret = adv + V; advn = (adv - adv.mean()) / (adv.std() + 1e-8)
        if a.pergame:   # normalise advantages within each game, so a game with small rewards (Footsies +-1) is not drowned out
            for g in games:
                idx = [i for i, e in enumerate(envs) if e.name == g]; x = adv[:, idx]; advn[:, idx] = (x - x.mean()) / (x.std() + 1e-8)
        A = torch.stack(B["a"]); LP = torch.stack(B["lp"])
        if a.lr > 0:
            for _ in range(a.epochs):
                loss = 0.0
                for g in games:
                    idx = [i for i, e in enumerate(envs) if e.name == g]
                    S = torch.cat([torch.stack(B[("s", i)]) for i in idx]); Rw = torch.cat([torch.stack(B[("w", i)]) for i in idx])
                    Ag = torch.cat([A[:, i] for i in idx]); LPg = torch.cat([LP[:, i] for i in idx]); ADg = torch.cat([advn[:, i] for i in idx]); RTg = torch.cat([ret[:, i] for i in idx])
                    lg, v = net(g, S, Rw); d = torch.distributions.Categorical(logits=lg); ratio = torch.exp(d.log_prob(Ag) - LPg)
                    loss = loss + (-torch.min(ratio * ADg, torch.clamp(ratio, 0.8, 1.2) * ADg).mean() + 0.5 * ((v - RTg) ** 2).mean() / ((RTg.var().item() + 1.0) if a.pergame else 1.0) - a.ent * d.entropy().mean()) * len(idx) / E
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        upd += 1
        if upd % 5 == 0:
            rec = dict(upd=upd, steps=upd * T * E, fights=len(fights), sps=round(upd * T * E / (time.time() - t0), 1))
            for g in games:
                h = [x for x in fights if x["game"] == g][-50:]; rec[g] = round(float(np.mean([x["win"] for x in h])), 3) if h else None
            print(json.dumps(rec), flush=True)
            if a.out: torch.save(net.state_dict(), a.out)
            sc = [rec[g] for g in games]
            if a.out and None not in sc and float(np.mean(sc)) >= best: best = float(np.mean(sc)); torch.save(net.state_dict(), a.out.replace(".pt", "_best.pt"))
    if a.out: torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="godot,godot,footsies:battleai,footsies:turtle", help="comma list; rotten&rldmg=... for variants")
    ap.add_argument("--url", default="http://localhost:5173/?rl&mudo&baixo&rldmg=2.5&rlcd=0.6&rlspd=1.2")
    ap.add_argument("--fights", type=int, default=10**9); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=""); ap.add_argument("--keep_adapters", action="store_true"); ap.add_argument("--freeze_core", action="store_true")
    ap.add_argument("--pergame", action="store_true", help="per-game advantage normalisation and value-loss scaling")
    ap.add_argument("--out", default=""); ap.add_argument("--eplog", default="")
    train(ap.parse_args())
