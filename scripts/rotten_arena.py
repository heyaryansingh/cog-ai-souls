"""Engine 3: Rotten Souls (MIT, Three.js browser souls-like), through engines/rotten_souls (RL bridge + Node driver).

Egocentric, label-light features like our arena's: boss position and facing in the player's frame, the boss's current
attack (one-hot over its 3 attacks), clip progress, damage window, telegraph, phase, health and stamina, player state.
Actions: 9 stick directions (boss-relative because the camera is locked on) x 4 buttons (none, dodge, light, heavy).
One fight = until someone dies or TMAX steps. Each step = 3 ticks of 1/30 s (0.1 s), as in our arena.
Learner: slow-regime PPO (full-batch, 3 epochs, lr 2e-4), several browser instances in parallel.
"""
import argparse, collections, json, math, os, subprocess, time
import numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); DRIVER = os.path.join(HERE, "..", "engines", "rotten_souls", "driver.js")
ATTACKS = ["corte alto", "varredura", "estocada"]; PSTATES = ["idle", "walk", "run", "dodge", "attack", "hit", "dead"]
BSTATES = ["dormant", "idle", "approach", "attack", "hit", "roar", "dead"]; BUTTONS = ["", "dodge", "light", "heavy"]
DIRS = [(0, 0)] + [(math.sin(k * math.pi / 4), math.cos(k * math.pi / 4)) for k in range(8)]   # 1 = toward the boss, then clockwise
NA = 9 * 4; KD, KH, TMAX = 20.0, 9.0, 1500


class Game:
    def __init__(s, url):
        s.p = subprocess.Popen(["node", DRIVER, url], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        assert json.loads(s.p.stdout.readline()).get("ready")

    def call(s, m):
        s.p.stdin.write(json.dumps(m) + "\n"); return json.loads(s.p.stdout.readline())

    def close(s):
        try: s.p.stdin.write('{"cmd":"quit"}\n'); s.p.wait(10)
        except Exception: s.p.kill()


def feats(o):
    px, pz = o["p"]; bx, bz = o["b"]; dx, dz = bx - px, bz - pz; d = math.hypot(dx, dz) + 1e-6
    yaw = o["pyaw"]; f = (math.sin(yaw), math.cos(yaw)); r = (f[1], -f[0])
    rel = [(dx * f[0] + dz * f[1]) / 10, (dx * r[0] + dz * r[1]) / 10, d / 10]
    by = o["byaw"]; bf = (math.sin(by), math.cos(by)); bface = [-(dx * bf[0] + dz * bf[1]) / d, (dx * bf[1] - dz * bf[0]) / d]   # boss facing me?
    atk = [float(o["batk"] == a) for a in ATTACKS]; w0, w1 = o["bwin"]; pr = o["bprog"]
    win = [pr, float(w0 <= pr <= w1), max(0.0, w0 - pr) if o["batk"] else 0.0]
    return np.array(rel + bface + atk + win + [o["tele"], o["bphase"], o["php"], o["pst"], o["bhp"], float(o["locked"])]
                    + [float(o["pstate"] == x) for x in PSTATES] + [float(o["bstate"] == x) for x in BSTATES], np.float32)


NF = len(feats(dict(p=[0, 0], b=[0, 1], pyaw=0, byaw=0, batk="", bwin=[0, 0], bprog=0, tele=0, bphase=0, php=1, pst=1, bhp=1, locked=True, pstate="idle", bstate="idle")))
STACK = 4


class Net(nn.Module):
    def __init__(s, n_in, h=256):
        super().__init__(); s.body = nn.Sequential(nn.Linear(n_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh()); s.pi = nn.Linear(h, NA); s.v = nn.Linear(h, 1)

    def forward(s, x):
        z = s.body(x); return s.pi(z), s.v(z).squeeze(-1)


def run(a):
    torch.manual_seed(a.seed); torch.set_num_threads(1); E = a.envs
    games = [Game(a.url) for _ in range(E)]
    def fresh(i):
        o = games[i].call({"cmd": "reset"}); f = feats(o); return o, [f] * STACK
    cur = [fresh(i) for i in range(E)]; tsteps = [0] * E
    net = Net(NF * STACK)
    if a.init: net.load_state_dict(torch.load(a.init))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr); fights = []; upd = 0; t0 = time.time(); logf = open(a.eplog, "a") if a.eplog else None
    while len(fights) < a.fights:
        B = collections.defaultdict(list)
        for t in range(a.rollout):
            X = np.stack([np.concatenate(st) for _, st in cur])
            with torch.no_grad(): lg, v = net(torch.from_numpy(X))
            d = torch.distributions.Categorical(logits=lg); act = d.sample(); rs, ds = [], []
            for i in range(E):
                o, st = cur[i]; k = int(act[i]); mx, my = DIRS[k // 4]
                o2 = games[i].call({"cmd": "step", "a": dict(mx=mx, my=my, run=False, press=BUTTONS[k % 4]), "n": 3}); tsteps[i] += 1
                r = KD * (o["bhp"] - o2["bhp"]) - KH * (o["php"] - o2["php"]); done = False
                if o2["bhp"] <= 0 or o2["php"] <= 0 or tsteps[i] >= TMAX:
                    win = o2["bhp"] <= 0; r += 5.0 if win else -4.0; done = True
                    fights.append(dict(win=int(win), dmg=round(1 - o2["bhp"], 3), steps=tsteps[i]))
                    if logf: logf.write(json.dumps(dict(fight=len(fights), upd=upd, **fights[-1])) + "\n"); logf.flush()
                    cur[i] = fresh(i); tsteps[i] = 0
                else:
                    cur[i] = (o2, st[1:] + [feats(o2)])
                rs.append(r); ds.append(float(done))
            B["o"].append(X); B["a"].append(act); B["lp"].append(d.log_prob(act)); B["v"].append(v); B["r"].append(torch.tensor(rs)); B["d"].append(torch.tensor(ds))
        X = np.stack([np.concatenate(st) for _, st in cur])
        with torch.no_grad(): _, nv = net(torch.from_numpy(X))
        T = a.rollout; R = torch.stack(B["r"]); D = torch.stack(B["d"]); V = torch.stack(B["v"]); adv = torch.zeros(T, E); last = torch.zeros(E)
        for t in reversed(range(T)):
            nd = 1 - D[t]; delta = R[t] + a.gamma * nv * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = V[t]
        ret = (adv + V).reshape(-1); adv = adv.reshape(-1); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        O = torch.from_numpy(np.stack(B["o"]).reshape(T * E, -1)); A = torch.stack(B["a"]).reshape(-1); LP = torch.stack(B["lp"]).reshape(-1)
        if a.lr > 0:
            for _ in range(a.epochs):
                lg, v = net(O); d = torch.distributions.Categorical(logits=lg); ratio = torch.exp(d.log_prob(A) - LP)
                loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.5 * ((v - ret) ** 2).mean() - a.ent * d.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        upd += 1; h = fights[-50:]
        print(json.dumps(dict(upd=upd, fights=len(fights), win=round(float(np.mean([x["win"] for x in h])), 3) if h else None,
                              dmg=round(float(np.mean([x["dmg"] for x in h])), 3) if h else None, sps=round(upd * T * E / (time.time() - t0), 1))), flush=True)
        if a.out: torch.save(net.state_dict(), a.out)
    for g in games: g.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5173/?rl&mudo&baixo"); ap.add_argument("--fights", type=int, default=300)
    ap.add_argument("--envs", type=int, default=4); ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=""); ap.add_argument("--out", default=""); ap.add_argument("--eplog", default="")
    run(ap.parse_args())
