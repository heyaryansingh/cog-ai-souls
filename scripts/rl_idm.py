"""H40: learning from watching WITHOUT the expert's actions (Aryan's watch notes, Dec 3, item 1).
H39 copied the expert's true button presses, which a video doesn't give you. Here the student learns to read actions
off motion from its own fights first: an inverse dynamics model (IDM) that maps the frames around a step to the action
taken (VPT, Baker et al. 2022; BCO, Torabi et al. 2018). It labels the watched fights with it and clones those labels.
Optionally BCO(alpha): play the clone, add those fights to the IDM data, relabel, reclone.

Fights counted: own babbling fights + own BCO fights (+ later practice). Watched fights are counted separately.
Variants: watched fights use 305000+, tests 300100+, neither reachable by the training hash (100..100099, +200000 wide),
so no test or watched boss was ever seen in training, and test != watched.
Human conditions come from rl_generalist's env flags (RL_DELAY=2, RL_PMODEL=...), applied to teacher, watcher and student.
usage: RL_TAU=1 python scripts/rl_idm.py --teacher results/rl/gen9.pt --demos 20 --labels idm --seed 1 --log results/rl/idm/h40.jsonl"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_generalist as G

TEST0, WATCH0 = 300100, 305000
W = (1, 2)          # IDM window: frames t-1 .. t+2 around the step (offline video: the future frames are available)


def motion(o, prev):
    """What a viewer sees of the player's own movement: displacement in the boss-facing frame (per 0.1 s), and the
    player's facing relative to the boss. The policy's features describe the boss; an IDM needs the player."""
    p = np.array(o["player_xy"], float); q = np.array(prev["player_xy"], float) if prev is not None else p
    f = np.array(o["boss_xy"], float) - p; f /= max(np.linalg.norm(f), 1e-6); sd = np.array([-f[1], f[0]]); dp = p - q
    py = o.get("player_yaw", 0.0); pf = np.array([np.sin(py), np.cos(py)])
    return np.array([dp @ f * 3, dp @ sd * 3, pf @ f, pf[0] * f[1] - pf[1] * f[0]], np.float32)


def fight(g, rng, var, seed, policy):
    """One fight. policy(present_stack, t) -> action. Returns perceived frames (+ player motion), actions, outcome."""
    o = G.perceive(g.reset(seed, var=var), rng, new=True); f0 = G.feats(o, None); S = [f0] * G.BUF; frames = [f0]; mot = [motion(o, None)]; acts = []; t = 0
    while not o["done"]:
        a = policy(G.present(S), t); acts.append(a)
        o2 = G.perceive(g.step(a, 3), rng); f = G.feats(o2, o); S = S[1:] + [f]; frames.append(f); mot.append(motion(o2, o)); o = o2; t += 1
    return frames, acts, dict(win=o["outcome"] == "win", dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3)), mot


def net_policy(net, greedy=False):
    def p(x, t):
        with torch.no_grad(): lg, _ = net(torch.from_numpy(x)[None])
        return int(lg[0].argmax()) if greedy else int(torch.distributions.Categorical(logits=lg[0]).sample())
    return p


def babble_policy(rng):
    st = {"a": 0, "k": 0}
    def p(x, t):            # motor babbling: random actions held 1-4 steps (infants' exploratory movement)
        if st["k"] <= 0: st["a"] = int(rng.integers(G.NA)); st["k"] = int(rng.integers(1, 5))
        st["k"] -= 1; return st["a"]
    return p


class IDM(nn.Module):
    """Factorised: logit(a) = direction logit(a // 6) + button logit(a % 6); each factor learns from every frame."""
    def __init__(s, n_in):
        super().__init__(); s.b = nn.Sequential(nn.Linear(n_in, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU()); s.d = nn.Linear(512, 9); s.k = nn.Linear(512, 6)
    def forward(s, x):
        h = s.b(x); return (s.d(h)[:, :, None] + s.k(h)[:, None, :]).reshape(len(x), 54)


def idm_x(fr, t):
    """fr = a fight tuple; frames + player motion over t-1 .. t+2."""
    frames, mot = fr[0], fr[3]; n = len(frames); ix = [min(max(t + d, 0), n - 1) for d in range(-W[0], W[1] + 1)]
    return np.concatenate([frames[i] for i in ix] + [mot[i] for i in ix])


def stacks(frames):
    """The student's input at each step, rebuilt from the frame sequence exactly as present() sees it live."""
    out = []; S = [frames[0]] * G.BUF
    for t in range(len(frames) - 1):
        out.append(G.present(S)); S = S[1:] + [frames[t + 1]]
    return out


def fit(model, X, Y, epochs, lr=1e-3, w=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr); n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]; out = model(X[idx]); lg = out[0] if isinstance(out, tuple) else out
            l = nn.functional.cross_entropy(lg, Y[idx], reduction="none"); l = (l * w[idx]).mean() if w is not None else l.mean()
            opt.zero_grad(); l.backward(); opt.step()
    return model


def main(a):
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_EMB"] = a.emb
    for k in ("ARENA_VARMIX", "ARENA_VAR"): os.environ.pop(k, None)
    from godot_env import GodotArena
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); g = GodotArena(port=a.port, boss=a.boss)
    st = torch.load(a.teacher); T = G.Net(st["body.0.weight"].shape[1]); T.load_state_dict(st); T.eval()
    wide = 200000 if os.environ.get("ARENA_WIDE", "1") == "1" else 0
    test_vars = [TEST0 + k for k in range(a.test)]                          # the same 20 bosses for every seed and arm
    watch = [fight(g, rng, WATCH0 + 100 * a.seed + k, 7000 + 100 * a.seed + k, net_policy(T)) for k in range(a.demos)]
    rec = dict(boss=a.boss, teacher=a.teacher, demos=a.demos, labels=a.labels, seed=a.seed, delay=G.DELAY, pmodel=G.PMODEL is not None,
               pnoise=G.PNOISE, teacher_wins_watched=sum(w[2]["win"] for w in watch))
    Xs = torch.from_numpy(np.stack([x for w in watch for x in stacks(w[0])])); Ytrue = torch.tensor([u for w in watch for u in w[1]])
    own = 0
    if a.labels == "true": Y = Ytrue
    else:
        idm = IDM((G.NF + 4) * (sum(W) + 1))
        data = [fight(g, rng, 0, 50000 + 100 * a.seed + k, babble_policy(rng)) for k in range(a.babble)]; own += a.babble
        Xw = torch.from_numpy(np.stack([idm_x(w, t) for w in watch for t in range(len(w[1]))]))
        for rnd in range(a.bco + 1):
            Xi = torch.from_numpy(np.stack([idm_x(d, t) for d in data for t in range(len(d[1]))])); Yi = torch.tensor([u for d in data for u in d[1]])
            fit(idm, Xi, Yi, a.idm_epochs)
            with torch.no_grad(): lg = idm(Xw); Y = lg.argmax(1)
            rec[f"idm_acc_r{rnd}"] = round(float((Y == Ytrue).float().mean()), 3); rec[f"idm_frames_r{rnd}"] = len(Xi)
            if rnd < a.bco:      # BCO(alpha): play the current clone, learn the IDM on states like the expert's
                S = fit(G.Net(Xs.shape[1]), Xs, Y, a.epochs); S.eval()
                data += [fight(g, rng, 0, 60000 + 1000 * a.seed + 100 * rnd + k, net_policy(S)) for k in range(a.bco_fights)]; own += a.bco_fights
    S = fit(G.Net(Xs.shape[1]), Xs, Y, a.epochs); S.eval()
    res = [fight(g, rng, v, 9000 + k, net_policy(S))[2] for k, v in enumerate(test_vars)]
    rec.update(own_fights=own, test=a.test, student_wins=sum(r["win"] for r in res), student_dmg=round(float(np.mean([r["dmg"] for r in res])), 3),
               student_win_list=[int(r["win"]) for r in res])
    if a.teacher_test:
        tr = [fight(g, rng, v, 9000 + k, net_policy(T))[2] for k, v in enumerate(test_vars)]
        rec.update(teacher_wins_test=sum(r["win"] for r in tr), teacher_win_list=[int(r["win"]) for r in tr])
    g.close()
    if a.out: os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(S.state_dict(), a.out + ".pt")
    print(json.dumps(rec), flush=True)
    if a.log: os.makedirs(os.path.dirname(a.log), exist_ok=True); open(a.log, "a").write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="results/rl/gen9.pt"); ap.add_argument("--boss", type=int, default=10)
    ap.add_argument("--demos", type=int, default=20); ap.add_argument("--labels", default="idm", choices=["idm", "true"])
    ap.add_argument("--babble", type=int, default=10); ap.add_argument("--bco", type=int, default=1); ap.add_argument("--bco_fights", type=int, default=5)
    ap.add_argument("--idm_epochs", type=int, default=20); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--test", type=int, default=20)
    ap.add_argument("--teacher_test", action="store_true"); ap.add_argument("--emb", default="knight"); ap.add_argument("--port", type=int, default=29100)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default=""); ap.add_argument("--log", default="")
    main(ap.parse_args())
