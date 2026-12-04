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

_W = os.environ.get("ARENA_WIDE", "1") == "1"      # wide: speed x0.6-1.5 per move (200000+); normal: x0.8-1.25 (100100+)
TEST0, WATCH0 = (300100, 305000) if _W else (100100, 105000)
W = (1, 2)          # IDM window: frames t-1 .. t+2 around the step (offline video: the future frames are available)


def motion(o, prev):
    """What a viewer sees of the player's own movement: displacement in the boss-facing frame (per 0.1 s), and the
    player's facing relative to the boss. The policy's features describe the boss; an IDM needs the player."""
    p = np.array(o["player_xy"], float); q = np.array(prev["player_xy"], float) if prev is not None else p
    f = np.array(o["boss_xy"], float) - p; f /= max(np.linalg.norm(f), 1e-6); sd = np.array([-f[1], f[0]]); dp = p - q
    py = o.get("player_yaw", 0.0); pf = np.array([np.sin(py), np.cos(py)])
    return np.array([dp @ f * 3, dp @ sd * 3, pf @ f, pf[0] * f[1] - pf[1] * f[0]], np.float32)


def fight(g, rng, var, seed, policy, max_steps=10**9):
    """One fight. policy(present_stack, t) -> action. Returns perceived frames (+ player motion), actions, outcome."""
    o = G.perceive(g.reset(seed, var=var), rng, new=True); f0 = G.feats(o, None); S = [f0] * G.BUF; frames = [f0]; mot = [motion(o, None)]; acts = []; t = 0
    while not o["done"] and t < max_steps:
        a = policy(S, t); acts.append(a)
        o2 = G.perceive(g.step(a, 3), rng); f = G.feats(o2, o); S = S[1:] + [f]; frames.append(f); mot.append(motion(o2, o)); o = o2; t += 1
    return frames, acts, dict(win=o["outcome"] == "win", dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3), var_fp=o.get("var_fp")), mot


OWN = False     # set in main: the student knows its own body state now (efference copy), only its view of the boss is delayed
def own(f):
    """Own-body features (state, time in state, stamina, hp, flasks) of the current frame."""
    return f[OFF:OFF + len(G.STATES) + 4]


def student_x(S):
    return np.concatenate([G.present(S), own(S[-1])]) if OWN else G.present(S)


def net_policy(net, greedy=False, student=True):
    def p(S, t):
        x = student_x(S) if student else G.present(S)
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


FREE_AT = {"idle": 0, "move": 0, "guard": 0, "roll": 24, "light": 25, "heavy": 36, "heal": 40, "hitstun": 18}   # knight, as main.gd p_free()
OFF = 8 * 3 + 9 + 3 + 2
def is_free(f):
    """Can a press act during this 0.1 s step (3 sim frames)? Recovery frames of a roll or swing count: they can be cancelled."""
    st = G.STATES[int(np.argmax(f[OFF:OFF + len(G.STATES)]))]; pt = float(f[OFF + len(G.STATES)]) * 30
    return st in FREE_AT and pt + 2 >= FREE_AT[st]
def free_mask(fights):
    """Steps where the player could act. Elsewhere a press only goes to the buffer, so no video can say what it was."""
    return torch.tensor([is_free(w[0][t]) for w in fights for t in range(len(w[1]))])


BTN = {"roll": 1, "light": 2, "heavy": 5, "heal": 4}
def effect_buttons(fights):
    """What a viewer can say from the video: did a roll / swing / heal start in this step, or is the player guarding?
    Buffered presses are credited to the step where the action visibly starts (pressing then also starts it)."""
    out = []
    for w in fights:
        fr = w[0]
        for t in range(len(w[1])):
            f = fr[t + 1]; st = G.STATES[int(np.argmax(f[OFF:OFF + len(G.STATES)]))]; pt = float(f[OFF + len(G.STATES)]) * 30
            out.append(BTN[st] if st in BTN and pt <= 3.5 else 3 if st == "guard" else 0)
    return torch.tensor(out)


def queue_early(Y, fights, shift):
    """A delayed player can't see the instant a lock ends (it sees 0.2 s late), so the expert keeps pressing the next
    move while still locked; the buffer fires the last press the moment it's free. When an action starts on the step a
    lock ends, label every step of that lock with it (only the last press counts, so this reproduces the queueing) and
    clear the start step (pressing there again would queue a second one)."""
    if shift <= 0: return Y
    Y = Y.clone(); m = free_mask(fights); i0 = 0
    for w in fights:
        n = len(w[1])
        for t in range(1, n):
            if Y[i0 + t] % 6 in (1, 2, 3, 4, 5) and not m[i0 + t - 1]:     # guard (3) is held, so holding it through the lock guards at once
                j = t - 1
                while j >= 0 and not m[i0 + j]: Y[i0 + j] = Y[i0 + t]; j -= 1
                if Y[i0 + t] % 6 != 3: Y[i0 + t] = (Y[i0 + t] // 6) * 6
        i0 += n
    return Y


def busy_to_next_free(Y, fights):
    """While the player is locked (attacking, rolling, staggered), presses can't be read from video, and only the last one
    within the 0.33 s buffer does anything. Label each locked step with the action read at the next free step: pressing
    it early is buffered and fires the moment the player is free, which is how players queue a roll after a swing."""
    Y = Y.clone(); m = free_mask(fights); i0 = 0
    for w in fights:
        n = len(w[1]); nxt = None
        for t in reversed(range(n)):
            if m[i0 + t]: nxt = int(Y[i0 + t])
            elif nxt is not None: Y[i0 + t] = nxt
        i0 += n
    return Y


def stacks(frames):
    """The student's input at each step, rebuilt from the frame sequence exactly as present() sees it live."""
    out = []; S = [frames[0]] * G.BUF
    for t in range(len(frames) - 1):
        out.append(student_x(S)); S = S[1:] + [frames[t + 1]]
    return out


def fit(model, X, Y, epochs, lr=1e-3, w=None, neg=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr); n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]; out = model(X[idx]); lg = out[0] if isinstance(out, tuple) else out
            l = nn.functional.cross_entropy(lg, Y[idx], reduction="none")
            if neg is not None:     # unlikelihood on the last moves before a death (Welleck et al. 2020): push p(a) down
                p = torch.softmax(lg, 1).gather(1, Y[idx][:, None]).squeeze(1)
                l = torch.where(neg[idx], -torch.log((1 - p).clamp(min=1e-4)) * 0.5, l)
            l = (l * w[idx]).mean() if w is not None else l.mean()
            opt.zero_grad(); l.backward(); opt.step()
    return model


def main(a):
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_EMB"] = a.emb
    for k in ("ARENA_VARMIX", "ARENA_VAR"): os.environ.pop(k, None)
    from godot_env import GodotArena
    global OWN; OWN = bool(a.own and G.DELAY > 0)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); g = GodotArena(port=a.port, boss=a.boss)
    st = torch.load(a.teacher)
    if "gru.weight_ih" in st:      # an rl_meta RNet trained feed-forward without own-action inputs (H42b): wrap it as a plain policy
        import rl_meta as M
        R = M.RNet(st["body.0.weight"].shape[1] - G.NA - 2); R.load_state_dict(st); R.eval()
        class _FF(torch.nn.Module):
            def forward(self, x):
                n = len(x); lg, v, _ = R.step(x, torch.zeros(n, dtype=torch.long), torch.zeros(n), torch.zeros(n), torch.zeros(n, R.gru.hidden_size))
                return lg, v
        T = _FF()
    else:
        T = G.Net(st["body.0.weight"].shape[1]); T.load_state_dict(st); T.eval()
    wide = 200000 if os.environ.get("ARENA_WIDE", "1") == "1" else 0
    test_vars = [TEST0 + k for k in range(a.test)]                          # the same 20 bosses for every seed and arm
    if a.test_var: test_vars = [a.test_var] * a.test                        # headline test: many fights against one held-out boss
    wv = (lambda k: a.watch_var) if a.watch_var else (lambda k: WATCH0 + 100 * a.seed + k)   # watch the boss you'll fight, or others
    watch = [fight(g, rng, wv(k), 7000 + 100 * a.seed + k, net_policy(T, student=False)) for k in range(a.demos)]
    rec = dict(test_var=a.test_var, watch_var=a.watch_var, outcome=a.outcome, own=OWN, queue=a.queue, busy=a.busy, dummy=a.dummy, freeonly=a.freeonly, babble=a.babble, bco=a.bco, boss=a.boss, teacher=a.teacher, demos=a.demos, labels=a.labels, seed=a.seed, delay=G.DELAY, pmodel=G.PMODEL is not None,
               pnoise=G.PNOISE, teacher_wins_watched=sum(w[2]["win"] for w in watch))
    Xs = torch.from_numpy(np.stack([x for w in watch for x in stacks(w[0])])); Ytrue = torch.tensor([u for w in watch for u in w[1]])
    own = 0
    if a.labels == "true": Y = Ytrue
    elif a.labels == "true_busynone":      # ablation: drop presses made while locked
        m = free_mask(watch); Y = torch.where(m, Ytrue, (Ytrue // 6) * 6)
    elif a.labels.startswith("true_busykeep"):   # ablation: locked steps keep only these buttons, e.g. true_busykeep13 = roll + guard
        keep = [int(c) for c in a.labels[len("true_busykeep"):]]; m = free_mask(watch)
        kb = torch.tensor([int(b) in keep for b in (Ytrue % 6)]); Y = torch.where(m | kb, Ytrue, (Ytrue // 6) * 6)
    elif a.labels == "true_freeeffect":    # ablation: keep locked presses, replace free-step buttons with the visible event
        m = free_mask(watch); Y = torch.where(m, (Ytrue // 6) * 6 + effect_buttons(watch), Ytrue)
    elif a.labels == "effect_true": Y = (Ytrue // 6) * 6 + effect_buttons(watch)
    else:
        idm = IDM((G.NF + 4) * (sum(W) + 1))
        data = [fight(g, rng, 0, 50000 + 100 * a.seed + k, babble_policy(rng)) for k in range(a.babble)]; own += a.babble
        data += [fight(g, rng, 9999, 55000 + 100 * a.seed + k, babble_policy(rng), max_steps=300) for k in range(a.dummy)]   # 30 s each, no boss attacks
        rec["dummy_minutes"] = a.dummy * 0.5
        Xw = torch.from_numpy(np.stack([idm_x(w, t) for w in watch for t in range(len(w[1]))]))
        for rnd in range(a.bco + 1):
            Xi = torch.from_numpy(np.stack([idm_x(d, t) for d in data for t in range(len(d[1]))])); Yi = torch.tensor([u for d in data for u in d[1]])
            fit(idm, Xi, Yi, a.idm_epochs)
            with torch.no_grad(): lg = idm(Xw); Y = lg.argmax(1)
            if a.labels == "effect_idm":   # buttons from the visible event; direction from a reader trained only on own steps
                fm = free_mask(data)       # where the stick could move the body (elsewhere the direction had no visible effect)
                dm = nn.Sequential(nn.Linear(Xi.shape[1], 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 9))
                fit(dm, Xi[fm], Yi[fm] // 6, a.idm_epochs)
                with torch.no_grad(): dl = dm(Xw).argmax(1)
                Y = dl * 6 + effect_buttons(watch); wf = free_mask(watch)
                rec[f"dir_acc_free_r{rnd}"] = round(float((dl[wf] == Ytrue[wf] // 6).float().mean()), 3)
            rec[f"idm_acc_r{rnd}"] = round(float((Y == Ytrue).float().mean()), 3); rec[f"idm_frames_r{rnd}"] = len(Xi)
            if rnd < a.bco:      # BCO(alpha): play the current clone, learn the IDM on states like the expert's
                S = fit(G.Net(Xs.shape[1]), Xs, Y, a.epochs); S.eval()
                data += [fight(g, rng, 0, 60000 + 1000 * a.seed + 100 * rnd + k, net_policy(S)) for k in range(a.bco_fights)]; own += a.bco_fights
    if a.labels.startswith("effect") and a.queue: Y = queue_early(Y, watch, G.DELAY)
    if a.busy == "next": Y = busy_to_next_free(Y, watch); rec["busy_label_acc"] = round(float((Y == Ytrue).float().mean()), 3)
    if a.freeonly:
        m = free_mask(watch); rec["free_frac"] = round(float(m.float().mean()), 3); Xs, Y = Xs[m], Y[m]
    assert not (a.save_demos and a.freeonly), "--save_demos with --freeonly would misalign transitions (Xs is masked)"
    if a.save_demos:      # for the DQfD rival: transitions with the labels used here and rewards read off the video
        R, Dn, NX = [], [], []; i0 = 0; hp, bf = OFF + len(G.STATES) + 2, OFF + len(G.STATES) + 4
        for w in watch:
            fr = w[0]; n = len(w[1]); xs = Xs[i0:i0 + n]
            for t in range(n):
                r = G.KD * (fr[t][bf] - fr[t + 1][bf]) - G.KH * (fr[t][hp] - fr[t + 1][hp])
                last = t == n - 1
                if last: r += 5.0 if w[2]["win"] else -G.KDEATH
                R.append(r); Dn.append(float(last)); NX.append(xs[t + 1].numpy() if not last else xs[t].numpy())
            i0 += n
        np.savez_compressed(a.save_demos, o=Xs.numpy(), a=Y.numpy(), r=np.array(R, np.float32), d=np.array(Dn, np.float32), nx=np.stack(NX))
    if a.outcome != "none":      # learn from deaths too: what the watched player did just before dying is a lesson to avoid
        neg = torch.zeros(len(Y), dtype=torch.bool); i0 = 0
        for w in watch:
            n = len(w[1])
            if not w[2]["win"]: neg[i0 + max(0, n - a.tail):i0 + n] = True
            i0 += n
        rec["neg_frac"] = round(float(neg.float().mean()), 3)
        if a.outcome == "filter": Xs, Y = Xs[~neg], Y[~neg]
    S = fit(G.Net(Xs.shape[1]), Xs, Y, a.epochs, neg=neg if a.outcome == "avoid" else None); S.eval()
    res = [fight(g, rng, v, 9000 + k, net_policy(S))[2] for k, v in enumerate(test_vars)]
    rec.update(own_fights=own, test=a.test, student_wins=sum(r["win"] for r in res), student_dmg=round(float(np.mean([r["dmg"] for r in res])), 3),
               student_win_list=[int(r["win"]) for r in res], test_fps=[r["var_fp"] for r in res],
               watched_fps=[w[2]["var_fp"] for w in watch])
    if a.teacher_test:
        tr = [fight(g, rng, v, 9000 + k, net_policy(T, student=False))[2] for k, v in enumerate(test_vars)]
        rec.update(teacher_wins_test=sum(r["win"] for r in tr), teacher_win_list=[int(r["win"]) for r in tr])
    g.close()
    if a.out: os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(S.state_dict(), a.out + ".pt")
    print(json.dumps(rec), flush=True)
    if a.log: os.makedirs(os.path.dirname(a.log), exist_ok=True); open(a.log, "a").write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="results/rl/gen9.pt"); ap.add_argument("--boss", type=int, default=10)
    ap.add_argument("--demos", type=int, default=20); ap.add_argument("--labels", default="idm", choices=["idm", "true", "effect_true", "effect_idm", "true_busynone", "true_freeeffect", "true_busykeep1", "true_busykeep3", "true_busykeep4", "true_busykeep13"])
    ap.add_argument("--babble", type=int, default=10); ap.add_argument("--bco", type=int, default=1); ap.add_argument("--bco_fights", type=int, default=5)
    ap.add_argument("--idm_epochs", type=int, default=20); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--test", type=int, default=20)
    ap.add_argument("--teacher_test", action="store_true"); ap.add_argument("--dummy", type=int, default=0); ap.add_argument("--freeonly", action="store_true"); ap.add_argument("--queue", type=int, default=0); ap.add_argument("--own", type=int, default=1); ap.add_argument("--save_demos", default=""); ap.add_argument("--outcome", default="none", choices=["none", "filter", "avoid"]); ap.add_argument("--tail", type=int, default=20); ap.add_argument("--busy", default="idm", choices=["idm", "next"]); ap.add_argument("--emb", default="knight"); ap.add_argument("--port", type=int, default=29100)
    ap.add_argument("--test_var", type=int, default=0); ap.add_argument("--watch_var", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default=""); ap.add_argument("--log", default="")
    main(ap.parse_args())
