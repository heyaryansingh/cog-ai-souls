"""H36: a sample-efficient learner. Aryan (Dec 2): "20k fights is way too much - fix the learning method, strategy and
architecture". The PPO generalist is on-policy: every fight is used for a few gradient steps and thrown away, so it
needed ~20,000 fights (gen2) before it could win anything. People keep their experiences and go over them again.

Method (the ingredients that took Atari from 200M frames to ~2 hours of play: BBF, Schwarzer et al. 2023;
EfficientZero, Ye et al. 2021):
- off-policy value learning (double DQN, dueling head, n-step returns): every transition is reusable;
- a replay memory that keeps every fight;
- a high replay ratio: many gradient updates per step of play (UTD);
- shrink-and-perturb resets of the network every R updates (avoids the loss of plasticity that high UTD causes);
- a self-predictive world model head (next percept from percept + action, as in SPR): it shapes the representation
  and is the model used for imagined rollouts (Dyna, --dyna k: k imagined steps per real step, H36b).
The environment, features, reward and bodies are the generalist's (scripts/rl_generalist.py), so the comparison is
about learning, not inputs. Metric: fights until the first win, and wins per block of 20 fights.
usage: python scripts/rl_efficient.py --boss 10 --var 1 --fights 300 --out results/eff/dqn_s1 [--init prior.pt] [--dyna 4]"""
import argparse, json, os, sys, time, copy
import multiprocessing as mp
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_generalist as G


class QNet(nn.Module):
    def __init__(s, n_in, nf, na, h=512):
        super().__init__(); s.nf = nf
        s.enc = nn.Sequential(nn.Linear(n_in, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU())
        s.na = na; s.nh = int(os.environ.get("EFF_HEADS", 1))
        s.val = nn.Linear(h, s.nh); s.adv = nn.Linear(h, na * s.nh)
        s.act_emb = nn.Embedding(na, 64)
        s.model = nn.Sequential(nn.Linear(h + 64, h), nn.ReLU(), nn.Linear(h, nf + 2))     # next percept, reward, done
    def qall(s, x):     # (B, heads, actions): bootstrapped ensemble (Osband et al. 2016) for deep exploration
        z = s.enc(x); a = s.adv(z).view(-1, s.nh, s.na); return s.val(z)[:, :, None] + a - a.mean(2, keepdim=True), z
    def q(s, x):
        qa, z = s.qall(x); return qa.mean(1), z
    def predict(s, z, a):
        y = s.model(torch.cat([z, s.act_emb(a)], 1)); return y[:, :s.nf], y[:, s.nf], y[:, s.nf + 1]


# H36b: motor chunks (options). People do not pick a button every 0.1 s; they commit to short chunks (a roll, a swing,
# 0.3 s of walking) and decide again. 14 chunks of 3 steps (0.3 s) each cut the decisions per fight by 3x and make
# random exploration look like play instead of jitter. Primitive code = direction * 6 + button (button 1 roll,
# 2 light, 3 guard, 4 heal, 5 heavy; direction 1 toward the boss, 5 away, 3 / 7 sideways).
OPTIONS = [[0, 0, 0], [6, 6, 6], [30, 30, 30], [18, 18, 18], [42, 42, 42],          # wait, approach, back off, strafe L / R
           [7, 0, 0], [31, 0, 0], [19, 0, 0], [43, 0, 0],                              # roll toward / away / left / right
           [2, 0, 0], [5, 0, 0], [3, 3, 3], [4, 0, 0], [8, 0, 0],                      # light, heavy, guard, heal, step-in light
           "loom_wait", "loom_guard", "close_strike"]                                   # H36c closed-loop reflex options
# H36c: innate reflexes as options. Looming objects trigger defensive responses in newborns (Ball & Tronick 1971), before
# any learning; people bring that to their first boss. "loom_*": hold still (or guard) and roll sideways the moment any
# blade point's time to contact (tau, from perception) drops under 0.3 s. "close_strike": walk in until within 2.2 m,
# then swing. The learner still chooses when to use them; the reflex only sets the timing inside.
def reflex(name, frame, rng):
    tau = frame[-6:]; loom = any(tau[2 * j + 1] > 0.5 and tau[2 * j] < 0.15 for j in range(3))
    if name in ("loom_wait", "loom_guard"):
        return (19 if rng.random() < 0.5 else 43) if loom else (3 if name == "loom_guard" else 0), loom
    d = frame[33] * 5
    return (6 if d > 2.2 else 2), d <= 2.2


def shrink_perturb(net, fresh, alpha=0.5):
    """BBF-style reset: move weights halfway back toward a fresh random init (the value head fully)."""
    with torch.no_grad():
        for (k, p), (_, q) in zip(net.state_dict().items(), fresh.state_dict().items()):
            if not p.dtype.is_floating_point: continue
            p.copy_(q if k.startswith(("val", "adv")) else alpha * p + (1 - alpha) * q)


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(2)
    if a.var is not None: os.environ["RL_FIXVAR"] = str(a.var)
    bosses = [int(b) for b in a.boss.split(",")]
    pipes = []
    for i in range(a.envs):
        c1, c2 = mp.Pipe()
        mp.Process(target=G.worker, args=(c2, i, bosses[i % len(bosses)], a.port + i, [a.emb], a.seed * 10 + i), daemon=True).start(); pipes.append(c1)
    for c in pipes: c.send(("obs", None))
    obs = np.stack([c.recv() for c in pipes]); n_in = obs.shape[1]; nf = G.NF
    NA = len(OPTIONS) if a.options else G.NA; K = 3 if a.options else 1
    net = QNet(n_in, nf, NA)
    if a.init: net.load_state_dict(torch.load(a.init))
    tgt = copy.deepcopy(net); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    N = 400_000; O = np.zeros((N, n_in), np.float32); A = np.zeros(N, np.int64); R = np.zeros(N, np.float32); D = np.zeros(N, np.float32)
    NX = np.zeros((N, n_in), np.float32); size = 0; ptr = 0
    MASK = (np.random.rand(N, net.nh) < (0.7 if net.nh > 1 else 1.0)).astype(np.float32)     # which heads train on each transition
    head = np.random.randint(0, net.nh, a.envs)
    nbuf = [[] for _ in range(a.envs)]; gamma = a.gamma; nstep = a.nstep
    fights = []; t0 = time.time(); steps = 0; upd = 0; logf = open(a.out + ".log.jsonl", "w"); first_win = None
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    def eps(): return max(a.eps_end, 1.0 - steps / a.eps_steps) if not (a.init or a.demos) else a.eps_end
    DM = None
    if a.demos:     # H40b, DQfD (Hester et al. 2018): watched fights stay in their own replay, with n-step returns and a
        z = np.load(a.demos); dr = z["r"]; dd = z["d"]; n = len(dr); ret = np.zeros(n, np.float32); dnx = np.zeros_like(z["nx"]); dend = np.zeros(n, np.float32)
        for t in range(n):        # n-step return inside each watched fight
            g_, k = 0.0, 0
            while k < nstep and t + k < n:
                g_ += gamma ** k * dr[t + k]
                if dd[t + k]: break
                k += 1
            end = min(t + k, n - 1); ret[t] = g_; dend[t] = float(dd[end] > 0 and end - t < nstep); dnx[t] = z["nx"][end]
        DM = dict(o=torch.from_numpy(z["o"]), a=torch.from_numpy(z["a"]).long(), r=torch.from_numpy(ret), d=torch.from_numpy(dend), nx=torch.from_numpy(dnx))
    def dqfd_loss(bs):
        """TD loss on demo transitions + large-margin loss: the demonstrated action must beat every other by `margin`."""
        idx = torch.randint(0, len(DM["a"]), (bs,)); o, ac = DM["o"][idx], DM["a"][idx]
        q, _ = net.q(o); qa = q.gather(1, ac[:, None]).squeeze(1)
        with torch.no_grad():
            qn, _ = net.q(DM["nx"][idx]); an = qn.argmax(1, keepdim=True); qt, _ = tgt.q(DM["nx"][idx])
            y = DM["r"][idx] + (gamma ** nstep) * (1 - DM["d"][idx]) * qt.gather(1, an).squeeze(1)
        marg = (q + a.margin * (torch.arange(q.shape[1])[None] != ac[:, None]).float()).max(1)[0] - qa
        return nn.functional.smooth_l1_loss(qa, y) + a.lam_e * marg.mean()
    if DM is not None:
        for _ in range(a.pretrain):           # learn from the watched fights alone before the first own fight
            loss = dqfd_loss(a.batch); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10); opt.step()
            with torch.no_grad():
                for p_, pt in zip(net.parameters(), tgt.parameters()): pt.mul_(1 - a.tau).add_(a.tau * p_)
    def add(o, act, ret, done, nx):
        nonlocal size, ptr
        O[ptr], A[ptr], R[ptr], D[ptr], NX[ptr] = o, act, ret, done, nx; ptr = (ptr + 1) % N; size = min(size + 1, N)
    while len(fights) < a.fights:
        with torch.no_grad(): qh, _ = net.qall(torch.from_numpy(obs))
        act = qh[torch.arange(a.envs), torch.from_numpy(head)].argmax(1).numpy()        # each fight follows one sampled head
        for i in range(a.envs):
            if np.random.rand() < eps(): act[i] = np.random.randint(NA)
        racc = np.zeros(a.envs, np.float32); dn = np.zeros(a.envs, bool); res = [None] * a.envs
        cur = obs.copy(); fired = np.zeros(a.envs, bool)
        for k in range(K):                                      # run the chosen chunk (or one primitive step)
            for i, c in enumerate(pipes):
                if dn[i]: continue                              # finished (the worker already reset it): leave it alone
                op = OPTIONS[act[i]] if a.options else None
                if isinstance(op, str):
                    if fired[i]: u = 0
                    else: u, fired[i] = reflex(op, cur[i][(G.STACK - 1) * nf:G.STACK * nf], np.random)
                else: u = op[k] if a.options else act[i]
                c.send(("step", int(u)))
            rk = [None if dn[i] else c.recv() for i, c in enumerate(pipes)]; steps += int((~dn).sum())
            for i, x in enumerate(rk):
                if dn[i]: continue
                racc[i] += (gamma ** k) * x[1]; res[i] = (x[0], racc[i], x[2], x[3]); dn[i] = x[2]; cur[i] = x[0]
        nobs = np.stack([x[0] for x in res])
        for i, (o2, r, done, info) in enumerate(res):
            nbuf[i].append((obs[i], act[i], r))
            if len(nbuf[i]) >= nstep or done:
                while nbuf[i]:
                    ret = sum(gamma ** (K * k) * x[2] for k, x in enumerate(nbuf[i]))
                    add(nbuf[i][0][0], nbuf[i][0][1], ret, float(done), o2)
                    nbuf[i].pop(0)
                    if not done: break
            if info is not None:
                if a.eplog: open(a.eplog, "a").write(json.dumps(dict(ep=len(fights) + 1, **info)) + "\n")
                fights.append(info); w = info["outcome"] == "win"; head[i] = np.random.randint(0, net.nh)
                if w and first_win is None: first_win = len(fights)
        obs = nobs
        if size < (a.warmup if DM is None else a.batch): continue
        for _ in range(a.utd):                                   # replay ratio: many updates per step of play
            idx = np.random.randint(0, size, a.batch)
            o, ac, r, d, nx = (torch.from_numpy(x[idx]) for x in (O, A, R, D, NX))
            qh, z = net.qall(o); qa = qh.gather(2, ac[:, None, None].expand(-1, net.nh, 1)).squeeze(2)      # (B, heads)
            with torch.no_grad():
                if a.mc: y = r[:, None].expand(-1, net.nh)          # H36e: truncated Monte-Carlo (nstep chunks ahead, no bootstrap)
                else:
                    qn, _ = net.qall(nx); an = qn.argmax(2, keepdim=True); qt, _ = tgt.qall(nx)
                    y = r[:, None] + (gamma ** (K * nstep)) * (1 - d[:, None]) * qt.gather(2, an).squeeze(2)
            mask = torch.from_numpy(MASK[idx])
            pf, pr, pd = net.predict(z, ac)                       # self-predictive world model (n-step: predicts the percept n steps on)
            nf_true = nx[:, (G.STACK - 1) * nf:G.STACK * nf] if nx.shape[1] >= G.STACK * nf else nx[:, :nf]
            loss = (nn.functional.smooth_l1_loss(qa, y, reduction="none") * mask).sum() / mask.sum().clamp(min=1) + a.wm * (((pf - nf_true) ** 2).mean() + ((pr - r) ** 2).mean() * 0.1
                                                                + nn.functional.binary_cross_entropy_with_logits(pd, d))
            if DM is not None: loss = loss + dqfd_loss(max(16, int(a.batch * a.demo_frac)))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10); opt.step(); upd += 1
            with torch.no_grad():
                for p, pt in zip(net.parameters(), tgt.parameters()): pt.mul_(1 - a.tau).add_(a.tau * p)
            if a.reset_every and upd % a.reset_every == 0:
                shrink_perturb(net, QNet(n_in, nf, NA)); tgt.load_state_dict(net.state_dict())
        if len(fights) // a.block > getattr(main, "_last", 0):      # print once per block, even if a chunk skips the exact count
            main._last = len(fights) // a.block; blk = fights[-a.block:]
            rec = dict(fights=len(fights), steps=steps, updates=upd, first_win=first_win, wins_block=sum(x["outcome"] == "win" for x in blk),
                       dmg_block=round(float(np.mean([x["dmg"] for x in blk])), 3), eps=round(eps(), 3), min=round((time.time() - t0) / 60, 1))
            print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + "\n"); logf.flush(); torch.save(net.state_dict(), a.out + ".pt")
    torch.save(net.state_dict(), a.out + ".pt")
    for c in pipes: c.send(("close", None))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boss", default="10"); ap.add_argument("--var", type=int, default=None); ap.add_argument("--emb", default="knight")
    ap.add_argument("--fights", type=int, default=300); ap.add_argument("--envs", type=int, default=4); ap.add_argument("--port", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="results/eff/dqn"); ap.add_argument("--init", default="")
    ap.add_argument("--utd", type=int, default=4); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.97); ap.add_argument("--nstep", type=int, default=5); ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--warmup", type=int, default=2000); ap.add_argument("--eps_steps", type=int, default=60000); ap.add_argument("--eps_end", type=float, default=0.02)
    ap.add_argument("--reset_every", type=int, default=40000); ap.add_argument("--wm", type=float, default=1.0); ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--demos", default=""); ap.add_argument("--eplog", default=""); ap.add_argument("--demo_frac", type=float, default=0.25); ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--lam_e", type=float, default=1.0); ap.add_argument("--pretrain", type=int, default=5000)
    ap.add_argument("--dyna", type=int, default=0); ap.add_argument("--options", action="store_true"); ap.add_argument("--mc", action="store_true")
    main(ap.parse_args())
