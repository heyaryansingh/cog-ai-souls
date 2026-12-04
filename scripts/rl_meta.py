"""H38: learning a new boss without gradient steps (RL^2: Duan et al. 2016; Wang et al. 2016, "learning to learn" as
in prefrontal cortex, Wang et al. 2018). Aryan (Dec 2): "20k fights is way too much". People improve within a few
attempts at a new boss by remembering what happened, not by retraining their brain each time.

A recurrent policy (GRU) sees its previous reward, its previous action and whether the fight just ended, and keeps its
memory across fights of the same boss variant (RL_TRIAL fights per trial, then a new variant and a fresh memory). Trained
with PPO across thousands of variants, it learns to adapt inside its memory. Test: a held-out variant, memory kept across
fights; adaptation = wins / damage in fight 1 vs fight 5 of a trial, with no weight updates at all.
usage: RL_TRIAL=5 python scripts/rl_meta.py --steps 3000000 --out results/rl/meta1 [--init results/rl/gen9.pt]
       python scripts/rl_meta.py --eval results/rl/meta1.pt --boss 9 --var 1 --trials 10"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_generalist as G


class RNet(nn.Module):
    def __init__(s, n_in, h=256):
        super().__init__(); s.na = G.NA
        s.body = nn.Sequential(nn.Linear(n_in + G.NA + 2, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        s.gru = nn.GRUCell(h, h); s.pi = nn.Linear(2 * h, G.NA); s.v = nn.Linear(2 * h, 1)
    def step(s, x, pa, pr, pd, hx):
        e = torch.cat([x, nn.functional.one_hot(pa, s.na).float(), pr[:, None], pd[:, None]], 1)
        z = s.body(e); hx = s.gru(z, hx); u = torch.cat([z, hx], 1)
        return s.pi(u), s.v(u).squeeze(-1), hx


def init_from(net, path):
    """Start the feed-forward part from a trained generalist (its first two layers), new inputs at zero weight."""
    sd = torch.load(path); w = sd["body.0.weight"]; W = net.body[0].weight.data; W.zero_(); W[:, :w.shape[1]] = w
    net.body[0].bias.data = sd["body.0.bias"]; net.body[2].weight.data = sd["body.2.weight"]; net.body[2].bias.data = sd["body.2.bias"]
    net.pi.weight.data.zero_(); net.pi.weight.data[:, :w.shape[0]] = sd["pi.weight"]; net.pi.bias.data = sd["pi.bias"]
    net.v.weight.data.zero_(); net.v.weight.data[:, :w.shape[0]] = sd["v.weight"]; net.v.bias.data = sd["v.bias"]


def train(a):
    torch.set_num_threads(2); torch.manual_seed(a.seed)
    bl = [int(x) for x in a.bosses.split(",")]; E = a.envs; pipes = []
    for i in range(E):
        c1, c2 = mp.Pipe()
        mp.Process(target=G.worker, args=(c2, i, bl[i % len(bl)], a.port + i, a.embs.split(","), a.seed * 10 + i), daemon=True).start()
        pipes.append(c1)
    for c in pipes: c.send(("obs", None))
    obs = np.stack([c.recv() for c in pipes]); net = RNet(obs.shape[1])
    if a.init:
        sd = torch.load(a.init)
        if "gru.weight_ih" in sd:                              # resume an RNet checkpoint
            w = sd["body.0.weight"]; want = net.body[0].weight.shape[1]
            if w.shape[1] < want:                              # new observation inputs (e.g. H45 oracle tempo): zero columns before prev-action inputs
                k = w.shape[1] - G.NA - 2; sd["body.0.weight"] = torch.cat([w[:, :k], torch.zeros(w.shape[0], want - w.shape[1]), w[:, k:]], 1)
            net.load_state_dict(sd)
        else: init_from(net, a.init)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr); H = net.gru.hidden_size
    hx = torch.zeros(E, H); pa = torch.zeros(E, dtype=torch.long); pr = torch.zeros(E); pd = torch.zeros(E)
    buf = []; T = a.rollout; total = 0; hist = []; upd = 0; t0 = time.time(); logf = open(a.out + ".log.jsonl", "a")
    while total < a.steps:
        h0 = hx.clone(); B = {k: [] for k in ("o", "a", "lp", "v", "r", "d", "pa", "pr", "pd", "reset")}
        for t in range(T):
            if a.ff: hx = torch.zeros_like(hx)                # ablation: no recurrence
            if a.noprev: pa, pr, pd = torch.zeros_like(pa), torch.zeros_like(pr), torch.zeros_like(pd)   # ablation: no own-action/reward inputs
            with torch.no_grad(): lg, v, hx2 = net.step(torch.from_numpy(obs), pa, pr, pd, hx)
            dist = torch.distributions.Categorical(logits=lg); act = dist.sample()
            for c, ac in zip(pipes, act.numpy()): c.send(("step", int(ac)))
            res = [c.recv() for c in pipes]
            B["o"].append(obs); B["a"].append(act); B["lp"].append(dist.log_prob(act)); B["v"].append(v)
            B["pa"].append(pa); B["pr"].append(pr); B["pd"].append(pd)   # (already zeroed under --noprev)
            r = torch.tensor([x[1] for x in res], dtype=torch.float32); d = torch.tensor([float(x[2]) for x in res])
            reset = torch.tensor([float(x[3] is not None and x[3].get("trial_end", False)) for x in res])
            B["r"].append(r); B["d"].append(d); B["reset"].append(reset)
            for x in res:
                if x[3] is not None:
                    hist.append(x[3])
                    if a.eplog: open(a.eplog, "a").write(json.dumps(dict(ep=len(hist), step=total + t * E, **x[3])) + "\n")
            obs = np.stack([x[0] for x in res]); pa = act; pr = r.clamp(-5, 5); pd = d
            hx = hx2 * (1 - reset)[:, None]                  # memory survives fight ends inside a trial, not across trials
        total += T * E
        if a.ff: hx = torch.zeros_like(hx)
        if a.noprev: pa, pr, pd = torch.zeros_like(pa), torch.zeros_like(pr), torch.zeros_like(pd)
        with torch.no_grad(): _, vl, _ = net.step(torch.from_numpy(obs), pa, pr, pd, hx)
        R = torch.stack(B["r"]); D = torch.stack(B["d"]); V = torch.stack(B["v"])
        adv = torch.zeros(T, E); last = torch.zeros(E); nv = vl
        for t in reversed(range(T)):                          # GAE; value bootstraps across fight ends inside a trial? no:
            nd = 1 - D[t]; delta = R[t] + a.gamma * nv * nd - V[t]  # each fight is its own return (memory, not return, links them)
            last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = V[t]
        ret = adv + V; advn = (adv - adv.mean()) / (adv.std() + 1e-8)
        O = torch.from_numpy(np.stack(B["o"])); A = torch.stack(B["a"]); LP = torch.stack(B["lp"])
        PA = torch.stack(B["pa"]); PR = torch.stack(B["pr"]); PD = torch.stack(B["pd"]); RS = torch.stack(B["reset"])
        if a.replay:                                           # H48: feed-forward PPO that also reuses the last `replay` rollouts
            assert a.ff and a.noprev
            if upd == 0: buf.clear()
            buf.append((O.reshape(T * E, -1), A.reshape(-1), LP.reshape(-1), advn.reshape(-1), ret.reshape(-1)))
            del buf[:-(a.replay + 1)]
            Xb, Ab, LPb, ADb, RTb = (torch.cat(z) for z in zip(*buf)); n = len(Xb)
            for _ in range(a.epochs):
                lg, v, _h = net.step(Xb, torch.zeros(n, dtype=torch.long), torch.zeros(n), torch.zeros(n), torch.zeros(n, H))
                dist = torch.distributions.Categorical(logits=lg); ratio = torch.exp(dist.log_prob(Ab) - LPb)
                pg = -torch.min(ratio * ADb, torch.clamp(ratio, 0.8, 1.2) * ADb).mean() - a.ent * dist.entropy().mean()
                loss = pg + 0.5 * ((v - RTb) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        for _ in range(0 if a.replay else a.epochs):           # full-sequence BPTT, chunks of 64 steps
            h = h0.clone(); opt.zero_grad(); tot = 0.0
            for c0 in range(0, T, 64):
                lps, vs, ents = [], [], []
                for t in range(c0, min(T, c0 + 64)):
                    if a.ff: h = torch.zeros_like(h)
                    lg, v, h = net.step(O[t], PA[t], PR[t], PD[t], h)
                    dist = torch.distributions.Categorical(logits=lg); lps.append(dist.log_prob(A[t])); vs.append(v); ents.append(dist.entropy())
                    h = h * (1 - RS[t])[:, None]
                lp = torch.stack(lps); vv = torch.stack(vs); en = torch.stack(ents); sl = slice(c0, c0 + len(lps))
                ratio = torch.exp(lp - LP[sl]); s1 = ratio * advn[sl]; s2 = torch.clamp(ratio, 0.8, 1.2) * advn[sl]
                pg = -torch.min(s1, s2).mean() - a.ent * en.mean()
                if upd < a.vwarm: pg = pg * 0.0                # H46b: critic warm-up, train only the value head at first
                loss = (pg + 0.5 * ((vv - ret[sl]) ** 2).mean()) * len(lps) / T
                loss.backward(); h = h.detach()
            if upd < a.vwarm:                                  # warm-up touches only the value head, so the cloned policy is unchanged
                for n_, p_ in net.named_parameters():
                    if not n_.startswith("v."): p_.grad = None
            nn.utils.clip_grad_norm_([p_ for p_ in net.parameters() if p_.grad is not None], 0.5); opt.step()
        upd += 1
        if upd % 10 == 0:
            hh = hist[-60:]
            rec = dict(steps=total, sps=round(total / (time.time() - t0)), episodes=len(hist), dmg=round(float(np.mean([x["dmg"] for x in hh])), 3) if hh else None,
                       wins=sum(x["outcome"] == "win" for x in hh), n=len(hh))
            print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + "\n"); logf.flush(); torch.save(net.state_dict(), a.out + ".pt")
    torch.save(net.state_dict(), a.out + ".pt")


def evaluate_w(a):
    """Frozen-weights test through the training workers (identical inputs and reward signal), on unseen variants
    (worker seeds 900+). Memory kept across each trial's fights (or wiped with --nomem). Stats by fight index."""
    torch.manual_seed(a.seed); bl = [int(x) for x in a.bosses.split(",")]; E = a.envs; pipes = []
    st = torch.load(a.evalw); T = int(os.environ["RL_TRIAL"])
    for i in range(E):
        c1, c2 = mp.Pipe()
        mp.Process(target=G.worker, args=(c2, i, bl[i % len(bl)], a.port + i, [a.emb], 900 + a.seed * 10 + i), daemon=True).start(); pipes.append(c1)
    for c in pipes: c.send(("obs", None))
    obs = np.stack([c.recv() for c in pipes]); net = RNet(obs.shape[1]); net.load_state_dict(st); net.eval()
    hx = torch.zeros(E, net.gru.hidden_size); pa = torch.zeros(E, dtype=torch.long); pr = torch.zeros(E); pd = torch.zeros(E)
    nf = [0] * E; per = {}; need = a.trials * T
    while min(nf) < need:
        if a.nostep: hx = torch.zeros_like(hx)          # ablation: no memory at all, even within a fight
        with torch.no_grad(): lg, _, hx = net.step(torch.from_numpy(obs), pa, pr, pd, hx)
        act = torch.distributions.Categorical(logits=lg).sample()
        for c, ac in zip(pipes, act.numpy()): c.send(("step", int(ac)))
        res = [c.recv() for c in pipes]; keep = torch.ones(E)
        for i, x in enumerate(res):
            if x[3] is not None:
                if nf[i] < need: per.setdefault((bl[i % len(bl)], nf[i] % T), []).append(x[3])
                nf[i] += 1
                if x[3].get("trial_end") or a.nomem: keep[i] = 0
        obs = np.stack([x[0] for x in res]); pa = act; pr = torch.tensor([x[1] for x in res], dtype=torch.float32).clamp(-5, 5)
        pd = torch.tensor([float(x[2]) for x in res]); hx = hx * keep[:, None]
        if a.nomem:
            m = keep[:, None] == 0; pa = torch.where(m[:, 0], torch.zeros_like(pa), pa); pr = pr * keep; pd = pd * keep
    for c in pipes: c.send(("close", None))
    out = dict(ckpt=a.evalw, nomem=a.nomem, nostep=a.nostep, trials_per_env=a.trials, by=[dict(boss=b, fight=k + 1, n=len(v), wins=sum(x["outcome"] == "win" for x in v),
               dmg=round(float(np.mean([x["dmg"] for x in v])), 3)) for (b, k), v in sorted(per.items())])
    print(json.dumps(out))
    if a.log: open(a.log, "a").write(json.dumps(out) + "\n")


def evaluate(a):
    """Trials of `a.fights` fights on one fixed variant, memory kept across them, no learning. Per-fight-index stats."""
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_VAR"] = str(a.var); os.environ.pop("ARENA_VARMIX", None)
    os.environ["ARENA_EMB"] = a.emb
    from godot_env import GodotArena
    g = GodotArena(port=a.port, boss=a.boss); st = torch.load(a.eval); net = RNet(st["body.0.weight"].shape[1] - G.NA - 2); net.load_state_dict(st); net.eval()
    per = [[] for _ in range(a.fights)]
    for tr in range(a.trials):
        hx = torch.zeros(1, net.gru.hidden_size); pa = torch.zeros(1, dtype=torch.long); pr = torch.zeros(1); pd = torch.zeros(1)
        for k in range(a.fights):
            if a.nomem: hx = torch.zeros(1, net.gru.hidden_size); pa = torch.zeros(1, dtype=torch.long); pr = torch.zeros(1); pd = torch.zeros(1)
            o = g.reset(100000 * a.seed + 100 * tr + k); S = [G.feats(o, None)] * G.BUF
            while not o["done"]:
                if a.nostep or a.ff: hx = torch.zeros_like(hx)
                if a.noprev: pa, pr, pd = torch.zeros_like(pa), torch.zeros_like(pr), torch.zeros_like(pd)
                with torch.no_grad(): lg, _, hx = net.step(torch.from_numpy(G.present(S))[None], pa, pr, pd, hx)
                act = torch.distributions.Categorical(logits=lg).sample(); o2 = g.step(int(act), 3)
                r = G.KD * (o["boss_hp"] - o2["boss_hp"]) / o2["boss_hp_max"] - G.KH * (o["player_hp"] - o2["player_hp"]) / 100
                if o2["done"]: r += 5.0 if o2["outcome"] == "win" else -G.KDEATH
                pa = act; pr = torch.tensor([float(np.clip(r, -5, 5))]); pd = torch.tensor([float(o2["done"])])
                S = S[1:] + [G.feats(o2, o)]; o = o2
            per[k].append(dict(win=o["outcome"] == "win", dmg=1 - o["boss_hp"] / o["boss_hp_max"]))
    g.close()
    out = dict(boss=a.boss, var=a.var, emb=a.emb, nomem=a.nomem, trials=a.trials, by_fight=[dict(fight=k + 1, wins=sum(x["win"] for x in p), dmg=round(float(np.mean([x["dmg"] for x in p])), 3)) for k, p in enumerate(per)])
    print(json.dumps(out))
    if a.log: open(a.log, "a").write(json.dumps(out) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000); ap.add_argument("--envs", type=int, default=4); ap.add_argument("--rollout", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--port", type=int, default=27000)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="results/rl/meta1"); ap.add_argument("--bosses", default="10")
    ap.add_argument("--init", default=""); ap.add_argument("--eval", default=""); ap.add_argument("--boss", type=int, default=10)
    ap.add_argument("--var", type=int, default=1); ap.add_argument("--emb", default="knight"); ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--fights", type=int, default=5); ap.add_argument("--log", default="")
    ap.add_argument("--replay", type=int, default=0, help="H48: also train on the last N rollouts (ff only)"); ap.add_argument("--vwarm", type=int, default=0, help="updates with policy loss off (critic warm-up)"); ap.add_argument("--embs", default="knight,duelist,greatsword"); ap.add_argument("--eplog", default="", help="per-fight log (practice curves)")
    ap.add_argument("--evalw", default=""); ap.add_argument("--ff", action="store_true"); ap.add_argument("--noprev", action="store_true"); ap.add_argument("--nostep", action="store_true"); ap.add_argument("--nomem", action="store_true", help="ablation: wipe memory before every fight")
    a = ap.parse_args()
    evaluate_w(a) if a.evalw else evaluate(a) if a.eval else train(a)
