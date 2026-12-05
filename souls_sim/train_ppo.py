"""Recurrent PPO at scale on SoulsSim (the baseline the planning agent must beat).
Every fight draws a fresh procedural boss; evaluation uses fixed held-out boss ids (never drawn in training).
"""
import argparse, json, os, time
import torch, torch.nn as nn
from souls_sim.sim import SoulsSim, NA, nobs


class RecPolicy(nn.Module):
    def __init__(s, n_in, h=256):
        super().__init__(); s.enc = nn.Sequential(nn.Linear(n_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        s.gru = nn.GRUCell(h, h); s.pi = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, NA)); s.v = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1))
        nn.init.zeros_(s.pi[-1].weight); nn.init.zeros_(s.pi[-1].bias)

    def forward(s, o, hx):
        z = s.enc(o); hx = s.gru(z, hx); f = torch.cat([z, hx], 1); return s.pi(f), s.v(f).squeeze(-1), hx


@torch.no_grad()
def evaluate(net, n=256, seed=123, ids0=10**6, device="cpu", **kw):
    ids = torch.arange(ids0, ids0 + n)
    sim = SoulsSim(n, device=device, seed=seed, boss_seed=lambda k, it=iter([ids]): next(it, ids)[:k], **kw)
    o = sim.obs(); hx = torch.zeros(n, net.gru.hidden_size, device=device); fin = torch.zeros(n, dtype=torch.bool, device=device)
    w = torch.zeros(n, device=device); dmg = torch.zeros(n, device=device)
    while not fin.all():
        lg, _, hx = net(o, hx); a = torch.distributions.Categorical(logits=lg).sample()
        o, r, d, info = sim.step(a)
        w += (info["win"] & ~fin).float(); dmg = torch.where(d & ~fin, info["dmg_dealt"], dmg); fin |= d
    return float(w.mean()), float(dmg.mean())


def train(a):
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads); dev = a.device
    sim = SoulsSim(a.envs, device=dev, seed=a.seed, difficulty=a.diff, body="random" if a.bodies else "knight", body_seed=0 if a.bodies else None)
    net = RecPolicy(nobs(), a.hidden).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=a.device))
    o = sim.obs(); hx = torch.zeros(a.envs, a.hidden, device=dev)
    steps = a.step0; t0 = time.time(); log = open(a.log, "a") if a.log else None; wins = losses = 0; fights_total = 0; best = -1
    T, E = a.rollout, a.envs
    while steps < a.steps:
        O, A, LP, V, R, D, H0 = [], [], [], [], [], [], hx.clone()
        with torch.no_grad():
            for t in range(T):
                lg, v, hx2 = net(o, hx); dist = torch.distributions.Categorical(logits=lg); act = dist.sample()
                o2, r, d, info = sim.step(act)
                O.append(o); A.append(act); LP.append(dist.log_prob(act)); V.append(v); R.append(r); D.append(d.float())
                wins += int(info["win"].sum()); losses += int(d.sum()); fights_total += int(d.sum())
                if d.any(): sim.reset(d.nonzero().squeeze(1)); o2 = sim.obs()
                hx = hx2 * (1 - d.float())[:, None]; o = o2
            _, nv, _ = net(o, hx)
        O = torch.stack(O); A = torch.stack(A); LP = torch.stack(LP); V = torch.stack(V); R = torch.stack(R); D = torch.stack(D)
        adv = torch.zeros_like(R); last = torch.zeros(E, device=dev)
        for t in reversed(range(T)):
            nd = 1 - D[t]; delta = R[t] + a.gamma * nv * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = V[t]
        ret = adv + V
        for _ in range(a.epochs):
            perm = torch.randperm(E, device=dev)
            for mb in perm.chunk(a.minibatches):
                h = H0[mb]; lps, vs, ents = [], [], []
                for t in range(T):
                    lg, v, h = net(O[t, mb], h); dd = torch.distributions.Categorical(logits=lg)
                    lps.append(dd.log_prob(A[t, mb])); vs.append(v); ents.append(dd.entropy()); h = h * (1 - D[t, mb])[:, None]
                lp = torch.stack(lps); v = torch.stack(vs); ent = torch.stack(ents)
                ad = adv[:, mb]; ad = (ad - ad.mean()) / (ad.std() + 1e-8); ratio = torch.exp(lp - LP[:, mb])
                loss = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean() + 0.5 * ((v - ret[:, mb]) ** 2).mean() - a.ent * ent.mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        steps += T * E
        if (steps - a.step0) // (T * E) % a.eval_every == 0:
            ev_w, ev_d = evaluate(net, 256, device=dev, difficulty=a.diff)
            rec = dict(steps=steps, fights=fights_total, train_win=round(wins / max(1, losses), 3), heldout_win=ev_w, heldout_dmg=round(ev_d, 3),
                       sps=round((steps - a.step0) / (time.time() - t0)), min=round((time.time() - t0) / 60, 1))
            print(json.dumps(rec), flush=True); wins = losses = 0
            if log: log.write(json.dumps(rec) + "\n"); log.flush()
            if a.out:
                torch.save(net.state_dict(), a.out)
                if ev_w >= best: best = ev_w; torch.save(net.state_dict(), a.out.replace(".pt", "_best.pt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024); ap.add_argument("--rollout", type=int, default=64); ap.add_argument("--steps", type=int, default=50_000_000)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--minibatches", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995); ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01); ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--diff", type=float, default=1.0)
    ap.add_argument("--bodies", action="store_true"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--eval_every", type=int, default=20); ap.add_argument("--step0", type=int, default=0)
    ap.add_argument("--init", default=""); ap.add_argument("--out", default=""); ap.add_argument("--log", default="")
    train(ap.parse_args())
