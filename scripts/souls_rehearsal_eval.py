"""Learning across deaths by rehearsal. N consecutive fights on each held-out boss (instinct policy). Between fights
the agent practises against bosses imagined from its own reader (timing, combos and geometry of every move seen,
population-prior draws for everything unseen) and fine-tunes its policy with PPO; the next real fight uses the
updated policy. Arms:
  none     : no update between fights (the published evaluation)
  rehearse : practise against the imagined versions of the bosses just fought (reader knowledge carried over)
  generic  : same compute, practise against fresh random bosses (more training, no boss-specific knowledge)
One policy copy is shared by the 48 bosses (each env's observation carries its own reader features)."""
import argparse, copy, json, time, torch, torch.nn as nn
from souls_sim.planner import Planner
from souls_sim.reader import BossReader
from souls_sim.sim import SoulsSim, nobs

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="rehearse"); ap.add_argument("--n", type=int, default=48); ap.add_argument("--fights", type=int, default=8)
ap.add_argument("--ckpt", default="results/souls_sim/final_b.pt"); ap.add_argument("--ids0", type=int, default=10**6 + 500)
ap.add_argument("--diff", type=float, default=0.8); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--reps", type=int, default=16, help="rehearsal envs per boss"); ap.add_argument("--iters", type=int, default=15, help="PPO iterations per gap")
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rollout", type=int, default=64); ap.add_argument("--dump", default="")
ap.add_argument("--adapter", action="store_true", help="freeze the network; learn only a per-boss, per-move logit bias (boss-specific strategy)")
ap.add_argument("--ad_lr", type=float, default=0.03)
ap.add_argument("--reset_reader", action="store_true", help="control: the reader forgets the boss before every fight")
ap.add_argument("--erep", type=int, default=1, help="evaluation replicates per boss (independent envs; the adapter is shared by a boss's replicates)")
ap.add_argument("--true", default="", help="rehearse arm: comma list of boss parameters copied from the TRUE boss instead of the prior (model-gap test), e.g. walk,think,pref,read or dmg,hp,stance")
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
net = Planner(nobs("v3")); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
from souls_sim.sim import K as NK, B_ATK, NA
AD = torch.zeros(a.n, NK + 1, NA, requires_grad=True)     # per-boss strategy: logit bias by the boss's current move (index NK: boss not attacking)
opt = torch.optim.Adam([AD], lr=a.ad_lr) if a.adapter else torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
mi = lambda sm: torch.where(sm.b_state == B_ATK, sm.b_move, torch.full_like(sm.b_move, NK))
n = a.n * a.erep; ids = torch.arange(a.ids0, a.ids0 + a.n).repeat_interleave(a.erep); BOE = torch.arange(n) // a.erep
sim = SoulsSim(n, seed=a.seed, rules="v3", difficulty=a.diff, boss_seed=lambda m: ids[:m]); sim.keep_reader = not a.reset_reader
R = a.reps; E = n * R
LISTS = ("combos", "cur")


def copy_reader(src, dst, rows):
    for k, v in src.__dict__.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == src.B: setattr(dst, k, v[rows].clone())
    dst.combos = [set(src.combos[r]) for r in rows.tolist()]; dst.cur = [[] for _ in rows.tolist()]


BOSS_STATE = ("b_stance", "b_combo", "b_ci", "b_hold")


def imagine(reh, real_rd, reset_rows):
    """Overwrite the boss of the given rehearsal envs with a draw from the reader's belief about boss r // R."""
    keep = {k: v.clone() for k, v in reh.__dict__.items() if (k.startswith("bp_") or k in BOSS_STATE) and torch.is_tensor(v)}
    real_rd.apply(reh, torch.arange(n), R, sim)
    for g in [x for x in a.true.split(",") if x]:   # model-gap test: these parameters from the true boss
        getattr(reh, "bp_" + g).copy_(getattr(sim, "bp_" + g)[torch.arange(n).repeat_interleave(R)])
    m = torch.ones(E, dtype=torch.bool); m[reset_rows] = False
    for k, v in keep.items():
        cur = getattr(reh, k); cur[m] = v[m]
    reh.b_hp[reset_rows] = reh.bp_hp[reset_rows]; reh.b_stance[reset_rows] = reh.bp_stance[reset_rows]


def rehearse():
    """PPO on E imagined (or random) fights, policy starts from the current net."""
    rows = torch.arange(n).repeat_interleave(R)
    if a.arm == "oracle":   # upper bound on between-death learning: practise against the TRUE boss (not the agent's model of it)
        cur = {"idx": torch.arange(E)}; rid = ids[rows]
        reh = SoulsSim(E, seed=int(torch.randint(0, 2**31, (1,))), rules="v3", difficulty=a.diff, boss_seed=lambda m: rid[cur["idx"]][:m])
        _reset = reh.reset
        def _r(idx): cur["idx"] = torch.as_tensor(idx); _reset(idx)
        reh.reset = _r
        reh.keep_reader = True; copy_reader(sim.rd, reh.rd, rows)
    else: reh = SoulsSim(E, seed=int(torch.randint(0, 2**31, (1,))), rules="v3", difficulty=a.diff)
    if a.arm == "rehearse":
        reh.keep_reader = True; copy_reader(sim.rd, reh.rd, rows); imagine(reh, sim.rd, torch.arange(E))
    o = reh.obs(); hx = torch.zeros(E, 256); wins = fights = 0; net.train()
    for it in range(a.iters):
        O, A, LP, V, Rw, D, H0, MI = [], [], [], [], [], [], hx.clone(), []
        with torch.no_grad():
            for t in range(a.rollout):
                l, hx2 = net.belief(o, hx); lg, v = net.heads(l); m_ = mi(reh); MI.append(m_)
                if a.adapter: lg = lg + AD[BOE[rows], m_]
                dist = torch.distributions.Categorical(logits=lg); act = dist.sample()
                o2, r, d, info = reh.step(act)
                O.append(o); A.append(act); LP.append(dist.log_prob(act)); V.append(v); Rw.append(r); D.append(d.float())
                wins += int(info["win"].sum()); fights += int(d.sum())
                if d.any():
                    di = d.nonzero().squeeze(1); reh.reset(di)
                    if a.arm == "oracle": pass   # true boss redrawn by its seed; reader kept (keep_reader)
                    elif a.arm == "rehearse":   # the agent's reader keeps what it knew about this boss; the imagined boss is redrawn
                        copy_into = BossReader(len(di)); copy_reader(sim.rd, copy_into, rows[di])
                        for k, v in copy_into.__dict__.items():
                            if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == len(di): getattr(reh.rd, k)[di] = v
                        for j, e in enumerate(di.tolist()): reh.rd.combos[e] = set(copy_into.combos[j]); reh.rd.cur[e] = []
                        imagine(reh, sim.rd, di)
                    o2 = reh.obs()
                hx = hx2 * (1 - d.float())[:, None]; o = o2
            l, _ = net.belief(o, hx); _, nv = net.heads(l)
        O, A, LP, V, Rw, D, MI = map(torch.stack, (O, A, LP, V, Rw, D, MI)); T = a.rollout
        adv = torch.zeros_like(Rw); last = torch.zeros(E)
        for t in reversed(range(T)):
            nd = 1 - D[t]; delta = Rw[t] + 0.995 * nv * nd - V[t]; last = delta + 0.995 * 0.95 * nd * last; adv[t] = last; nv = V[t]
        ret = adv + V
        for _ in range(3):
            for mb in torch.randperm(E).chunk(4):
                with torch.set_grad_enabled(not a.adapter):
                    h = H0[mb]; Ls = []
                    for t in range(T):
                        l, h = net.belief(O[t, mb], h); Ls.append(l); h = h * (1 - D[t, mb])[:, None]
                    Lt = torch.stack(Ls); lg, v = net.heads(Lt.reshape(-1, Lt.shape[-1])); lg = lg.reshape(T, len(mb), -1); v = v.reshape(T, len(mb))
                if a.adapter: lg = lg + AD[BOE[rows[mb]][None].expand(T, -1), MI[:, mb]]
                dd = torch.distributions.Categorical(logits=lg); lp = dd.log_prob(A[:, mb])
                ad = adv[:, mb]; ad = (ad - ad.mean()) / (ad.std() + 1e-8); ratio = torch.exp(lp - LP[:, mb])
                pg = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean(); vl = 0.5 * ((v - ret[:, mb]) ** 2).mean()
                loss = (pg + 1e-3 * (AD ** 2).mean() if a.adapter else pg + vl) - 0.01 * dd.entropy().mean()
                opt.zero_grad(); loss.backward()
                if not a.adapter: nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
    net.eval()
    return round(wins / max(1, fights), 3), fights


per = []; M = []; t0 = time.time()
for f in range(a.fights):
    sim.reset(torch.arange(n)); o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool); w = torch.zeros(n)
    while not fin.all():
        with torch.no_grad():
            l, hx2 = net.belief(o, hx); lg = net.heads(l)[0]
            if a.adapter: lg = lg + AD[BOE, mi(sim)]
            act = lg.argmax(1)
        hx = hx2; o, r, d, info = sim.step(act); w += (info["win"] & ~fin).float(); fin |= d
    per.append(round(float(w.mean()), 3)); M.append(w.int().tolist()); rec = dict(arm=a.arm, fight=f + 1, win=per[-1], min=round((time.time() - t0) / 60, 1))
    if a.arm != "none" and f < a.fights - 1: rec["practice_win"], rec["practice_fights"] = rehearse()
    print(json.dumps(rec), flush=True)
print(json.dumps(dict(arm=a.arm, per_fight=per, mean=round(sum(per) / len(per), 3))))
if a.dump: json.dump(dict(mode=a.arm, ckpt=a.ckpt, ids0=a.ids0, erep=a.erep, wins=M), open(a.dump, "w"))
