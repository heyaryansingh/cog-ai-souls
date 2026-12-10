"""Planning agent for SoulsSim: a recurrent belief over the boss + a learned latent world model + decision-time search.

  belief    GRU over observations -> h (an implicit posterior over which move is coming and when).
  boss model  auxiliary heads read h and predict the boss's hidden timing: time until the current swing goes active and
            which segment it is in (wind-up / held / active / recovery / not attacking). Trained with the simulator's
            privileged labels, so the belief is forced to represent the boss explicitly (the "Reading the Boss" idea);
            at test time no labels are needed.
  world model  latent l = proj(h); l' = l + f(l, a); heads r(l, a), v(l), pi(l). Trained MuZero/EfficientZero-style by
            unrolling K steps along real trajectories (reward, return, action and latent-consistency targets).
  search    at each decision: take the prior's top-k actions, imagine D steps ahead with the model (following the prior),
            score each first action by imagined reward + discounted value, act on the best. The chosen imagined line is
            the agent's "plan" and can be drawn in videos.
  learning  PPO on the prior (actor-critic), plus the model and boss-model losses on the same data; optional
            expert iteration: act with search and distil the search choice into the prior.
"""
import argparse, json, time
import torch, torch.nn as nn, torch.nn.functional as F
from souls_sim.sim import SoulsSim, NA, NB, nobs, B_ATK

NSEG = 5


class Planner(nn.Module):
    def __init__(s, n_in, h=256, lat=256):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(n_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()); s.gru = nn.GRUCell(h, h)
        s.proj = nn.Sequential(nn.Linear(2 * h, lat), nn.LayerNorm(lat))
        s.pi = nn.Sequential(nn.Linear(lat, h), nn.SiLU(), nn.Linear(h, NA)); s.v = nn.Sequential(nn.Linear(lat, h), nn.SiLU(), nn.Linear(h, 1))
        s.aemb = nn.Embedding(NA, 64)
        s.dyn = nn.Sequential(nn.Linear(lat + 64, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, lat))
        s.rew = nn.Sequential(nn.Linear(lat + 64, h), nn.SiLU(), nn.Linear(h, 1))
        s.aux_t = nn.Linear(lat, 1); s.aux_seg = nn.Linear(lat, NSEG)
        s.norm = nn.LayerNorm(lat)
        nn.init.zeros_(s.pi[-1].weight); nn.init.zeros_(s.pi[-1].bias)

    def belief(s, o, hx):
        z = s.enc(o); hx = s.gru(z, hx); return s.proj(torch.cat([z, hx], 1)), hx

    def heads(s, l):
        return s.pi(l), s.v(l).squeeze(-1)

    def step_model(s, l, a):
        e = s.aemb(a); x = torch.cat([l, e], 1); return s.norm(l + s.dyn(x)), s.rew(x).squeeze(-1)

    @torch.no_grad()
    def search(s, l, k=6, depth=4, gamma=0.995, temp=0.0, beta=0.0):
        """Batched lookahead from latent l (B, lat). Returns chosen action (B,), Q of the top-k (B, k), the actions (B, k),
        and the imagined line (B, depth+1) for the chosen action."""
        B = l.shape[0]; lg, _ = s.heads(l); top = lg.topk(k, 1).indices                       # (B, k)
        L = l[:, None].expand(B, k, l.shape[1]).reshape(B * k, -1); a = top.reshape(-1)
        q = torch.zeros(B * k, device=l.device); disc = 1.0; line = [a]
        for d in range(depth + 1):
            L, r = s.step_model(L, a); q = q + disc * r; disc *= gamma
            plg, v = s.heads(L)
            if d == depth: q = q + disc * v
            else: a = plg.argmax(1); line.append(a)
        q = q.reshape(B, k)
        if beta: q = q + beta * torch.log_softmax(lg, 1).gather(1, top)      # prior-regularised choice (trust the model only by margin)
        idx = q.argmax(1) if temp == 0 else torch.distributions.Categorical(logits=q / temp).sample()
        act = top.gather(1, idx[:, None]).squeeze(1)
        plan = torch.stack(line, 1).reshape(B, k, -1)[torch.arange(B), idx]
        return act, q, top, plan


@torch.no_grad()
def sim_search(net, sim, idx, o, hx, k=6, horizon=10, gamma=0.995, belief=None, reader=None, particles=1, rtemp=0.0, ident_ctrl=False, no_trade=False, dodge_cands=False, hp_w=0.0):
    """Plan by simulation: for envs idx, try the prior's top-k actions in cloned simulators, follow the prior
    for `horizon` steps (1 s), score by return + value, averaged over `particles` sampled bosses (from the belief or
    the reader). rtemp > 0 samples rollout actions with that temperature instead of greedy. Returns the best action."""
    from souls_sim.sim import clone_rep
    def _mask(lg_, sm):   # no_trade: never start an attack while the boss is winding up (test of whether trading pays)
        if not no_trade: return lg_
        from souls_sim.sim import B_ATK as _BA, SEG_HOLD as _SH
        wind = (sm.b_state == _BA) & (sm.b_seg <= _SH); atk = torch.zeros(lg_.shape[1], dtype=torch.bool, device=lg_.device)
        atk[2::NB] = True; atk[5::NB] = True
        return lg_.masked_fill(wind[:, None] & atk[None], -1e9)
    l, h = net.belief(o[idx], hx[idx]); lg, _ = net.heads(l)
    if no_trade:
        from souls_sim.sim import B_ATK as _BA, SEG_HOLD as _SH
        w0 = net.aux_seg(l).argmax(1) <= _SH; am = torch.zeros(lg.shape[1], dtype=torch.bool); am[2::NB] = True; am[5::NB] = True   # root: the agent's own perceived wind-up, not the true segment
        lg = lg.masked_fill(w0[:, None] & am[None], -1e9)
    top = lg.topk(k, 1).indices          # (n, k)
    if dodge_cands:   # always consider the defensive options too (side rolls, back roll, stay), so a timed dodge can win the search even when the prior never proposes it
        forced = torch.tensor([3 * NB + 1, 7 * NB + 1, 5 * NB + 1], device=lg.device)
        top = torch.cat([top[:, :k - 3], forced[None].expand(len(idx), 3)], 1)
    kp = k * particles
    c = clone_rep(sim, idx, kp)
    if belief is not None:
        from souls_sim.sim import perturb_boss
        perturb_boss(c, **belief)
    if reader is not None: reader.apply(c, idx, kp, sim)
    if ident_ctrl: c.cmap = torch.arange(c.cmap.shape[1], device=c.dev).repeat(c.B, 1)   # imagine in intended actions (controls already read)
    hh = h.repeat_interleave(kp, 0); a = top.repeat_interleave(particles, 1).reshape(-1)
    G = torch.zeros(c.B, device=o.device); disc = 1.0; alive = torch.ones(c.B, device=o.device)
    for t in range(horizon):
        php = c.p_hp.clone(); oo, r, d, _ = c.step(a); G = G + disc * (r - hp_w * (php - c.p_hp).clamp_min(0)) * alive; disc *= gamma; alive = alive * (1 - d.float())
        ll, hh = net.belief(oo, hh); plg, v = net.heads(ll); plg = _mask(plg, c)
        a = torch.distributions.Categorical(logits=plg / rtemp).sample() if rtemp > 0 else plg.argmax(1)
    G = G + disc * v * alive
    best = G.reshape(len(idx), k, particles).mean(2).argmax(1)
    return top.gather(1, best[:, None]).squeeze(1)


def opening_teacher(sim):
    """Privileged training-only teacher for attack timing: inside a boss opening (end-of-combo recovery, idle time, posture
    break) with time for a light attack to land after the input delay -> light attack; if it is reachable by walking first
    -> step in. Elsewhere: no target (-1). The agent never sees this at test time."""
    from souls_sim.sim import B_STALK as BS, B_BROKEN as BB, SEG_REC as SR, L as LL
    nxt = sim.bp_combo[sim.ar, sim.b_combo, (sim.b_ci + 1).clamp(max=LL - 1)]
    last = ~((sim.b_ci + 1 < LL) & (nxt >= 0))
    rec_left = sim._mv("rec") - sim.b_segt
    t_av = torch.where((sim.b_state == B_ATK) & (sim.b_seg == SR) & last, rec_left,
           torch.where(sim.b_state == BB, 75 - sim.b_t, torch.full_like(rec_left, -1.0)))   # idle time is not an opening in v3: the boss reads attacks
    need = 3 * sim.lat + sim.pp_lstart + sim.pp_lact
    dist = (sim.b_pos - sim.p_pos).norm(dim=1); reach = sim.pp_reach + 0.9 - 0.2
    free = (sim.p_state == 0) | (sim.p_state == 4)
    hit_now = free & (t_av >= need) & (dist <= reach)
    walk_t = (dist - reach).clamp_min(0) / (sim.pp_walk / 30)
    step_in = free & ~hit_now & (t_av >= need + walk_t) & (dist <= reach + 2.5)
    out = torch.where(hit_now, 2, torch.where(step_in, NB, -1))
    if getattr(sim, "_dodge_teacher", False):   # late roll: press so the i-frames (after the input delay) cover the strike
        o = sim.oracle(); from souls_sim.sim import SEG_HOLD as SH
        tta = o["t_to_active"]; reach = sim._mv("reach") + sim._mv("lunge") + 0.8
        lead = 3 * sim.lat + sim.pp_i0 + 3
        threat = (sim.b_state == B_ATK) & (sim.b_seg <= SH) & (dist < reach + 0.5)
        ok = free & threat & (tta <= lead + 6) & (tta >= lead - 3) & (sim.p_st > 0)
        out = torch.where(ok, 3 * NB + 1, torch.where(free & threat & (tta > lead + 6), torch.where(out == 2, -1, out), out))   # sideways roll; no attack starts into a wind-up
    return out


def aux_targets(sim):
    o = sim.oracle(); atk = o["state"] == B_ATK
    seg = torch.where(atk, o["seg"], torch.full_like(o["seg"], 4))
    tta = torch.where(atk, o["t_to_active"].clamp(0, 60) / 30, torch.zeros_like(o["t_to_active"]))
    return tta, seg, atk.float()


@torch.no_grad()
def evaluate(net, n=256, seed=123, ids0=10**6, use_search=False, k=6, depth=4, device="cpu", **kw):
    ids = torch.arange(ids0, ids0 + n)
    sim = SoulsSim(n, device=device, seed=seed, boss_seed=lambda m, it=iter([ids]): next(it, ids)[:m], **kw)
    o = sim.obs(); hx = torch.zeros(n, net.gru.hidden_size, device=device); fin = torch.zeros(n, dtype=torch.bool, device=device)
    w = torch.zeros(n, device=device); dmg = torch.zeros(n, device=device)
    while not fin.all():
        l, hx = net.belief(o, hx)
        if use_search: a = net.search(l, k, depth)[0]
        else: a = torch.distributions.Categorical(logits=net.heads(l)[0]).sample()
        o, r, d, info = sim.step(a)
        w += (info["win"] & ~fin).float(); dmg = torch.where(d & ~fin, info["dmg_dealt"], dmg); fin |= d
    return float(w.mean()), float(dmg.mean())


def train(a):
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads); dev = a.device
    ctrl = {"none": None, "mix": "mix"}.get(a.ctrl, None if a.ctrl in ("none", "mix") else int(a.ctrl))
    sim = SoulsSim(a.envs, device=dev, seed=a.seed, difficulty=a.diff, rules=a.rules, ctrl_seed=None, prev_in=a.prev_in)
    sim.ctrl_kind = a.ctrl_kind; sim.ctrl_seed = ctrl; sim.reset(sim.ar); import souls_sim.sim as _S; _S.CTRL_KIND = a.ctrl_kind
    net = Planner(sim.obs().shape[1], a.hidden).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    if a.init:
        sd = torch.load(a.init, map_location=a.device); w = sd["enc.0.weight"]; want = net.enc[0].weight.shape[1]
        if w.shape[1] < want: sd["enc.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], want - w.shape[1])], 1)   # new inputs start ignored
        net.load_state_dict(sd)
    style = None
    if a.style > 0:
        from souls_sim.style import FootageStyle; style = FootageStyle(device=dev)
    reader = None
    if a.reader:
        from souls_sim.reader import BossReader
        reader = BossReader(a.envs); sim.recorder = reader.observe
    o = sim.obs(); hx = torch.zeros(a.envs, a.hidden, device=dev)
    steps = 0; t0 = time.time(); log = open(a.log, "a") if a.log else None; wins = fights = 0; fights_total = 0; best = -1; it = 0
    T, E, K = a.rollout, a.envs, a.unroll
    while steps < a.steps:
        O, A, LP, V, R, D, TT, SG, AT, H0, TM, OT = [], [], [], [], [], [], [], [], [], hx.clone(), [], []; DRL = []
        with torch.no_grad():
            for t in range(T):
                tt, sg, at = aux_targets(sim)
                l, hx2 = net.belief(o, hx); lg, v = net.heads(l); dist = torch.distributions.Categorical(logits=lg)
                if a.simsearch > 0:   # expert iteration with the simulator as the planner (teacher), on a subset of envs
                    act = dist.sample(); sidx = torch.randperm(E, device=dev)[:a.simsearch]
                    act[sidx] = sim_search(net, sim, sidx, o, hx, a.k, a.horizon, reader=reader)
                    tm = torch.zeros(E, dtype=torch.bool, device=dev); tm[sidx] = True
                elif a.search_frac > 0:   # expert iteration: some envs act with search; PPO uses the prior's log-prob of that action
                    sa = net.search(l, a.k, a.depth)[0]; use = torch.rand(E, device=dev) < a.search_frac
                    act = torch.where(use, sa, dist.sample())
                else: act = dist.sample()
                if a.simsearch <= 0: tm = torch.zeros(E, dtype=torch.bool, device=dev)
                sim._dodge_teacher = a.dodge_bc; ot = opening_teacher(sim) if a.open_bc > 0 else torch.full((E,), -1, device=dev)
                sb = style.bonus(sim, act) * a.style if style is not None else 0.0
                o2, r, d, info = sim.step(act); r = r + sb
                if a.punish > 0:   # dodge-then-punish shaping: hits landed in the boss's opening, and clean roll dodges
                    from souls_sim.sim import B_ATK as _BA, B_STALK as _BS, SEG_REC as _SR, L as _L
                    nxt = sim.bp_combo[sim.ar, sim.b_combo, (sim.b_ci + 1).clamp(max=_L - 1)]
                    last = ~((sim.b_ci + 1 < _L) & (nxt >= 0))
                    opening = ((sim.b_state == _BA) & (sim.b_seg == _SR) & last) | ((sim.b_state == _BS) & (sim.b_t < 20))
                    r = r + a.punish * (info["hit_dealt"] * opening.float() + 0.3 * info["roll_dodge"])
                TM.append(tm); O.append(o); A.append(act); LP.append(dist.log_prob(act)); V.append(v); R.append(r); D.append(d.float()); TT.append(tt); SG.append(sg); AT.append(at); OT.append(ot)
                wins += int(info["win"].sum()); fights += int(d.sum()); fights_total += int(d.sum())
                if d.any():
                    di = d.nonzero().squeeze(1); sim.reset(di); o2 = sim.obs()
                    if reader is not None: reader.reset_rows(di)
                rs = (d & sim.newboss) if a.keep_h else d   # keep_h: the recurrent state survives deaths against the same boss (RL^2-style)
                hx = hx2 * (1 - rs.float())[:, None]; o = o2; DRL.append(rs.float())
            l, _ = net.belief(o, hx); _, nv = net.heads(l)
        O, A, LP, V, R, D, TM = map(torch.stack, (O, A, LP, V, R, D, TM)); DR = torch.stack(DRL); TT, SG, AT, OT = map(torch.stack, (TT, SG, AT, OT))
        adv = torch.zeros_like(R); last = torch.zeros(E, device=dev)
        for t in reversed(range(T)):
            nd = 1 - D[t]; delta = R[t] + a.gamma * nv * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = V[t]
        ret = adv + V
        stats = {}
        for _ in range(a.epochs):
            for mb in torch.randperm(E, device=dev).chunk(a.minibatches):
                h = H0[mb]; Ls = []
                for t in range(T):
                    l, h = net.belief(O[t, mb], h); Ls.append(l); h = h * (1 - (DR[t, mb] if a.keep_h else D[t, mb]))[:, None]
                Lt = torch.stack(Ls)                                            # (T, m, lat)
                lg, v = net.heads(Lt.reshape(-1, Lt.shape[-1])); lg = lg.reshape(T, len(mb), -1); v = v.reshape(T, len(mb))
                dd = torch.distributions.Categorical(logits=lg); lp = dd.log_prob(A[:, mb]); ent = dd.entropy()
                ad = adv[:, mb]; ad = (ad - ad.mean()) / (ad.std() + 1e-8); ratio = torch.exp(lp - LP[:, mb])
                onp = 1.0 - TM[:, mb].float()                                   # PPO only on the prior's own (on-policy) actions
                pg = -(torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad) * onp).sum() / onp.sum().clamp_min(1)
                vl = 0.5 * ((v - ret[:, mb]) ** 2).mean()
                # boss model (privileged auxiliary targets)
                at_ = AT[:, mb]; flat = Lt.reshape(-1, Lt.shape[-1])
                l_t = ((net.aux_t(flat).squeeze(-1) - TT[:, mb].reshape(-1)) ** 2 * at_.reshape(-1)).sum() / at_.sum().clamp_min(1)
                l_s = F.cross_entropy(net.aux_seg(flat), SG[:, mb].reshape(-1))
                # world model: unroll K steps from every start (no unroll across episode ends)
                wm = 0.0; S0 = T - K; m = len(mb)
                sel = torch.randperm(S0 * m, device=dev)[:max(1, int(a.wm_sub * S0 * m))]      # subsample unroll starts (speed)
                ti, ei = sel // m, sel % m
                lat = Lt[ti, ei]; alive = torch.ones(len(sel), device=dev); mbe = mb[ei]
                for j in range(K):
                    aj = A[ti + j, mbe]; lat, rh = net.step_model(lat, aj)
                    tgt_r = R[ti + j, mbe]; tgt_l = Lt[ti + j + 1, ei].detach(); tgt_v = ret[ti + j + 1, mbe]
                    plg, pv = net.heads(lat)
                    nxt_a = A[ti + j + 1, mbe]
                    lr_ = (rh - tgt_r) ** 2; lc = 1 - F.cosine_similarity(lat, tgt_l, dim=1)
                    lv_ = (pv - tgt_v) ** 2; lpi = F.cross_entropy(plg, nxt_a, reduction="none")
                    wm = wm + ((lr_ + lc + 0.25 * lv_ + 0.1 * lpi) * alive).sum() / alive.sum().clamp_min(1) / K
                    alive = alive * (1 - D[ti + j, mbe])
                tmm = TM[:, mb].float()
                distil = -(lp * tmm).sum() / tmm.sum().clamp_min(1)          # imitate the simulator-planner's choices
                loss = pg + vl - a.ent * ent.mean() + a.distil * distil + a.aux * (l_t + l_s) + a.wm * wm
                if a.open_bc > 0:   # imitate the opening teacher only where it has a target (annealed to 0 with --anneal)
                    otm = OT[:, mb]; om = otm >= 0; bcw = a.open_bc * (max(0.0, 1 - steps / (0.6 * a.steps)) if a.anneal else 1.0)
                    if om.any() and bcw > 0: loss = loss + bcw * F.cross_entropy(lg[om], otm[om])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                stats = dict(pg=pg.item(), vl=vl.item(), tta=l_t.item(), seg=l_s.item(), wm=float(wm))
        steps += T * E; it += 1
        if it % a.eval_every == 0:
            ev_w, ev_d = evaluate(net, 256, device=dev, difficulty=a.diff, rules=a.rules, prev_in=a.prev_in, ctrl_seed="mix_test" if a.ctrl == "mix" else (None if a.ctrl == "none" else int(a.ctrl)))
            rec = dict(steps=steps, fights=fights_total, train_win=round(wins / max(1, fights), 3), heldout_win=ev_w, heldout_dmg=round(ev_d, 3),
                       sps=round(steps / (time.time() - t0)), min=round((time.time() - t0) / 60, 1), **{k: round(v, 3) for k, v in stats.items()})
            if it % (a.eval_every * 5) == 0:
                rec["heldout_win_search"], rec["heldout_dmg_search"] = evaluate(net, 256, device=dev, use_search=True, k=a.k, depth=a.depth, difficulty=a.diff, rules=a.rules, prev_in=a.prev_in, ctrl_seed="mix_test" if a.ctrl == "mix" else (None if a.ctrl == "none" else int(a.ctrl)))
            if a.auto_diff > 0 and rec["train_win"] > a.auto_thr and a.diff < a.auto_diff - 1e-6:   # automatic curriculum
                a.diff = round(min(a.auto_diff, a.diff + 0.05), 3); sim.diff = a.diff; rec["diff_up"] = a.diff
            rec["diff"] = a.diff
            print(json.dumps(rec), flush=True); wins = fights = 0
            if log: log.write(json.dumps(rec) + "\n"); log.flush()
            if a.out:
                torch.save(net.state_dict(), a.out)
                if ev_w >= best: best = ev_w; torch.save(net.state_dict(), a.out.replace(".pt", "_best.pt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024); ap.add_argument("--rollout", type=int, default=64); ap.add_argument("--steps", type=int, default=100_000_000)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--minibatches", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995); ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01); ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--diff", type=float, default=1.0); ap.add_argument("--rules", default="v1"); ap.add_argument("--ctrl", default="none"); ap.add_argument("--ctrl_kind", default="all"); ap.add_argument("--prev_in", action="store_true")
    ap.add_argument("--unroll", type=int, default=5); ap.add_argument("--aux", type=float, default=1.0); ap.add_argument("--wm", type=float, default=1.0); ap.add_argument("--wm_sub", type=float, default=0.25)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--depth", type=int, default=4); ap.add_argument("--search_frac", type=float, default=0.0)
    ap.add_argument("--simsearch", type=int, default=0, help="envs per step that act with simulator search (expert iteration)")
    ap.add_argument("--horizon", type=int, default=10); ap.add_argument("--reader", action="store_true"); ap.add_argument("--distil", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval_every", type=int, default=10); ap.add_argument("--init", default=""); ap.add_argument("--style", type=float, default=0.0); ap.add_argument("--punish", type=float, default=0.0); ap.add_argument("--open_bc", type=float, default=0.0); ap.add_argument("--dodge_bc", action="store_true"); ap.add_argument("--anneal", action="store_true"); ap.add_argument("--auto_thr", type=float, default=0.35); ap.add_argument("--auto_diff", type=float, default=0.0, help="raise difficulty by 0.05 whenever the training win rate passes 0.35, up to this value"); ap.add_argument("--out", default=""); ap.add_argument("--log", default="")
    ap.add_argument("--keep_h", action="store_true", help="keep the GRU state across fights against the same boss (use with REPEAT_FIGHTS)")
    train(ap.parse_args())
