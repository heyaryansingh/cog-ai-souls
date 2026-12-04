"""Engine 2: FootsiesGym (GPL, open C port of HiFight's Footsies). Our agent is p1; p2 is a scripted opponent ("boss").

Opponents (the boss variants of this engine):
  battleai  the original Footsies BattleAI (rule-based benchmark bot), optionally with a whiff-punish probability
  rush      walks/dashes in and attacks when close
  turtle    blocks (holds back) and only counter-attacks after a whiffed opponent attack
  random    uniform random actions
One fight = one Footsies round (reward +1 win, -1 loss, 0 timeout). We count fights, as everywhere else.

Learner: the same slow PPO regime that worked in the souls arena (H42b): full-batch updates, 3 epochs, lr 2e-4.
"""
import argparse, collections, json, os, time
import numpy as np, torch, torch.nn as nn
from footsiesgym.c.env import FootsiesCEnv
from footsiesgym.footsies.game import constants as C
from footsiesgym.footsies.game.footsies_bot import FootsiesBot

GA2ENV_P2 = {C.GameActions.NONE: 0, C.GameActions.LEFT: 2, C.GameActions.RIGHT: 1,      # p2 faces left: LEFT = forward
             C.GameActions.ATTACK: 3, C.GameActions.LEFT_ATTACK: 5, C.GameActions.RIGHT_ATTACK: 4}
BLOCK = {301, 305, 306, 350}; NORMAL = {100, 105}; SPECIAL = {110, 115}


def fight_state(f, i):
    a = int(f["p1_current_action_id"][i])
    return dict(distance_x=abs(float(f["p1_position_x"][i]) - float(f["p2_position_x"][i])), is_opponent_damage=a == 200,
                is_opponent_guard_break=a == 310, is_opponent_blocking=a in BLOCK, is_opponent_normal_attack=a in NORMAL,
                is_opponent_special_attack=a in SPECIAL, is_facing_right=bool(f["p2_is_face_right"][i]))


class Opponent:
    def __init__(s, kind, n, rng, punish=0.9):
        s.kind, s.rng, s.n = kind, rng, n; s.bot = FootsiesBot(frame_skip=4) if kind == "battleai" else None; s.punish = punish

    def act(s, f):
        out = np.zeros(s.n, np.int64)
        for i in range(s.n):
            st = fight_state(f, i)
            if s.kind == "battleai":
                out[i] = GA2ENV_P2[s.bot.get_next_input(i, "p2", st)]
            elif s.kind == "rush":
                out[i] = 3 if st["distance_x"] < 2.2 and s.rng.random() < 0.5 else 2
            elif s.kind == "turtle":
                out[i] = 5 if (st["is_opponent_normal_attack"] or st["is_opponent_special_attack"]) and st["distance_x"] < 2.6 else 1
            else:
                out[i] = s.rng.integers(0, 6)
        return out


class Net(nn.Module):
    def __init__(s, n_in, na=6, h=256):
        super().__init__(); s.body = nn.Sequential(nn.Linear(n_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh()); s.pi = nn.Linear(h, na); s.v = nn.Linear(h, 1)

    def forward(s, x):
        z = s.body(x); return s.pi(z), s.v(z).squeeze(-1)


def run(a):
    torch.manual_seed(a.seed); torch.set_num_threads(1); rng = np.random.default_rng(a.seed); E = a.envs
    env = FootsiesCEnv(num_envs=E, max_t=a.max_t); opp = Opponent(a.opp, E, rng)
    obs = env.reset()["p1"].copy(); net = Net(obs.shape[1])
    if a.init: net.load_state_dict(torch.load(a.init))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr); fights = []; t0 = time.time(); upd = 0
    logf = open(a.eplog, "a") if a.eplog else None
    while len(fights) < a.fights:
        B = collections.defaultdict(list)
        for t in range(a.rollout):
            f = env.raw_fields(); p2 = opp.act(f)
            with torch.no_grad(): lg, v = net(torch.from_numpy(obs))
            d = torch.distributions.Categorical(logits=lg); act = d.sample()
            o, r, term, trunc = env.step({"p1": act.numpy(), "p2": p2})
            done = term["p1"] | trunc["p1"]; rew = r["p1"].copy()
            B["o"].append(obs); B["a"].append(act); B["lp"].append(d.log_prob(act)); B["v"].append(v); B["r"].append(torch.from_numpy(rew)); B["d"].append(torch.from_numpy(done.astype(np.float32)))
            for i in np.nonzero(done)[0]:
                fights.append(float(rew[i]))
                if logf: logf.write(json.dumps(dict(fight=len(fights), win=int(rew[i] > 0), r=float(rew[i]), opp=a.opp, upd=upd)) + "\n")
            obs = o["p1"].copy()
        with torch.no_grad(): _, nv = net(torch.from_numpy(obs))
        R = torch.stack(B["r"]); D = torch.stack(B["d"]); V = torch.stack(B["v"]); T = a.rollout
        adv = torch.zeros(T, E); last = torch.zeros(E)
        for t in reversed(range(T)):
            nd = 1 - D[t]; delta = R[t] + a.gamma * nv * nd - V[t]; last = delta + a.gamma * a.lam * nd * last; adv[t] = last; nv = V[t]
        ret = (adv + V).reshape(-1); adv = adv.reshape(-1); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        O = torch.from_numpy(np.stack(B["o"]).reshape(T * E, -1)); A = torch.stack(B["a"]).reshape(-1); LP = torch.stack(B["lp"]).reshape(-1)
        if a.lr > 0:
            for _ in range(a.epochs):
                lg, v = net(O); d = torch.distributions.Categorical(logits=lg); ratio = torch.exp(d.log_prob(A) - LP)
                loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.5 * ((v - ret) ** 2).mean() - a.ent * d.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        upd += 1
        if upd % 10 == 0:
            h = fights[-200:]; print(json.dumps(dict(upd=upd, fights=len(fights), win=round(float(np.mean([x > 0 for x in h])), 3) if h else None, sps=round(upd * T * E / (time.time() - t0)))), flush=True)
    if a.out: torch.save(net.state_dict(), a.out)
    return fights


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", default="battleai", choices=["battleai", "rush", "turtle", "random"]); ap.add_argument("--fights", type=int, default=2000)
    ap.add_argument("--envs", type=int, default=16); ap.add_argument("--rollout", type=int, default=128); ap.add_argument("--max_t", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--lam", type=float, default=0.95); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=""); ap.add_argument("--out", default=""); ap.add_argument("--eplog", default="")
    run(ap.parse_args())
