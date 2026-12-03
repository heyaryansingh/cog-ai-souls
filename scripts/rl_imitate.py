"""H39: learning from watching. People don't build their boss-fighting prior by trial and error alone: they watch
others play (guides, streams) and copy what works (observational learning, Bandura 1977; for agents, behaviour
cloning and VPT, Baker et al. 2022). Here a student with no prior watches K fights of an expert (a stand-in for
recorded play: the expert's own actions, so no inverse-dynamics step yet), copies them by supervised learning, and
then practises. The question is the total count: K watched fights + practice fights to first win / to a win rate.
usage: python scripts/rl_imitate.py --teacher results/rl/gen9.pt --boss 10 --demos 20 --out results/rl/imit/b10_k20
       (then practise: python scripts/rl_generalist.py --init results/rl/imit/b10_k20.pt ...)"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_generalist as G


def play(g, net, seed, record=None, greedy=False):
    o = g.reset(seed); S = [G.feats(o, None)] * G.BUF
    while not o["done"]:
        x = G.present(S)
        with torch.no_grad(): lg, _ = net(torch.from_numpy(x)[None])
        act = int(lg[0].argmax()) if greedy else int(torch.distributions.Categorical(logits=lg[0]).sample())
        if record is not None: record.append((x, act))
        o2 = g.step(act, 3); S = S[1:] + [G.feats(o2, o)]; o = o2
    return dict(win=o["outcome"] == "win", dmg=round(1 - o["boss_hp"] / o["boss_hp_max"], 3))


def main(a):
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_EMB"] = a.emb; os.environ["ARENA_VARMIX"] = "1"
    os.environ.pop("ARENA_VAR", None)
    from godot_env import GodotArena
    torch.manual_seed(a.seed); g = GodotArena(port=a.port, boss=a.boss)
    st = torch.load(a.teacher); T = G.Net(st["body.0.weight"].shape[1]); T.load_state_dict(st); T.eval()
    data, dres = [], []
    for k in range(a.demos):                                    # watch: fresh boss variants, seeds 7000+
        dres.append(play(g, T, 7000 + 100 * a.seed + k, record=data))
    X = torch.from_numpy(np.stack([d[0] for d in data])); Y = torch.tensor([d[1] for d in data])
    S = G.Net(X.shape[1]); opt = torch.optim.Adam(S.parameters(), lr=1e-3); n = len(X)
    for ep in range(a.epochs):                                  # copy: supervised, no reward used
        perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, 256):
            idx = perm[i:i + 256]; lg, _ = S(X[idx]); loss = nn.functional.cross_entropy(lg, Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(idx)
    acc = float((S(X)[0].argmax(1) == Y).float().mean())
    S.eval(); tres = [play(g, S, 9000 + 100 * a.seed + k) for k in range(a.test)]   # unseen variants, no practice yet
    g.close(); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); torch.save(S.state_dict(), a.out + ".pt")
    r = dict(boss=a.boss, demos=a.demos, frames=n, teacher_wins=sum(x["win"] for x in dres), bc_loss=round(tot / n, 3), bc_acc=round(acc, 3),
             test=a.test, student_wins=sum(x["win"] for x in tres), student_dmg=round(float(np.mean([x["dmg"] for x in tres])), 3))
    print(json.dumps(r)); open(a.out + ".json", "w").write(json.dumps(r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="results/rl/gen9.pt"); ap.add_argument("--boss", type=int, default=10)
    ap.add_argument("--demos", type=int, default=20); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--test", type=int, default=20)
    ap.add_argument("--emb", default="knight"); ap.add_argument("--port", type=int, default=28500); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/rl/imit/b10_k20")
    main(ap.parse_args())
