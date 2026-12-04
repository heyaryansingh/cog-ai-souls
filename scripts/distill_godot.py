"""X2 step 1: put our arena's souls skill into the shared multigame agent. The robust teacher (abl_ffnoprev) plays boss 10 on
real variants; the student (semantic obs + Godot adapter -> core) learns the teacher's actions mapped to semantic actions.
DAgger rounds: after the first round the student plays and the teacher labels the states it reaches."""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multigame as MG

ap = argparse.ArgumentParser(); ap.add_argument("--fights", type=int, default=40); ap.add_argument("--dagger", type=int, default=2)
ap.add_argument("--test", type=int, default=20); ap.add_argument("--out", default="results/multigame/godot_distill.pt"); ap.add_argument("--port", type=int, default=48000)
ap.add_argument("--log", default="results/multigame/distill.jsonl"); a = ap.parse_args()
env = MG.GodotEnv(a.port, 7)
import eval_retention as ER
T = ER.load("results/rl/abl_ffnoprev.pt"); net = MG.Agent({"godot": env.raw_dim}); torch.manual_seed(0)
S, W, Y = [], [], []

def play(n, student):
    wins = 0
    for _ in range(n):
        sm, rw = env.reset(); ss, ws = [sm] * MG.STACK, [rw] * MG.STACK; done = False
        while not done:
            s_ = np.concatenate(ss); w_ = np.concatenate(ws).astype(np.float32)
            with torch.no_grad(): ta = int(torch.distributions.Categorical(logits=T(torch.from_numpy(w_)[None])[0][0]).sample())
            S.append(s_); W.append(w_); Y.append(MG.godot_to_sem(ta))
            if student:
                with torch.no_grad(): k = int(torch.distributions.Categorical(logits=net("godot", torch.from_numpy(s_)[None], torch.from_numpy(w_)[None])[0][0]).sample())
                sm, rw, r, done, info = env.step(k)
            else:
                sm, rw, r, done, info = env.step_raw(ta)
            ss = ss[1:] + [sm]; ws = ws[1:] + [rw]
        wins += info["win"]
    return wins

def fit(epochs=30):
    X1 = torch.from_numpy(np.stack(S)); X2 = torch.from_numpy(np.stack(W)); y = torch.tensor(Y); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(y)).split(512):
            loss = nn.functional.cross_entropy(net("godot", X1[idx], X2[idx])[0], y[idx]); opt.zero_grad(); loss.backward(); opt.step()

def evaluate(n):
    wins = 0
    for _ in range(n):
        sm, rw = env.reset(); ss, ws = [sm] * MG.STACK, [rw] * MG.STACK; done = False
        while not done:
            with torch.no_grad(): k = int(torch.distributions.Categorical(logits=net("godot", torch.from_numpy(np.concatenate(ss))[None], torch.from_numpy(np.concatenate(ws).astype(np.float32))[None])[0][0]).sample())
            sm, rw, r, done, info = env.step(k); ss = ss[1:] + [sm]; ws = ws[1:] + [rw]
        wins += info["win"]
    return wins

os.makedirs(os.path.dirname(a.out), exist_ok=True)
tw = play(a.fights, False); fit(); rec = dict(round=0, teacher_wins=tw, n=a.fights, frames=len(Y), student_test=evaluate(a.test), test=a.test)
print(json.dumps(rec), flush=True); open(a.log, "a").write(json.dumps(rec) + "\n")
for r in range(1, a.dagger + 1):
    sw = play(a.fights // 2, True); fit(); rec = dict(round=r, student_play_wins=sw, frames=len(Y), student_test=evaluate(a.test), test=a.test)
    print(json.dumps(rec), flush=True); open(a.log, "a").write(json.dumps(rec) + "\n")
torch.save(net.state_dict(), a.out); env.g.close()
