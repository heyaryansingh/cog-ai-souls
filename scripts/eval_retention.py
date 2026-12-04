"""H44c: does practising on one boss forget others? Evaluate an RNet-ff checkpoint on the base boss and the 20 standard test variants."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import rl_generalist as G, rl_idm as I, rl_meta as M

def load(p):
    st = torch.load(p); R = M.RNet(st["body.0.weight"].shape[1] - G.NA - 2); R.load_state_dict(st); R.eval()
    class _FF(torch.nn.Module):
        def forward(self, x):
            n = len(x); lg, v, _ = R.step(x, torch.zeros(n, dtype=torch.long), torch.zeros(n), torch.zeros(n), torch.zeros(n, R.gru.hidden_size)); return lg, v
    return _FF()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); ap.add_argument("--n", type=int, default=20); ap.add_argument("--port", type=int, default=31000); ap.add_argument("--log"); ap.add_argument("--var0", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.environ["ARENA_PROJECT"] = "godot_arena2"; os.environ["ARENA_EMB"] = "knight"
    for k in ("ARENA_VARMIX", "ARENA_VAR"): os.environ.pop(k, None)
    from godot_env import GodotArena
    g = GodotArena(port=a.port, boss=10); rng = np.random.default_rng(0); T = load(a.ckpt)
    if a.var0:      # H45: only a block of variants (e.g. 300100 for wide), n fights, one per variant
        res = [I.fight(g, rng, a.var0 + k, 9000 + k, I.net_policy(T, student=False))[2] for k in range(a.n)]; g.close()
        rec = dict(ckpt=a.ckpt, tag=a.tag, var0=a.var0, mask=os.environ.get("ARENA_VARMASK", ""), oracle=G.ORACLE, wins=int(sum(r["win"] for r in res)), n=a.n, win_list=[int(r["win"]) for r in res])
        print(json.dumps(rec)); open(a.log, "a").write(json.dumps(rec) + "\n"); sys.exit()
    base = [I.fight(g, rng, 0, 9000 + k, I.net_policy(T, student=False))[2]["win"] for k in range(a.n)]
    test = [I.fight(g, rng, I.TEST0 + k, 9000 + k, I.net_policy(T, student=False))[2]["win"] for k in range(a.n)]
    g.close(); rec = dict(ckpt=a.ckpt, base=int(sum(base)), test=int(sum(test)), n=a.n, base_list=[int(x) for x in base], test_list=[int(x) for x in test])
    print(json.dumps(rec)); open(a.log, "a").write(json.dumps(rec) + "\n")
