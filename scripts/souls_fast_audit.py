"""Why do fast bosses beat the agent? Per boss swing (instinct, frozen final model): what the player was doing when the
wind-up started (free vs committed to an attack/heal/roll), whether the swing hit, and for hits whether and when a roll
was pressed. Split by boss mean wind-up (< 0.8 s = fast)."""
import argparse, json, torch
from souls_sim.planner import Planner
from souls_sim.reader import BossReader
from souls_sim.sim import SoulsSim, nobs, B_ATK, B_REC, B_BROKEN, SEG_WIND, IDLE, ROLL, LIGHT, HEAVY, GUARD, HEAL, STUN
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=48); ap.add_argument("--erep", type=int, default=2); ap.add_argument("--fights", type=int, default=2)
ap.add_argument("--ckpt", default="results/souls_sim/final_b.pt"); ap.add_argument("--out", default="results/souls_sim/fast_audit.json")
ap.add_argument("--safe", default="", help="diagnostic gate on commitments: comma list of attack,heal; these buttons are masked unless the boss is recovering/broken or > 6 m away (true state)"); a = ap.parse_args()
torch.set_num_threads(1)
net = Planner(nobs("v3")); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net.eval()
n = a.n * a.erep; ids = torch.arange(10**6 + 500, 10**6 + 500 + a.n).repeat_interleave(a.erep); ar = torch.arange(n)
sim = SoulsSim(n, seed=31, rules="v3", difficulty=0.8, boss_seed=lambda m: ids[:m]); sim.keep_reader = True; rd = BossReader(n); sim.recorder = rd.observe
fast = (sim.bp_wind.float().mean(1) / 30 < 0.8)
NAMES = {IDLE: "free", GUARD: "free", ROLL: "roll", LIGHT: "attack", HEAVY: "attack", HEAL: "heal", STUN: "stunned"}
FIGHTS = []; rows = []   # one per swing: fast, start_state, start_seg_left, hit, roll_lead (frames before hit the roll was pressed; None)
for f in range(a.fights):
    sim.reset(ar); o = sim.obs(); hx = torch.zeros(n, 256); fin = torch.zeros(n, dtype=torch.bool)
    inw = torch.zeros(n, dtype=torch.bool); cur = [None] * n; t = 0
    FT = dict(steps=torch.zeros(n), dealt=torch.zeros(n), taken=torch.zeros(n), dmg_taken=torch.zeros(n), win=torch.zeros(n), bhp=torch.zeros(n))
    while not fin.all():
        with torch.no_grad(): l, hx = net.belief(o, hx); lg = net.heads(l)[0]
        if a.safe:
            okc = (sim.b_state == B_REC) | (sim.b_state == B_BROKEN) | ((sim.b_pos - sim.p_pos).norm(dim=1) > 6.0)
            bt = sim.cmap[ar] % 6   # (n, 54) button of each action under this env's control map
            bad = torch.zeros_like(lg, dtype=torch.bool)
            if "attack" in a.safe: bad |= (bt == 2) | (bt == 5)
            if "heal" in a.safe: bad |= (bt == 4)
            lg = lg.masked_fill(bad & ~okc[:, None], -1e9)
        act = lg.argmax(1)
        btn = sim.cmap[ar, act] % 6
        w = (sim.b_state == B_ATK) & (sim.b_seg == SEG_WIND)
        for i in (w & ~inw & ~fin).nonzero().squeeze(1).tolist():   # a new wind-up starts
            if cur[i] is not None: rows.append(cur[i])
            cur[i] = dict(fast=bool(fast[i]), boss=int(ids[i]), start=NAMES.get(int(sim.p_state[i]), "other"), wind=float(sim._mv("wind")[i]) / 30, hit=False, roll_t=None, t0=t)
        for i in ((btn == 1) & ~fin).nonzero().squeeze(1).tolist():
            if cur[i] is not None and cur[i]["roll_t"] is None and not cur[i]["hit"]: cur[i]["roll_t"] = t
        inw = w
        hp0 = sim.p_hp.clone(); o, r, d, info = sim.step(act); t += 1; al = (~fin).float()
        FT["steps"] += al; FT["dealt"] += (info["hit_dealt"] > 0).float() * al; FT["taken"] += (info["hit_taken"] > 0).float() * al
        FT["dmg_taken"] += (hp0 - sim.p_hp).clamp_min(0) * al; FT["win"] += (info["win"] & ~fin).float()
        for i in ((info["hit_taken"] > 0) & ~fin).nonzero().squeeze(1).tolist():
            if cur[i] is not None and not cur[i]["hit"]: cur[i]["hit"] = True; cur[i]["hit_t"] = t; cur[i]["hit_state"] = NAMES.get(int(sim.st0[i]), "other")
        fin |= d
    rows += [c for c in cur if c is not None]
    FT["bhp"] = (sim.b_hp.clamp_min(0) / sim.bp_hp).float()
    FIGHTS += [dict(fast=bool(fast[i]), boss=int(ids[i]), fight=f, **{k: round(float(v[i]), 3) for k, v in FT.items()}) for i in range(n)]
json.dump(dict(swings=rows, fights=FIGHTS), open(a.out, "w"))
import statistics as st_
for fl in (True, False):
    F_ = [x for x in FIGHTS if x["fast"] == fl]
    print("fast" if fl else "slow", {k: round(st_.mean(x[k] for x in F_), 3) for k in ("win", "steps", "dealt", "taken", "dmg_taken", "bhp")},
          "dmg/hit", round(sum(x["dmg_taken"] for x in F_) / max(1, sum(x["taken"] for x in F_)), 1))
def summ(sel):
    S = [r for r in rows if sel(r)]; N = len(S) or 1
    out = dict(swings=len(S), hit=round(sum(r["hit"] for r in S) / N, 3))
    for st in ("free", "attack", "roll", "heal"):
        Z = [r for r in S if r["start"] == st]; out[f"start_{st}"] = round(len(Z) / N, 3); out[f"hit|{st}"] = round(sum(r["hit"] for r in Z) / max(1, len(Z)), 3)
    H = [r for r in S if r["hit"]]
    out["hits_no_roll"] = round(sum(r["roll_t"] is None for r in H) / max(1, len(H)), 3)
    out["hits_rolled_late"] = round(sum(r["roll_t"] is not None for r in H) / max(1, len(H)), 3)
    out["hit_while"] = {k: round(sum(r.get("hit_state") == k for r in H) / max(1, len(H)), 3) for k in ("free", "attack", "roll", "heal", "stunned")}
    return out
print(json.dumps(dict(fast=summ(lambda r: r["fast"]), slow=summ(lambda r: not r["fast"])), indent=1))
