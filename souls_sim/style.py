"""Style prior from real Elden Ring players (footage, arena3d/policy_prior.FootagePrior): log pi_ref(kind | context),
context = distance band (close < 3.5 m, far > 8 m) x boss phase (moving / winding up / striking or recovering).
Used as a piKL-style training signal: reward += lam * (log pi_ref(kind) - E_ref[log pi_ref]), on free frames only."""
import pickle, math
import numpy as np
import torch
from souls_sim.sim import NB, IDLE, GUARD, B_ATK, SEG_HOLD

KINDS = ["idle", "fwd", "back", "lateral", "roll", "attack", "guard", "heal"]


def kind_index(act):
    d, b = act // NB, act % NB
    mv = torch.where(d == 0, 0, torch.where(d == 1, 1, torch.where(d == 5, 2, 3)))
    return torch.where(b == 1, 4, torch.where((b == 2) | (b == 5), 5, torch.where(b == 3, 6, torch.where(b == 4, 7, mv))))


class FootageStyle:
    def __init__(s, path="data/footage_prior.pkl", floor=0.02, device="cpu"):
        import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        P = pickle.load(open(path, "rb")); T = np.zeros((3, 3, 8))
        for db in range(3):
            for bs in range(3):
                p = np.maximum(P.probs((db, bs)), floor); p = p / p.sum(); lp = np.log(p)
                T[db, bs] = lp - (p * lp).sum()          # centred: zero on average under the human's own play
        s.T = torch.tensor(T, dtype=torch.float32, device=device)

    def bonus(s, sim, act):
        dist = (sim.b_pos - sim.p_pos).norm(dim=1)
        db = torch.where(dist < 3.5, 0, torch.where(dist > 8.0, 2, 1))
        bs = torch.where(sim.b_state != B_ATK, 0, torch.where(sim.b_seg <= SEG_HOLD, 1, 2))
        free = (sim.p_state == IDLE) | (sim.p_state == GUARD)
        return s.T[db, bs, kind_index(act)] * free.float()
