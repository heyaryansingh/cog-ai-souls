"""H23: the agent perceives the boss from pixels (LP_VISION=YOLO_WEIGHTS,THREAT_NET).

Every 0.1 s step the arena renders a 320x180 frame; the fine-tuned detector (H17a) finds the boss and player boxes and
the pose network (H17c: 3 frames 0.2 s apart, full frame + boss crop + box geometry) reads the boss's move, how far into
it the boss is, the distance and my bearing in the boss's frame. The planner and its world model then run on these
estimates instead of the engine's state: the move name and clock, the distance (the lock-on gives the direction, as in
the game) and the boss's facing. Errors and delays of perception are kept, like a human's.
"""
from __future__ import annotations

import os, sys, tempfile
from collections import deque
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from vision_threat2 import Net, MOVES, geom, crop      # noqa: E402


def dist_feats(b, p):
    """Box geometry -> features for the distance regressor (fit on engine labels: MAE 0.26 m on unseen fights)."""
    bx0, by0, bx1, by1 = b; px0, py0, px1, py1 = p
    X = np.array([by1 / 180, (by1 - by0) / 180, (bx1 - bx0) / 320, py1 / 180, (py1 - py0) / 180, (by1 - py1) / 180,
                  ((bx0 + bx1) - (px0 + px1)) / 640])
    F = [1.0] + list(X) + [X[i] * X[j] for i in range(len(X)) for j in range(i, len(X))] + [1 / (X[1] + 0.05), 1 / (X[4] + 0.05)]
    return np.array(F)


class VisionMind:
    def __init__(self, yolo_path, net_path):
        from ultralytics import YOLO
        self.det = YOLO(yolo_path); self.net = Net(); self.net.load_state_dict(torch.load(net_path)); self.net.eval()
        self.tmp = os.path.join(tempfile.mkdtemp(), "f.png"); self.reset()
        wp = os.path.join(os.path.dirname(net_path), "dist_geom_w.npy")
        self.dw = np.load(wp) if os.path.exists(wp) else None

    def reset(self):
        self.hist = deque(maxlen=5); self.p = None

    def capture(self, g):
        g.shot(self.tmp, 320, 180)
        img = Image.open(self.tmp).convert("RGB"); gray = img.convert("L")
        r = self.det.predict(img, imgsz=320, verbose=False, device="cpu")[0]
        best = {}
        for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if int(c) not in best or s > best[int(c)][1]: best[int(c)] = (b, s)
        bb = best.get(0, (None, 0))[0]; pb = best.get(1, (None, 0))[0]
        self.hist.append((np.asarray(gray.resize((160, 90)), np.uint8), crop(gray, bb), geom(bb) + geom(pb)))
        if len(self.hist) < 5: self.p = None; return
        seq = [self.hist[0], self.hist[2], self.hist[4]]
        f = torch.from_numpy(np.stack([s[0] for s in seq]))[None]; c = torch.from_numpy(np.stack([s[1] for s in seq]))[None]
        gg = torch.tensor([sum((s[2] for s in seq), [])], dtype=torch.float32)
        with torch.no_grad():
            lm, lr, lt = self.net(f, c, gg)
        lr = lr[0].numpy()
        self.p = dict(move=MOVES[int(lm[0].argmax())], clock=float(np.clip(lr[0], 0, 1) * 3), d=float(np.clip(lr[1], 0.02, 1) * 12),
                      side=float(np.arctan2(lr[2], lr[3])), threat=float(torch.sigmoid(lt[0])), seen=bb is not None)
        if self.dw is not None and bb is not None and pb is not None:     # distance from box geometry (more exact)
            self.p["d"] = float(np.clip(dist_feats(bb, pb) @ self.dw, 0.3, 14.0))
