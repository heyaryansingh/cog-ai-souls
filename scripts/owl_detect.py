"""Open-vocabulary detection (OWLv2, google/owlv2-base-patch16-ensemble) on game frames: boss, player, weapons.
usage: python scripts/owl_detect.py WEIGHTS_DIR IMG [IMG ...] -> IMG.owl.png with boxes + JSON to stdout"""
import sys, json, time
import torch
from PIL import Image, ImageDraw
from transformers import Owlv2Processor, Owlv2ForObjectDetection

torch.set_num_threads(2)
Q = ["a giant boss monster", "a small armored knight player character seen from behind", "a sword", "a large axe or hammer or staff", "a health bar"]
W = sys.argv[1]
proc = Owlv2Processor.from_pretrained(W); model = Owlv2ForObjectDetection.from_pretrained(W).eval()


def detect(img, thr=0.15):
    inp = proc(text=[Q], images=img, return_tensors="pt")
    with torch.no_grad(): out = model(**inp)
    s = max(img.size)
    res = proc.post_process_grounded_object_detection(out, threshold=thr, target_sizes=torch.tensor([[s, s]]))[0]
    best = {}
    for sc, lb, bx in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
        if lb not in best or sc > best[lb][0]: best[lb] = (sc, bx)
    return {Q[k]: dict(score=round(v[0], 3), box=[round(x) for x in v[1]]) for k, v in best.items()}


if __name__ == "__main__":
    for p in sys.argv[2:]:
        img = Image.open(p).convert("RGB"); t0 = time.time(); d = detect(img); dt = time.time() - t0
        dr = ImageDraw.Draw(img); col = ["red", "lime", "yellow", "orange", "cyan"]
        for q, v in d.items():
            c = col[Q.index(q)]; dr.rectangle(v["box"], outline=c, width=3); dr.text((v["box"][0] + 3, v["box"][1] + 3), f"{q[:18]} {v['score']:.2f}", fill=c)
        img.save(p.replace(".png", ".owl.png")); print(p, f"{dt:.1f}s", json.dumps(d))
