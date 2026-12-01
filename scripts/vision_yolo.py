"""H17a: fine-tune a fast detector (YOLOv8n, COCO-pretrained) on arena frames to find boss / player / boss weapon.
Labels come free from the engine (projected skeleton boxes + blade endpoints; scripts/vision_data.py). Split by seed
(train s1, val s2) so validation is on unseen fights.
usage: python scripts/vision_yolo.py WEIGHTS/yolov8n.pt data/vision/b6_s1 data/vision/b6_s2 [--epochs 30]"""
import json, os, sys, shutil
from ultralytics import YOLO

W, TR, VA = sys.argv[1:4]
EP = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 30
OUT = os.path.abspath("data/vision/yolo"); NAMES = ["boss", "player", "weapon"]


def yolo_box(b, W=320, H=180):
    x0, y0, x1, y1 = [float(v) for v in b]; x0, x1 = max(0, x0), min(W, x1); y0, y1 = max(0, y0), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2: return None
    return ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


def export(src, split):
    os.makedirs(f"{OUT}/images/{split}", exist_ok=True); os.makedirs(f"{OUT}/labels/{split}", exist_ok=True); n = 0
    for l in open(os.path.join(src, "labels.jsonl")):
        r = json.loads(l); img = os.path.join(src, r["img"])
        if not os.path.exists(img): continue
        name = os.path.basename(src) + "_" + r["img"]; lines = []
        for c, k in ((0, "boss_box"), (1, "player_box")):
            if r.get(k) and (b := yolo_box(r[k])): lines.append((c, b))
        wp = r.get("weapon")
        if wp and len(wp) == 2 and all(q is not None for q in wp):                  # blade endpoints -> box padded by 6 px
            (ax, ay), (bx, by) = wp
            if (b := yolo_box([min(ax, bx) - 6, min(ay, by) - 6, max(ax, bx) + 6, max(ay, by) + 6])): lines.append((2, b))
        shutil.copy(img, f"{OUT}/images/{split}/{name}")
        with open(f"{OUT}/labels/{split}/{name[:-4]}.txt", "w") as f:
            for c, b in lines: f.write(f"{c} " + " ".join(f"{v:.5f}" for v in b) + "\n")
        n += 1
    return n


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    print("train", export(TR, "train"), "val", export(VA, "val"))
    open(f"{OUT}/data.yaml", "w").write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n")
    m = YOLO(W)
    m.train(data=f"{OUT}/data.yaml", epochs=EP, imgsz=320, batch=32, workers=1, device="cpu", project=os.path.abspath("results/vision"),
            name="yolo_arena", exist_ok=True, plots=False, verbose=False)
    r = m.val(data=f"{OUT}/data.yaml", imgsz=320, device="cpu", plots=False)
    json.dump(dict(map50=float(r.box.map50), map=float(r.box.map), per_class_map50=[float(x) for x in r.box.ap50]),
              open("results/vision/yolo_arena.json", "w"), indent=1)
    print("mAP50", r.box.map50, "per class", list(zip(NAMES, r.box.ap50)))
