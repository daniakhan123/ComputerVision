"""Task 2 + 3: YOLOv3 vs SSD vs RetinaNet on the SAME input; records FPS, confidence, size, ms/frame.
Run:  python task2_3_benchmark.py --source 0 --frames 100 --show      (webcam)
      python task2_3_benchmark.py --source video.mp4 --frames 200
      python task2_3_benchmark.py --source image.jpg --frames 30
Add --cpu to force CPU-only (for the resource-limited comparison).
"""
import argparse, os, time, csv, cv2, numpy as np, torch, torchvision
from torchvision.models.detection import (ssd300_vgg16, SSD300_VGG16_Weights,
                                          retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights)
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="0")
ap.add_argument("--frames", type=int, default=100)
ap.add_argument("--conf", type=float, default=0.4)
ap.add_argument("--show", action="store_true")
ap.add_argument("--cpu", action="store_true")
args = ap.parse_args()
dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
print("Device:", dev)

# ---------- common wrapper: predict(bgr) -> list of (label, conf, (x1,y1,x2,y2)) ----------
class YoloV3:
    name = "YOLOv3"
    def __init__(self):
        self.m = YOLO("yolov3u.pt"); self.names = self.m.names
        self.size_mb = os.path.getsize("yolov3u.pt") / 1e6 if os.path.exists("yolov3u.pt") else float("nan")
        self.params = sum(p.numel() for p in self.m.model.parameters()) / 1e6
    def predict(self, bgr):
        r = self.m(bgr, conf=args.conf, device=dev, verbose=False)[0]
        return [(self.names[int(c)], float(s), tuple(map(int, b)))
                for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]

class TV:
    def __init__(self, name, model, cats):
        self.name = name; self.cats = cats
        self.m = model.to(dev).eval()
        self.params = sum(p.numel() for p in self.m.parameters()) / 1e6
        self.size_mb = self.params * 4          # float32 weights
    @torch.no_grad()
    def predict(self, bgr):
        t = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(dev)
        o = self.m([t])[0]
        return [(self.cats[int(l)], float(s), tuple(map(int, b)))
                for b, s, l in zip(o["boxes"].cpu(), o["scores"].cpu(), o["labels"].cpu()) if s >= args.conf]

w1, w2 = SSD300_VGG16_Weights.DEFAULT, RetinaNet_ResNet50_FPN_Weights.DEFAULT
models = [YoloV3(),
          TV("SSD300-VGG16", ssd300_vgg16(weights=w1), w1.meta["categories"]),
          TV("RetinaNet-R50", retinanet_resnet50_fpn(weights=w2), w2.meta["categories"])]

# ---------- frame source ----------
is_img = args.source.lower().endswith((".jpg", ".jpeg", ".png"))
if is_img:
    img = cv2.imread(args.source); get = lambda: img.copy()
else:
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    def get():
        ok, f = cap.read(); return f if ok else None

# grab the SAME frames for every model (fair comparison)
frames = []
while len(frames) < args.frames:
    f = get()
    if f is None: break
    frames.append(f)
print(f"{len(frames)} frames loaded")

rows = []
for m in models:
    m.predict(frames[0])                                  # warm-up
    times, confs, counts, small = [], [], [], 0
    per_cls = {}
    for f in frames:
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); dets = m.predict(f)
        if dev == "cuda": torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        counts.append(len(dets))
        for lab, s, (x1, y1, x2, y2) in dets:
            confs.append(s); per_cls.setdefault(lab, []).append(s)
            if (x2 - x1) * (y2 - y1) < 32 * 32: small += 1     # COCO "small object" definition
        if args.show:
            v = f.copy()
            for lab, s, (x1, y1, x2, y2) in dets:
                cv2.rectangle(v, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(v, f"{lab} {s:.2f}", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            cv2.imshow(m.name, v)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
    ms = np.mean(times) * 1000
    rows.append(dict(model=m.name, fps=round(1000 / ms, 2), ms_per_frame=round(ms, 1),
                     size_mb=round(m.size_mb, 1), params_M=round(m.params, 1),
                     avg_conf=round(float(np.mean(confs)) if confs else 0, 3),
                     avg_dets=round(float(np.mean(counts)), 2), small_objs=small))
    print(f"\n[{m.name}] per-class mean confidence:",
          {k: round(float(np.mean(v)), 2) for k, v in sorted(per_cls.items(), key=lambda x: -len(x[1]))[:8]})
cv2.destroyAllWindows()

print("\n" + "-" * 92)
print(f"{'Model':<16}{'FPS':>8}{'ms/frame':>10}{'Size MB':>10}{'Params M':>10}{'AvgConf':>9}{'AvgDets':>9}{'Small':>7}")
for r in rows:
    print(f"{r['model']:<16}{r['fps']:>8}{r['ms_per_frame']:>10}{r['size_mb']:>10}{r['params_M']:>10}"
          f"{r['avg_conf']:>9}{r['avg_dets']:>9}{r['small_objs']:>7}")
with open("benchmark_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("\nSaved benchmark_results.csv")
