"""Task 1: YOLO (v8) live webcam detection of lab assets.
Run:  python task1_yolo_webcam.py            (pretrained COCO model)
      python task1_yolo_webcam.py --weights best.pt   (your custom lab-assets model)
Press 'q' to quit, 's' to save a screenshot.
"""
import argparse, time, cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="yolov8n.pt")
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--conf", type=float, default=0.35)
args = ap.parse_args()

model = YOLO(args.weights)
cap = cv2.VideoCapture(args.cam)
if not cap.isOpened():
    raise SystemExit("Webcam open nahi hua - --cam index change karo")

prev, shot = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model(frame, conf=args.conf, verbose=False)[0]
    out = res.plot()                       # boxes + class label + confidence
    now = time.time(); fps = 1 / (now - prev); prev = now
    cv2.putText(out, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Lab Assets - YOLO", out)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("s"):
        cv2.imwrite(f"lab_assets_{shot}.jpg", out); shot += 1
cap.release(); cv2.destroyAllWindows()
