"""Task 5: Real-time pose estimation from webcam (YOLOv8-pose) + skeleton + elbow angles + live coordinates.
Run: python task5_pose_webcam.py     ('q' to quit)
"""
import time, cv2, numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")
# COCO keypoint indices
SK = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),
      (0,1),(0,2),(1,3),(2,4)]
NAMES = ["nose","l_eye","r_eye","l_ear","r_ear","l_sho","r_sho","l_elb","r_elb","l_wri","r_wri",
         "l_hip","r_hip","l_knee","r_knee","l_ank","r_ank"]

def angle(a, b, c):
    """Angle at joint b (degrees) between segments b->a and b->c."""
    ba, bc = a - b, c - b
    cosv = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1, 1)))

cap = cv2.VideoCapture(0)
prev = time.time()
while True:
    ok, frame = cap.read()
    if not ok: break
    r = model(frame, verbose=False)[0]
    if r.keypoints is not None and len(r.keypoints.xy):
        for kp, cf in zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()):
            for i, j in SK:                                    # skeleton lines
                if cf[i] > .5 and cf[j] > .5:
                    cv2.line(frame, tuple(kp[i].astype(int)), tuple(kp[j].astype(int)), (0, 255, 255), 2)
            for k, (x, y) in enumerate(kp):                    # joints
                if cf[k] > .5: cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
            for sh, el, wr in [(5, 7, 9), (6, 8, 10)]:         # elbow angles (left, right)
                if min(cf[sh], cf[el], cf[wr]) > .5:
                    ang = angle(kp[sh], kp[el], kp[wr])
                    cv2.putText(frame, f"{ang:.0f}", (int(kp[el][0]) + 8, int(kp[el][1])),
                                cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
            # real-time coordinates panel (first person)
            for n, idx in enumerate([0, 5, 6, 7, 8, 9, 10]):
                cv2.putText(frame, f"{NAMES[idx]}: ({kp[idx][0]:.0f},{kp[idx][1]:.0f})", (10, 60 + 20 * n),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1)
            break
    now = time.time(); cv2.putText(frame, f"FPS {1/(now-prev):.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (0,255,0), 2); prev = now
    cv2.imshow("Pose Estimation", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
cap.release(); cv2.destroyAllWindows()
