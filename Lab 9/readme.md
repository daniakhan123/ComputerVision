# CV Lab 09: Object Detection and Pose Estimation

This lab uses a webcam to run object detection (YOLO, SSD, RetinaNet) and pose estimation.

## Files

| File | Task | What it does |
|---|---|---|
| `task1_yolo_webcam.py` | Task 1 | Detects lab objects live from the webcam using YOLOv8. Shows boxes, labels, confidence and FPS. |
| `task2_3_benchmark.py` | Task 2 and 3 | Runs YOLOv3, SSD300 and RetinaNet on the same 100 webcam frames. Measures FPS, time per frame, model size and confidence. |
| `task5_pose_webcam.py` | Task 5 | Shows a live skeleton, elbow angles and joint coordinates using YOLOv8n-pose. |
| `benchmark_results.csv` | Task 3 | Saved results of the benchmark. |

## How to run

```
pip install -r requirements.txt
python task1_yolo_webcam.py
python task2_3_benchmark.py --source 0 --frames 100 --cpu
python task5_pose_webcam.py
```

Press `q` to close a window. In Task 1, press `s` to save a screenshot.

## Results (CPU only, 100 webcam frames)

| Model | FPS | ms per frame | Size (MB) | Parameters (M) | Average confidence | Average detections per frame |
|---|---|---|---|---|---|---|
| SSD300-VGG16 | 2.6 | 384.1 | 142.6 | 35.6 | 0.977 | 1.0 |
| YOLOv3 | 0.97 | 1027.8 | 207.9 | 103.8 | 0.67 | 2.0 |
| RetinaNet-R50 | 0.43 | 2340.9 | 136.1 | 34.0 | 0.575 | 4.12 |

Notes:
- The size of SSD and RetinaNet is estimated from the number of parameters (32-bit weights). The size of YOLOv3 is the weight file size.
- Small objects found (smaller than 32x32 pixels): 0 for all three models.

## Discussion (Task 4)

**Speed.** On the CPU, SSD300 was the fastest (2.6 FPS). YOLOv3 was next (0.97 FPS). RetinaNet was the slowest (0.43 FPS).

**Size and speed are not the same thing.** RetinaNet has the fewest parameters (34M), but it was the slowest. This is because it works on larger images and uses a heavy feature pyramid (FPN). YOLOv3 is the biggest model (103.8M parameters, 207.9 MB).

**Best for real-time detection:** SSD300. It uses a small 300x300 input and finds objects in one step. YOLOv3 is also built for real-time use, but it was slow on the CPU. It is normally much faster on a GPU.

**Best for small objects:** We could not test this. There were no small objects in our video (small object count was 0). By design, RetinaNet should be better, because its feature pyramid and focal loss help with small and hard objects. SSD300 uses a low resolution, so it can miss small objects.

**Best for limited systems (CPU only):** SSD300. RetinaNet at 0.43 FPS is too slow to use.

## Limitations

- Average confidence is not accuracy. SSD only found one object (a person) and was very sure about it (0.98). RetinaNet found more objects, but some were probably wrong (for example, handbag and baseball glove), so its average confidence was lower.
- To measure real accuracy, we need ground-truth labels and a metric such as mAP.
- The test used one webcam scene, mostly with one person, and ran on the CPU only.