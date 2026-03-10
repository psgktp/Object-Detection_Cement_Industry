import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import os
import time

# -------------------------------------------------
# PATHS & CONSTANTS
# -------------------------------------------------
MODEL_PATH = "/home/kpr/yolo_env/best.pt"
RESULT_DIR = "./results"

REFERENCE_LENGTH_MM = 100.0
DETECTION_INTERVAL = 2

os.makedirs(RESULT_DIR, exist_ok=True)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names

# -------------------------------------------------
# WEBCAM
# -------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    raise RuntimeError("Webcam not accessible")

WINDOW_NAME = "YOLOv8 Shape Measurement System"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

# -------------------------------------------------
# SCROLLBAR
# -------------------------------------------------
SCROLLBAR_NAME = "Scroll"
scroll_offset = 0

def on_scroll(val):
    global scroll_offset
    scroll_offset = val

cv2.createTrackbar(SCROLLBAR_NAME, WINDOW_NAME, 0, 1, on_scroll)

# -------------------------------------------------
# ROI
# -------------------------------------------------
ROI_X, ROI_Y = 100, 80
ROI_W, ROI_H = 400, 300

# -------------------------------------------------
# RESULT FILE
# -------------------------------------------------
run_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
result_file = os.path.join(RESULT_DIR, f"result_{run_time}.txt")

with open(result_file, "w") as f:
    f.write(f"Run Started: {run_time}\n")
    f.write(f"Detection Interval: {DETECTION_INTERVAL} seconds\n")
    f.write(f"Reference Length: {REFERENCE_LENGTH_MM} mm\n\n")

# -------------------------------------------------
# STATE
# -------------------------------------------------
pixel_to_mm = None
last_detection_time = 0
cached_detections = []
cached_class_counter = {}

# -------------------------------------------------
# MAIN LOOP
# -------------------------------------------------
while True:

    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    current_time = time.time()

    # ROI
    cv2.rectangle(
        frame,
        (ROI_X, ROI_Y),
        (ROI_X + ROI_W, ROI_Y + ROI_H),
        (255, 0, 0), 2
    )

    # -------------------------------------------------
    # YOLO RUN EVERY 45 SECONDS
    # -------------------------------------------------
    if current_time - last_detection_time >= DETECTION_INTERVAL:

        results = model(frame, conf=0.1, verbose=False)[0]

        detections = []
        class_counter = {name: 0 for name in CLASS_NAMES.values()}
        reference_px_length = 0

        if results.masks is not None:
            masks = results.masks.data.cpu().numpy()
            boxes = results.boxes.xyxy.cpu().numpy()
            clss  = results.boxes.cls.cpu().numpy()

            for mask, box, cls_id in zip(masks, boxes, clss):

                x1, y1, x2, y2 = box.astype(int)
                if not (x1 >= ROI_X and y1 >= ROI_Y and
                        x2 <= ROI_X + ROI_W and
                        y2 <= ROI_Y + ROI_H):
                    continue

                mask = (mask * 255).astype(np.uint8)
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if not contours:
                    continue

                cnt = max(contours, key=cv2.contourArea)
                rect = cv2.minAreaRect(cnt)
                (_, _), (w_px, h_px), _ = rect

                length_px = max(w_px, h_px)
                breadth_px = min(w_px, h_px)
                area_px = cv2.contourArea(cnt)

                if length_px > reference_px_length:
                    reference_px_length = length_px

                shape_name = CLASS_NAMES[int(cls_id)]
                class_counter[shape_name] += 1

                detections.append({
                    "shape": shape_name,
                    "rect": rect,
                    "x1": x1,
                    "y1": y1,
                    "length_px": length_px,
                    "breadth_px": breadth_px,
                    "area_px": area_px
                })

        if pixel_to_mm is None and reference_px_length > 0:
            pixel_to_mm = REFERENCE_LENGTH_MM / reference_px_length

        for d in detections:
            if pixel_to_mm:
                length_mm  = d["length_px"]  * pixel_to_mm
                breadth_mm = d["breadth_px"] * pixel_to_mm
                area_mm2   = d["area_px"] * (pixel_to_mm ** 2)

                d["length"]  = length_mm / 10.0
                d["breadth"] = breadth_mm / 10.0
                d["area"]    = area_mm2 / 100.0
            else:
                d["length"] = d["breadth"] = d["area"] = 0

        id_map = {}
        for d in detections:
            id_map[d["shape"]] = id_map.get(d["shape"], 0) + 1
            d["tag"] = f"{d['shape']}.{id_map[d['shape']]}"

        with open(result_file, "a") as f:
            f.write(f"\nDetection Time: {datetime.now()}\n")
            f.write(f"Total Boxes: {len(detections)}\n")
            for d in detections:
                f.write(
                    f"{d['tag']} | "
                    f"L:{d['length']:.2f} cm "
                    f"W:{d['breadth']:.2f} cm "
                    f"A:{d['area']:.2f} cm2\n"
                )

        cached_detections = detections
        cached_class_counter = class_counter
        last_detection_time = current_time

        cv2.setTrackbarMax(
            SCROLLBAR_NAME,
            WINDOW_NAME,
            max(0, len(cached_detections) - 1)
        )

    # -------------------------------------------------
    # DRAW DETECTIONS
    # -------------------------------------------------
    for d in cached_detections:
        box_pts = cv2.boxPoints(d["rect"])
        box_pts = np.intp(box_pts)
        cv2.drawContours(frame, [box_pts], 0, (0, 255, 0), 2)
        cv2.putText(frame, d["tag"],
                    (d["x1"], max(d["y1"] - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # -------------------------------------------------
    # SIDE PANEL (SCROLLABLE)
    # -------------------------------------------------
    panel = np.ones((H, 360, 3), dtype=np.uint8) * 255

    cv2.putText(panel, f"Total Boxes: {len(cached_detections)}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    remaining = max(0, int(DETECTION_INTERVAL - (current_time - last_detection_time)))
    cv2.putText(panel, f"Next Detection: {remaining}s", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)

    VISIBLE_HEIGHT = H - 120
    LINE_HEIGHT = 80
    max_items = max(1, VISIBLE_HEIGHT // LINE_HEIGHT)

    start_idx = scroll_offset
    end_idx = start_idx + max_items

    y = 100
    for d in cached_detections[start_idx:end_idx]:
        cv2.putText(panel, d["tag"], (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        y += 20
        cv2.putText(panel, f"L: {d['length']:.2f} cm", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 18
        cv2.putText(panel, f"W: {d['breadth']:.2f} cm", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 18
        cv2.putText(panel, f"A: {d['area']:.2f} cm2", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 30

    output = cv2.hconcat([frame, panel])
    cv2.imshow(WINDOW_NAME, output)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
