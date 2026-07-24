import cv2
import numpy as np
from time import sleep
from collections import deque

# -------------------- CONFIG --------------------
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

YOLO_MODEL_PATH = "yolov8n.pt"
USE_TRACKING = True

# Zoom settings
zoom = 1.0
MIN_ZOOM = 1.0
MAX_ZOOM = 2.0
AUTO_ZOOM_STEP = 0.5

# Weights
CONF_WEIGHT = 0.5
AREA_WEIGHT = 0.3
DIST_WEIGHT = 0.2
CROSSHAIR_BONUS = 0.3

# Filters
MIN_CONF = 0.4
MIN_AREA_RATIO = 0.01
ALLOWED_CLASS = "person"

# Target lock
TARGET_HOLD_FRAMES = 15
target_lock_id = None
target_lock_box = None
target_lock_age = 0
last_target_center = None

# Confidence history
CONF_HISTORY_LEN = 20
confidence_history = deque(maxlen=CONF_HISTORY_LEN)

# Menu
menu_visible = False
menu_selected = 0
menu_items = [
    "Auto Zoom",
    "Zoom Level",
    "Confidence Weight",
    "Area Weight",
    "Distance Weight",
    "Tracking ON/OFF",
    "Exit Menu"
]

auto_zoom_enabled = True
tracking_enabled = True

DASH_LENGTH = 12
# ------------------------------------------------

# ------------------ LOAD YOLO -------------------
from ultralytics import YOLO
model = YOLO(YOLO_MODEL_PATH)
class_names = model.names
# ------------------------------------------------

# ----------------- CAMERA -----------------------
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
# ------------------------------------------------

# ---------------- HELPER FUNCTIONS --------------

def apply_zoom(frame, zoom):
    if zoom == 1.0:
        return frame
    h, w = frame.shape[:2]
    crop_w = int(w / zoom)
    crop_h = int(h / zoom)
    x = (w - crop_w) // 2
    y = (h - crop_h) // 2
    cropped = frame[y:y+crop_h, x:x+crop_w]
    return cv2.resize(cropped, (w, h))

def draw_dashed_line(img, start, end, color, thickness=1, dash_length=10):
    x1, y1 = start
    x2, y2 = end
    length = int(np.hypot(x2 - x1, y2 - y1))
    if length == 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    for i in range(0, length, dash_length * 2):
        sx = int(x1 + dx * i)
        sy = int(y1 + dy * i)
        ex = int(x1 + dx * (i + dash_length))
        ey = int(y1 + dy * (i + dash_length))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness)

def draw_center_cross(img):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    draw_dashed_line(img, (cx, 0), (cx, h), (0, 255, 255), 1, DASH_LENGTH)
    draw_dashed_line(img, (0, cy), (w, cy), (0, 255, 255), 1, DASH_LENGTH)

def id_to_color(obj_id):
    np.random.seed(obj_id)
    return tuple(int(c) for c in np.random.randint(50, 255, 3))

def box_center(x1, y1, x2, y2):
    return ((x1 + x2)//2, (y1 + y2)//2)

def normalized_distance(cx, cy, bx, by, w, h):
    return 1.0 - (np.hypot(cx - bx, cy - by) / np.hypot(w, h))

# ------------------------------------------------

# ---------------- TARGET SELECTION --------------

def select_target_locked(detections, frame_w, frame_h):
    global target_lock_id, target_lock_box, target_lock_age
    global last_target_center, confidence_history

    cx, cy = frame_w // 2, frame_h // 2
    best = None
    best_score = -1

    for x1, y1, x2, y2, conf, cls, obj_id in detections:
        bx, by = box_center(x1, y1, x2, y2)
        area = (x2 - x1) * (y2 - y1)
        area_norm = min(area / (frame_w * frame_h), 1.0)
        dist_norm = normalized_distance(cx, cy, bx, by, frame_w, frame_h)

        score = (
            CONF_WEIGHT * conf +
            AREA_WEIGHT * area_norm +
            DIST_WEIGHT * dist_norm
        )

        # Crosshair priority
        if x1 <= cx <= x2:
            score += CROSSHAIR_BONUS

        # Reacquisition bias
        if last_target_center:
            dist = np.hypot(bx - last_target_center[0], by - last_target_center[1])
            score += max(0.0, 1.0 - dist / frame_w)

        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2, conf, cls, obj_id)

    if best:
        target_lock_id = best[6]
        target_lock_box = best
        target_lock_age = 0
        last_target_center = box_center(*best[:4])
        confidence_history.append(best[4])
        return best

    if target_lock_box and target_lock_age < TARGET_HOLD_FRAMES:
        target_lock_age += 1
        return target_lock_box

    # Fully lost
    target_lock_id = None
    target_lock_box = None
    last_target_center = None
    confidence_history.clear()
    return None

def auto_zoom_from_target(target, zoom):
    if not auto_zoom_enabled:
        return zoom
    if target:
        return min(MAX_ZOOM, zoom + AUTO_ZOOM_STEP)
    return max(MIN_ZOOM, zoom - AUTO_ZOOM_STEP / 2)

# ------------------------------------------------

# ---------------- DRAWING -----------------------

def draw_all_boxes(frame, detections, active_target):
    for x1, y1, x2, y2, conf, cls, obj_id in detections:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        color = id_to_color(obj_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {obj_id} {class_names[cls]} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if active_target:
        x1, y1, x2, y2, *_ = active_target
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

        avg_conf = np.mean(confidence_history) if confidence_history else 0
        strength = "STRONG" if avg_conf > 0.7 else "WEAK"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(frame, f"TARGET {strength}", (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

def draw_status_bar(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h-40), (w, h), (30, 30, 30), -1)
    status = f"Zoom {zoom:.2f}x | Auto {'ON' if auto_zoom_enabled else 'OFF'} | Track {'ON' if tracking_enabled else 'OFF'}"
    lock = f"LOCK {'YES' if target_lock_id is not None else 'NO'}"
    cv2.putText(frame, status, (10, h-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, lock, (w-150, h-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

# ------------------------------------------------

# ---------------- MAIN LOOP ---------------------

print("Sentinel started (BoT-SORT + Optimizations 2–5)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    frame = apply_zoom(frame, zoom)

    if tracking_enabled:
        results = model.track(frame, persist=True, tracker="botsort.yaml")
    else:
        results = model(frame)

    detections = []
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()
        ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else np.arange(len(boxes))

        for box, conf, cls, obj_id in zip(boxes, confs, clss, ids):
            if conf < MIN_CONF:
                continue
            if class_names[int(cls)] != ALLOWED_CLASS:
                continue

            area = (box[2] - box[0]) * (box[3] - box[1])
            if area / (w * h) < MIN_AREA_RATIO:
                continue

            detections.append((box[0], box[1], box[2], box[3], conf, int(cls), int(obj_id)))

    active_target = select_target_locked(detections, w, h)

    if target_lock_age < TARGET_HOLD_FRAMES:
        zoom = auto_zoom_from_target(active_target, zoom)

    draw_all_boxes(frame, detections, active_target)
    draw_center_cross(frame)
    draw_status_bar(frame)

    cv2.imshow("Sentinel", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("Sentinel stopped.")
