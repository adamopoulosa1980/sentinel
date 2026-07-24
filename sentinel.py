# sentinel.py
import cv2
import numpy as np
from gpiozero import Button, Servo
from time import sleep

# -------------------- CONFIG --------------------
# Camera & NIR settings
CAM_INDEX = 0           # camera index
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# YOLO model (change path if needed)
YOLO_MODEL_PATH = "yolov8n.pt"  # or yolov8n-seg.pt etc.
USE_TRACKING = True

# Servo & GPIO
SERVO_PIN = 18
TRIGGER_PIN = 23

# Zoom settings
zoom = 1.0
MIN_ZOOM = 1.0
MAX_ZOOM = 4.0
AUTO_ZOOM_STEP = 0.05

# Weights for multi-target scoring
CONF_WEIGHT = 0.5
AREA_WEIGHT = 0.3
DIST_WEIGHT = 0.2

# Dash line
DASH_LENGTH = 12

# ------------------------------------------------

# ------------------ HARDWARE -------------------
servo = Servo(SERVO_PIN)
trigger_input = Button(TRIGGER_PIN)
# ------------------------------------------------

# ------------------ LOAD YOLO ------------------
from ultralytics import YOLO
model = YOLO(YOLO_MODEL_PATH)
class_names = model.names
# ------------------------------------------------

# ----------------- CAMERA ----------------------
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
# ------------------------------------------------

# ---------------- HELPERS ---------------------

def apply_zoom(frame, zoom):
    """Apply digital zoom by cropping and resizing"""
    if zoom == 1.0:
        return frame
    h, w = frame.shape[:2]
    crop_w = int(w / zoom)
    crop_h = int(h / zoom)
    x = (w - crop_w) // 2
    y = (h - crop_h) // 2
    cropped = frame[y:y+crop_h, x:x+crop_w]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

def draw_dashed_line(img, start, end, color, thickness=1, dash_length=10):
    x1, y1 = start
    x2, y2 = end
    length = int(np.hypot(x2 - x1, y2 - y1))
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
    cx = w // 2
    cy = h // 2
    color = (0, 255, 255)
    draw_dashed_line(img, (cx, 0), (cx, h), color, 1, DASH_LENGTH)
    draw_dashed_line(img, (0, cy), (w, cy), color, 1, DASH_LENGTH)

def id_to_color(obj_id):
    np.random.seed(obj_id)
    return tuple(int(c) for c in np.random.randint(50, 255, size=3))

def box_center(x1, y1, x2, y2):
    return ((x1 + x2)//2, (y1 + y2)//2)

def normalized_distance(cx, cy, bx, by, w, h):
    max_dist = np.hypot(w, h)
    dist = np.hypot(cx - bx, cy - by)
    return 1.0 - (dist / max_dist)

def crosshair_inside_width(cx, x1, x2):
    return x1 <= cx <= x2

# ------------------------------------------------

# ---------------- MULTI-TARGET LOGIC -------------
def select_target(detections, frame_w, frame_h):
    cx, cy = frame_w // 2, frame_h // 2
    best = None
    best_score = -1
    for x1, y1, x2, y2, conf, cls, obj_id in detections:
        bx, by = box_center(x1, y1, x2, y2)
        area = (x2 - x1) * (y2 - y1)
        area_norm = min(area / (frame_w * frame_h), 1.0)
        dist_norm = normalized_distance(cx, cy, bx, by, frame_w, frame_h)
        score = CONF_WEIGHT*conf + AREA_WEIGHT*area_norm + DIST_WEIGHT*dist_norm
        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2, conf, cls, obj_id)
    return best

def auto_zoom_from_target(target, zoom):
    if target is not None:
        zoom = min(MAX_ZOOM, zoom + AUTO_ZOOM_STEP)
    else:
        zoom = max(MIN_ZOOM, zoom - AUTO_ZOOM_STEP/2)
    return zoom

def draw_all_boxes(frame, detections, class_names, active_target):
    for det in detections:
        x1, y1, x2, y2, conf, cls, obj_id = det
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        color = id_to_color(obj_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {obj_id} | {class_names[cls]} | {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0),1)
    if active_target:
        x1, y1, x2, y2, *_ = active_target
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 3)
        cv2.putText(frame, "TARGET", (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

def update_servo(cx, active_target):
    if active_target is None:
        servo.value = 0
        return
    x1, y1, x2, y2, *_ = active_target
    if trigger_input.is_pressed and crosshair_inside_width(cx, x1, x2):
        servo.value = 0.5
    else:
        servo.value = 0

# ----------------- MAIN LOOP ---------------------
print("Sentinel started. Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------- NIR support ----------
    if len(frame.shape) == 2 or frame.shape[2] == 1:
        frame = cv2.merge([frame, frame, frame])
    # -------------------------------

    h, w = frame.shape[:2]
    cx = w // 2
    cy = h // 2

    frame = apply_zoom(frame, zoom)

    # YOLO inference with tracking
    if USE_TRACKING:
        results = model.track(frame, persist=True)
    else:
        results = model(frame)

    # Parse results
    detections = []
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()
        ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else np.arange(len(boxes))
        for box, conf, cls, obj_id in zip(boxes, confs, clss, ids):
            detections.append((box[0], box[1], box[2], box[3], conf, int(cls), int(obj_id)))

    active_target = select_target(detections, w, h)
    zoom = auto_zoom_from_target(active_target, zoom)

    draw_all_boxes(frame, detections, class_names, active_target)
    draw_center_cross(frame)
    update_servo(cx, active_target)

    cv2.putText(frame, f"Zoom: {zoom:.2f}x", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)

    cv2.imshow("Sentinel YOLO View", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
servo.value = 0
print("Sentinel stopped.")
