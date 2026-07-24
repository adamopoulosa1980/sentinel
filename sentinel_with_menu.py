# sentinel.py
import cv2
import numpy as np
from gpiozero import Button, Servo, RotaryEncoder
from time import sleep
import threading

# -------------------- CONFIG --------------------
# Camera & NIR settings
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# YOLO model
YOLO_MODEL_PATH = "yolov8n.pt"
USE_TRACKING = True

# Servo & GPIO
SERVO_PIN = 18
TRIGGER_PIN = 23

# Rotary Encoder Pins
ENCODER_CLK_PIN = 17  # CLK pin
ENCODER_DT_PIN = 27   # DT pin
ENCODER_SW_PIN = 22   # SW (button) pin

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

# Menu settings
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

# Settings state
auto_zoom_enabled = False
manual_zoom_value = 1.0
tracking_enabled = True

# ------------------------------------------------

# ------------------ HARDWARE -------------------
#servo = Servo(SERVO_PIN)
#trigger_input = Button(TRIGGER_PIN)

# Setup rotary encoder
#encoder = RotaryEncoder(ENCODER_CLK_PIN, ENCODER_DT_PIN, wrap=False, max_steps=100)
#encoder_button = Button(ENCODER_SW_PIN)

encoder_position = 0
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

# ---------------- ENCODER HANDLERS -------------

def on_encoder_change():
    global encoder_position, menu_selected, zoom, CONF_WEIGHT, AREA_WEIGHT, DIST_WEIGHT, manual_zoom_value
    
    new_pos = encoder.steps
    delta = new_pos - encoder_position
    encoder_position = new_pos
    
    if menu_visible:
        # Navigate menu
        menu_selected = (menu_selected + delta) % len(menu_items)
    else:
        # Quick zoom control when menu is hidden
        zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom + delta * 0.1))

def on_encoder_button():
    global menu_visible, menu_selected, auto_zoom_enabled, tracking_enabled
    
    if not menu_visible:
        menu_visible = True
        return
    
    # Handle menu selection
    selected_item = menu_items[menu_selected]
    
    if selected_item == "Exit Menu":
        menu_visible = False
    elif selected_item == "Auto Zoom":
        auto_zoom_enabled = not auto_zoom_enabled
    elif selected_item == "Tracking ON/OFF":
        tracking_enabled = not tracking_enabled

# Setup encoder callbacks
#encoder.when_rotated = on_encoder_change
#encoder_button.when_pressed = on_encoder_button

# ------------------------------------------------

# ---------------- HELPERS ----------------------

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

# ---------------- MENU DRAWING ------------------

def draw_menu(frame):
    """Draw on-screen menu overlay"""
    if not menu_visible:
        return
    
    h, w = frame.shape[:2]
    
    # Semi-transparent background
    overlay = frame.copy()
    menu_x = w // 4
    menu_y = h // 6
    menu_w = w // 2
    menu_h = len(menu_items) * 45 + 60
    
    cv2.rectangle(overlay, (menu_x, menu_y), (menu_x + menu_w, menu_y + menu_h), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    # Menu border
    cv2.rectangle(frame, (menu_x, menu_y), (menu_x + menu_w, menu_y + menu_h), (0, 255, 255), 2)
    
    # Title
    cv2.putText(frame, "SENTINEL MENU", (menu_x + 20, menu_y + 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # Menu items
    y_offset = menu_y + 70
    for i, item in enumerate(menu_items):
        is_selected = (i == menu_selected)
        
        # Get value display
        value_str = ""
        if item == "Auto Zoom":
            value_str = f"[{'ON' if auto_zoom_enabled else 'OFF'}]"
        elif item == "Zoom Level":
            value_str = f"[{zoom:.2f}x]"
        elif item == "Confidence Weight":
            value_str = f"[{CONF_WEIGHT:.2f}]"
        elif item == "Area Weight":
            value_str = f"[{AREA_WEIGHT:.2f}]"
        elif item == "Distance Weight":
            value_str = f"[{DIST_WEIGHT:.2f}]"
        elif item == "Tracking ON/OFF":
            value_str = f"[{'ON' if tracking_enabled else 'OFF'}]"
        
        # Selection indicator
        if is_selected:
            cv2.rectangle(frame, (menu_x + 10, y_offset - 25), 
                         (menu_x + menu_w - 10, y_offset + 5), (0, 200, 0), 2)
            color = (0, 255, 0)
        else:
            color = (200, 200, 200)
        
        # Item text
        full_text = f"{item} {value_str}"
        cv2.putText(frame, full_text, (menu_x + 25, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        y_offset += 45
    
    # Instructions
    cv2.putText(frame, "Rotate: Navigate | Press: Select", 
               (menu_x + 20, menu_y + menu_h - 15), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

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
    if not auto_zoom_enabled:
        return zoom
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
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))  # ← ADD THIS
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

# ------------------------------------------------

# ----------------- STATUS BAR -------------------

def draw_status_bar(frame):
    """Draw status information at the bottom"""
    h, w = frame.shape[:2]
    
    # Status bar background
    cv2.rectangle(frame, (0, h-40), (w, h), (30, 30, 30), -1)
    
    # Status items
    status_text = f"Zoom: {zoom:.2f}x | Auto: {'ON' if auto_zoom_enabled else 'OFF'} | Track: {'ON' if tracking_enabled else 'OFF'}"
    cv2.putText(frame, status_text, (10, h-12), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Menu hint
    if not menu_visible:
        cv2.putText(frame, "Press encoder to open menu", (w-300, h-12), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

# ------------------------------------------------

# ----------------- MAIN LOOP ---------------------

print("Sentinel started with rotary encoder menu.")
print(f"Encoder pins: CLK={ENCODER_CLK_PIN}, DT={ENCODER_DT_PIN}, SW={ENCODER_SW_PIN}")
print("Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # NIR support
    if len(frame.shape) == 2 or frame.shape[2] == 1:
        frame = cv2.merge([frame, frame, frame])

    h, w = frame.shape[:2]
    cx = w // 2
    cy = h // 2

    frame = apply_zoom(frame, zoom)

    # YOLO inference
    if tracking_enabled:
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
    #update_servo(cx, active_target)
    draw_status_bar(frame)
    draw_menu(frame)

    cv2.imshow("Sentinel YOLO View", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
servo.value = 0
print("Sentinel stopped.")