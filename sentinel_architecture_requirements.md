# Sentinel.py Architecture and Functional Requirements

## 1. Overview
The `sentinel.py` Python script is designed to run on a Raspberry Pi with a camera input (RGB or Near-Infrared) and perform real-time object detection, tracking, and automated servo control. The system uses YOLOv8 for object detection and supports multiple detected objects with per-ID color coding and zoom functionality.

The primary use case is monitoring, targeting, and automated servo actuation based on both camera input and GPIO signals.

---

## 2. System Architecture

### 2.1 Components

| Component | Description |
|-----------|-------------|
| **Camera** | Captures video input (RGB or NIR). Can handle single-channel NIR frames and converts them to 3-channel pseudo-RGB for YOLO. |
| **YOLOv8 Model** | Performs object detection and tracking. Supports ByteTrack for consistent object IDs. |
| **Multi-target Selector** | Determines the active target based on weighted scoring: confidence, bounding box area, and distance to frame crosshair. |
| **Zoom Module** | Applies digital zoom on the camera frame. Auto-zooms in on the active target and relaxes zoom when no target is active. |
| **Crosshair Overlay** | Draws a dashed vertical and horizontal line at the center of the frame. Used for targeting and servo alignment. |
| **Servo Controller** | Controls a physical servo via PWM on Raspberry Pi. Actuation occurs only when GPIO input is HIGH and the crosshair is aligned with the active target bounding box width. |
| **GPIO Input** | External trigger signal (button or sensor) that enables conditional servo activation. |
| **Display Overlay** | Shows zoom level, bounding boxes with IDs, class names, confidence, and active target highlighting. |

### 2.2 Data Flow

```
Camera Input (RGB/NIR)
        |
        v
[NIR Conversion if needed] ---> [Digital Zoom Module]
        |
        v
       YOLOv8 Detection + Tracking
        |
        v
[Parse detections into (x1,y1,x2,y2,conf,cls,ID)]
        |
        +--> Multi-target selector (choose active target)
        |        |
        |        v
        |    Auto-Zoom logic (adjust zoom level)
        |
        v
Draw overlays: bounding boxes, IDs, class, confidence, crosshair
        |
        v
Update Servo: check GPIO input + crosshair alignment with target width
        |
        v
Display Frame on Monitor
```

### 2.3 Key Modules and Functions

| Module / Function | Purpose |
|------------------|---------|
| `apply_zoom(frame, zoom)` | Crops and resizes frame to simulate digital zoom. |
| `draw_dashed_line` / `draw_center_cross` | Draws vertical/horizontal dashed lines at frame center. |
| `id_to_color(obj_id)` | Generates deterministic color for each object ID. |
| `select_target(detections, frame_w, frame_h)` | Chooses active target based on weighted scoring. |
| `auto_zoom_from_target(target, zoom)` | Smoothly adjusts zoom based on active target. |
| `draw_all_boxes(frame, detections, class_names, active_target)` | Draws bounding boxes, labels, and highlights active target. |
| `update_servo(cx, active_target)` | Activates servo if GPIO input is HIGH and crosshair is aligned with target width. |

---

## 3. Functional Requirements Covered

1. **Object Detection & Tracking**
   - Detect multiple objects using YOLOv8.
   - Assign consistent IDs using tracker (ByteTrack).

2. **Multi-target Management**
   - Compute priority score for each detected object.
   - Select active target based on confidence, size, and proximity to crosshair.

3. **Per-ID Color Coding**
   - Each detected object has a deterministic color for bounding boxes.

4. **Crosshair Overlay**
   - Draws dashed vertical and horizontal lines at frame center.

5. **Zoom Control**
   - Digital zoom applied to frame.
   - Auto-zoom adjusts smoothly based on active target.

6. **Servo Control**
   - Servo moves only when GPIO input is HIGH **and** crosshair is inside bounding box width.

7. **NIR Camera Support**
   - Single-channel NIR input converted to 3-channel pseudo-RGB for YOLO processing.

8. **Display Overlay**
   - Shows bounding boxes, IDs, class names, confidence, active target highlight, and zoom level.

9. **User Interaction / Exit**
   - Press ESC to terminate the application safely.

10. **Performance & Stability**
    - Smooth auto-zoom increments.
    - Per-frame servo updates.
    - NIR and RGB frames supported.
    - Handles multiple objects without flickering or unstable IDs.

---

## 4. Future Extensions (Optional)

- Servo pan-follow: horizontal tracking of target center.
- Manual target selection via rotary encoder.
- Class-based priority for target selection.
- Multi-camera integration.
- Auto-zoom and auto-pan enhancements for precision tracking.

---

*Document generated for sentinel.py system architecture and functional requirements.*