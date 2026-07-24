"""Sentinel -- airsoft aiming assistant (consolidated entry point).

Runs on Windows (mock backend: webcam / synthetic frames) and on the Raspberry
Pi (gpiozero + camera), selected automatically by the HAL. Output is a
passthrough "remote scope" view: the rifle-mounted camera image plus crosshair,
target boxes and a HUD -- shown fullscreen (on the Pi, to XReal glasses over
HDMI).

Safety model (see hal/base.py):
    The airsoft trigger servo actuates only when ALL of these hold:
      1. the system is ARMED (operator, via menu / key 'a'),
      2. the operator's physical GPIO trigger is pressed,
      3. a target is locked AND the boresight is aligned with it.
    Computer vision is only ONE gate of an AND -- it can never fire on its own.
    Two independent layers enforce this: FireControl (this file) and the HAL
    actuator's own interlock.

Dev usage on Windows:
    python main.py --backend mock --source cam           # live webcam
    python main.py --backend mock --source test --headless --frames 30
"""
from __future__ import annotations

import argparse
import itertools
import logging
import time
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

import geo
from fusion import Obs, TrackFuser, cluster_and_fuse, course, gid_label, make_gid, predict
from hal import get_backend
from mesh import Mesh
from tracker import TargetTracker

log = logging.getLogger("sentinel")


# ================================ CONFIG ================================

@dataclass
class Config:
    # Camera / frame
    cam_index: int = 0
    frame_width: int = 640
    frame_height: int = 480

    # Model / tracking
    model_path: str = "yolov8n.pt"
    tracker: str = "botsort.yaml"
    min_conf: float = 0.4
    allowed_classes: tuple = ("person",)   # empty -> all classes
    min_area_ratio: float = 0.01

    # Target scoring weights
    conf_weight: float = 0.5
    area_weight: float = 0.3
    dist_weight: float = 0.2
    crosshair_bonus: float = 0.3
    reacquire_weight: float = 0.5          # was an implicit 1.0 in optone

    # Target lock
    hold_frames: int = 15
    conf_history_len: int = 20

    # Zoom
    zoom: float = 1.0
    min_zoom: float = 1.0
    max_zoom: float = 2.0
    auto_zoom_step: float = 0.1
    auto_zoom_enabled: bool = True

    # Boresight: crosshair offset from frame centre (px). Zero the reticle so
    # "crosshair on target" == "BB hits target".
    bore_x: int = 0
    bore_y: int = 0
    align_tol: float = 1.0                 # fraction of target width = "on target"

    # GPIO pins (Pi backend)
    servo_pin: int = 18
    trigger_pin: int = 23
    enc_clk: int = 17
    enc_dt: int = 27
    enc_sw: int = 22

    dash_length: int = 12

    # Display / scope-on-black compositing (Pi output = XReal, e.g. 1920x1080)
    display_width: int = 1280
    display_height: int = 720
    scope_scale: float = 0.72              # camera window height as fraction of display
    scope_dx: int = 0
    scope_dy: int = 0
    fullscreen: bool = False

    # Mesh / ghost sharing (all positions bullseye-relative; see geo.py + mesh.py)
    hfov_deg: float = 66.0                 # camera horizontal FOV (Pi Cam v3 ~= 66 deg)
    bullseye_lat: float = 0.0              # shared reference point, agreed by all units
    bullseye_lon: float = 0.0
    own_east: float = 0.0                  # mock GPS: own offset from bullseye, metres
    own_north: float = -200.0              # (200 m south -> ghosts near the bullseye ahead)
    own_heading: float = 0.0               # mock IMU: initial boresight heading, deg true
    mesh_channel: str = "sentinel"
    ghost_ttl_s: float = 30.0              # drop ghosts nobody has refreshed for this long
    ghosts_enabled: bool = True
    target_height_m: float = 1.7           # assumed real target height for range-from-bbox

    # Cross-unit track fusion (common global id for the same target; see fusion.py)
    station_id: int = 1                    # this unit's mesh station id -> gid high bits
    heading_sigma_deg: float = 3.0         # assumed compass error -> cross-track uncertainty
    assoc_gate_k: float = 3.0              # association gate width (Mahalanobis, sigmas)
    vel_gate_ms: float = 8.0               # max velocity mismatch to still associate
    predict_drift_mps: float = 3.0         # process noise: sigma growth per second of staleness
    max_predict_s: float = 5.0             # cap how far a stale ghost is extrapolated
    auto_publish: bool = True              # broadcast our own locked target over the mesh
    publish_period: int = 5                # ... every N frames (LoRa is low-bandwidth)

    # Simulated mesh peer (mock-backend demo): a target walking a straight line
    sim_peer_station: int = 2              # peer's station id (gid high bits)
    sim_peer_bearing: float = 0.0          # start bearing from bullseye, deg
    sim_peer_range: float = 300.0          # start range from bullseye, metres
    sim_peer_ve: float = 6.0               # velocity east, m/s (straight-line motion)
    sim_peer_vn: float = 0.0               # velocity north, m/s
    sim_peer_period: int = 3               # broadcast every N frames


# ============================== TARGETING ==============================

def box_center(x1, y1, x2, y2):
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class TargetSelector:
    """Weighted target selection with lock/hold (ported from the optone script)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock_id = None
        self.lock_box = None
        self.lock_age = 0
        self.last_center = None
        self.conf_history = deque(maxlen=cfg.conf_history_len)

    @property
    def has_lock(self) -> bool:
        return self.lock_id is not None

    @property
    def avg_conf(self) -> float:
        return float(np.mean(self.conf_history)) if self.conf_history else 0.0

    def select(self, detections, frame_w, frame_h, aim):
        cfg = self.cfg
        ax, ay = aim
        best, best_score = None, -1.0
        diag = float(np.hypot(frame_w, frame_h))

        for det in detections:
            x1, y1, x2, y2, conf, _cls, _oid = det
            bx, by = box_center(x1, y1, x2, y2)
            area_norm = min((x2 - x1) * (y2 - y1) / (frame_w * frame_h), 1.0)
            dist_norm = 1.0 - (np.hypot(ax - bx, ay - by) / diag)
            score = (cfg.conf_weight * conf +
                     cfg.area_weight * area_norm +
                     cfg.dist_weight * dist_norm)
            if x1 <= ax <= x2:
                score += cfg.crosshair_bonus
            if self.last_center is not None:
                d = np.hypot(bx - self.last_center[0], by - self.last_center[1])
                score += cfg.reacquire_weight * max(0.0, 1.0 - d / frame_w)
            if score > best_score:
                best_score, best = score, det

        if best is not None:
            self.lock_id = int(best[6])
            self.lock_box = best
            self.lock_age = 0
            self.last_center = box_center(*best[:4])
            self.conf_history.append(float(best[4]))
            return best

        if self.lock_box is not None and self.lock_age < cfg.hold_frames:
            self.lock_age += 1
            return self.lock_box

        self.lock_id = None
        self.lock_box = None
        self.last_center = None
        self.conf_history.clear()
        return None


def apply_zoom(frame, zoom):
    if zoom <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x, y = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(frame[y:y + ch, x:x + cw], (w, h))


# ============================= FIRE CONTROL ============================

def aligned_on_target(aim, target, tol) -> bool:
    if target is None:
        return False
    x1, y1, x2, y2, *_ = target
    ax, ay = aim
    cx = (x1 + x2) / 2.0
    half = (x2 - x1) / 2.0 * tol
    return (cx - half) <= ax <= (cx + half) and y1 <= ay <= y2


class FireControl:
    """Composes the safety gates. CV is only one gate of an AND.

    DOCTRINE -- the trigger may only ever engage a target this unit **sees**:
    `update()` takes only the locally CV-locked, boresight-aligned `target`. Mesh
    ghosts are NEVER an input here and can never move the servo. A ghost is purely
    situational awareness -- it lets the operator KNOW something is there (e.g.
    behind cover) even with no line of sight, but firing always requires the
    operator's own eyes-on, locked, aligned target. There is deliberately no
    "blind engagement" path.
    """

    def __init__(self, cfg: Config, actuator, trigger):
        self.cfg = cfg
        self.actuator = actuator
        self.trigger = trigger

    def update(self, target, aim) -> dict:
        armed = self.actuator.is_armed
        operator = self.trigger.is_pressed
        aligned = aligned_on_target(aim, target, self.cfg.align_tol)
        engage = bool(target) and aligned and armed and operator
        self.actuator.fire(engage)          # actuator re-checks armed + interlock
        return {"armed": armed, "operator": operator,
                "aligned": aligned, "engaged": self.actuator.engaged}


# ================================ MESH ================================

class SimPeer:
    """A stand-in teammate that reports one target walking a straight line over
    the mesh, so the ghost pipeline (encode -> radio -> decode -> predict -> fuse
    -> HUD) is exercised end-to-end without a second real unit. Mock backend only.
    Its ghost carries a proper composite gid and a real velocity, so its position
    and its reported velocity are self-consistent (prediction advances it)."""

    def __init__(self, mesh: Mesh, cfg: Config):
        self.mesh = mesh
        self.cfg = cfg
        self.gid = make_gid(cfg.sim_peer_station, 1)
        self.e0, self.n0 = geo.from_bullseye(cfg.sim_peer_bearing, cfg.sim_peer_range)
        self.t0 = None
        self.n = 0

    def tick(self, now: float) -> None:
        if self.t0 is None:
            self.t0 = now
        self.n += 1
        if self.n % max(1, self.cfg.sim_peer_period) != 0:
            return
        dt = now - self.t0
        e = self.e0 + self.cfg.sim_peer_ve * dt          # straight-line motion in ENU
        n = self.n0 + self.cfg.sim_peer_vn * dt
        brng, rng = geo.to_bullseye(e, n)
        ghost = geo.GhostTarget(self.gid, brng, rng, cls="person", source="peer",
                                t=now, sigma_m=12.0, los_bearing=(brng + 180.0) % 360.0,
                                range_sigma=geo.range_uncertainty(rng),
                                ve=self.cfg.sim_peer_ve, vn=self.cfg.sim_peer_vn)
        self.mesh.broadcast(ghost, local=False)


def locate_target(cfg, be, fix, heading, target, class_names, w, h, gid, now, source):
    """Seer side: geolocate a locked target (own GPS + heading + monocular range)
    into a ghost, plus its bullseye-ENU observation for fusion. Anisotropic
    uncertainty: narrow cross-track (sigma), wide along the range axis (sr)."""
    x1, y1, x2, y2, _conf, cls, _oid = target
    cx = (x1 + x2) / 2.0
    px_h = max(1.0, y2 - y1)
    vfov = geo.vfov_from_hfov(cfg.hfov_deg, w, h)
    rng = geo.range_from_height(px_h, h, vfov, cfg.target_height_m)
    cam_off = geo.pixel_to_bearing_offset(cx, w, cfg.hfov_deg)
    cls_name = class_names.get(cls, "unknown")
    sigma = geo.sigma_for(rng, cfg.heading_sigma_deg)
    sr = geo.range_uncertainty(rng)
    ghost = geo.make_ghost(be, fix, heading, cam_off, rng, target_id=gid,
                           cls=cls_name, source=source, t=now, sigma_m=sigma, range_sigma=sr)
    e, n = geo.from_bullseye(ghost.be_bearing, ghost.be_range)
    return ghost, Obs(gid, e, n, sigma, cls_name, los=ghost.los_bearing, sr=sr)


def obs_from_ghost(g):
    """A received ghost -> a bullseye-ENU observation for fusion/triangulation."""
    e, n = geo.from_bullseye(g.be_bearing, g.be_range)
    return Obs(g.id, e, n, g.sigma_m, g.cls, los=g.los_bearing, sr=g.range_sigma,
               ve=g.ve, vn=g.vn)


# ============================== RENDERING ==============================

def id_color(oid):
    rng = np.random.default_rng(oid)        # no global-RNG side effect
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw_dashed_line(img, p1, p2, color, thickness=1, dash=10):
    x1, y1 = p1
    x2, y2 = p2
    length = int(np.hypot(x2 - x1, y2 - y1))
    if length == 0:
        return
    dx, dy = (x2 - x1) / length, (y2 - y1) / length
    for i in range(0, length, dash * 2):
        a = (int(x1 + dx * i), int(y1 + dy * i))
        b = (int(x1 + dx * (i + dash)), int(y1 + dy * (i + dash)))
        cv2.line(img, a, b, color, thickness)


def draw_crosshair(img, aim, cfg):
    h, w = img.shape[:2]
    ax, ay = int(aim[0]), int(aim[1])
    c = (0, 255, 255)
    draw_dashed_line(img, (ax, 0), (ax, h), c, 1, cfg.dash_length)
    draw_dashed_line(img, (0, ay), (w, ay), c, 1, cfg.dash_length)
    cv2.circle(img, (ax, ay), 6, c, 1)


def draw_detections(img, detections, class_names, target):
    for x1, y1, x2, y2, conf, cls, oid in detections:
        color = id_color(oid)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"ID{oid} {class_names.get(cls, cls)} {conf:.2f}"
        cv2.putText(img, label, (int(x1), int(y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if target is not None:
        x1, y1, x2, y2, *_ = target
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)


def draw_hud(img, cfg, selector, status):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, h - 40), (w, h), (30, 30, 30), -1)
    armed = status["armed"]
    cv2.putText(img, "ARMED" if armed else "SAFE", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if armed else (0, 200, 0), 2)
    txt = (f"Zoom {cfg.zoom:.2f}x  LOCK {'Y' if selector.has_lock else 'N'}  "
           f"conf {selector.avg_conf:.2f}")
    cv2.putText(img, txt, (110, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    if status["engaged"]:
        cv2.putText(img, "FIRING", (w - 130, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    elif status["aligned"] and armed:
        cv2.putText(img, "ON TGT", (w - 130, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)


GHOST_COLOR = (255, 0, 255)   # magenta (BGR) -- distinct from CV boxes/crosshair


def _draw_diamond(img, cx, cy, r, color, thickness=2):
    pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], np.int32)
    cv2.polylines(img, [pts], True, color, thickness)


def _draw_edge_arrow(img, x, y, right, color):
    d = 12
    tip = (x + d if right else x - d, y)
    tri = np.array([tip, (x, y - d), (x, y + d)], np.int32)
    cv2.fillPoly(img, [tri], color)


LINK_COLOR = (0, 200, 255)    # amber -- a ghost fused with our own locked target


def draw_ghosts(img, ghost_views, own_canon=None, heading=0.0):
    """Overlay fused mesh targets: a diamond where each falls in the FOV, or an
    edge arrow toward those off-screen. Each is tagged with its *canonical* global
    id (fusion.py), a 'xN' badge when N stations corroborate it (triangulated),
    and its speed. A short course arrow shows motion relative to the operator
    (up = away, down = toward, right = moving to your right). One that fuses with
    our own locked target is drawn in amber and tagged '=LOCK'."""
    h, w = img.shape[:2]
    band_y = int(h * 0.42)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for ft, gv in ghost_views:
        same = own_canon is not None and ft.gid == own_canon
        color = LINK_COLOR if same else GHOST_COLOR
        tag = gid_label(ft.gid) + ("=LOCK" if same else "")
        if ft.reporters > 1:
            tag += f" x{ft.reporters}"
        speed = np.hypot(ft.ve, ft.vn)
        extra = f" {speed:.0f}m/s" if speed > 0.5 else ""
        if gv.in_fov:
            gx = int((0.5 + gv.screen_x) * w)
            _draw_diamond(img, gx, band_y, 12, color, 3 if same else 2)
            cv2.circle(img, (gx, band_y), 2, color, -1)
            crs = course(ft.ve, ft.vn)
            if crs is not None and speed > 0.5:      # motion relative to my heading
                rc = np.radians(geo.relative_bearing(heading, crs))
                tip = (int(gx + 22 * np.sin(rc)), int(band_y - 22 * np.cos(rc)))
                cv2.arrowedLine(img, (gx, band_y), tip, color, 2, tipLength=0.4)
            cv2.putText(img, f"{tag} {gv.rng:.0f}m{extra}", (gx + 16, band_y + 4),
                        font, 0.45, color, 1)
        else:
            right = gv.rel_bearing > 0
            ex = w - 18 if right else 18
            _draw_edge_arrow(img, ex, band_y, right, color)
            label = f"{tag} {gv.rng:.0f}m"
            (tw, _), _ = cv2.getTextSize(label, font, 0.4, 1)
            tx = w - 30 - tw if right else 30
            cv2.putText(img, label, (tx, band_y + 4), font, 0.4, color, 1)


def draw_track_id(img, target, label, shared):
    """Tag the locked target box with its canonical global id (amber if shared
    with a peer, cyan if only we hold it)."""
    x1, _y1, x2, y2 = int(target[0]), int(target[1]), int(target[2]), int(target[3])
    color = LINK_COLOR if shared else (0, 255, 255)
    txt = label + (" SHARED" if shared else "")
    cv2.putText(img, txt, (x1, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def draw_nav(img, nav):
    """Top-left status: own bullseye call + heading, or NO GPS FIX, and #ghosts."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    if nav["fix_ok"]:
        head = f"BE {nav['own_call']}  HDG {nav['heading']:03.0f}"
    else:
        head = "NO GPS FIX"
    cv2.putText(img, head, (10, 20), font, 0.5, (0, 255, 255), 1)
    cv2.putText(img, f"GHOSTS {nav['n_ghosts']}", (10, 40), font, 0.5, GHOST_COLOR, 1)


def compose_scope(annotated, cfg):
    """Composite the annotated camera frame as a window on a black canvas.

    Black is transparent on the XReal optics, so the surround stays see-through
    for peripheral awareness while the camera "scope" floats in the centre.
    """
    canvas = np.zeros((cfg.display_height, cfg.display_width, 3), np.uint8)
    fh, fw = annotated.shape[:2]
    sh = max(1, int(cfg.display_height * cfg.scope_scale))
    sw = max(1, int(fw * sh / fh))
    if sw > cfg.display_width:
        sw = cfg.display_width
        sh = max(1, int(fh * sw / fw))
    scaled = cv2.resize(annotated, (sw, sh))
    x = (cfg.display_width - sw) // 2 + cfg.scope_dx
    y = (cfg.display_height - sh) // 2 + cfg.scope_dy
    x = max(0, min(x, cfg.display_width - sw))
    y = max(0, min(y, cfg.display_height - sh))
    canvas[y:y + sh, x:x + sw] = scaled
    return canvas


# ================================= MAIN ================================

def parse_detections(results, cfg, class_names, frame_w, frame_h):
    dets = []
    allow = set(cfg.allowed_classes)
    for r in results:
        if r.boxes is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()
        ids = (r.boxes.id.cpu().numpy() if r.boxes.id is not None
               else np.arange(len(boxes)))
        for box, conf, cls, oid in zip(boxes, confs, clss, ids):
            if conf < cfg.min_conf:
                continue
            name = class_names.get(int(cls), str(int(cls)))
            if allow and name not in allow:
                continue
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area / (frame_w * frame_h) < cfg.min_area_ratio:
                continue
            dets.append((float(box[0]), float(box[1]), float(box[2]), float(box[3]),
                         float(conf), int(cls), int(oid)))
    return dets


def synthetic_frame(cfg, n):
    """A moving grey block -- exercises the pipeline without a camera."""
    img = np.full((cfg.frame_height, cfg.frame_width, 3), 60, np.uint8)
    x = 100 + (n * 5) % 300
    cv2.rectangle(img, (x, 150), (x + 80, 320), (200, 200, 200), -1)
    return img


def run(cfg, backend_name, source, headless, max_frames, start_armed,
        sim_peer=None, radio_kind="loopback"):
    hw = get_backend(backend_name)
    from ultralytics import YOLO
    model = YOLO(cfg.model_path)
    class_names = dict(model.names)

    def make_radio(channel):
        if radio_kind == "udp":
            from hal.udp import UdpRadio    # real LAN datalink (2+ instances)
            return UdpRadio(channel)
        return hw.radio(channel)            # in-process bus (single-process demo)

    trigger = hw.trigger(cfg.trigger_pin)
    actuator = hw.actuator(cfg.servo_pin)
    actuator.set_interlock(trigger)          # structural interlock
    if start_armed:
        actuator.arm()
    fire = FireControl(cfg, actuator, trigger)
    selector = TargetSelector(cfg)

    # --- Own position/heading + mesh datalink + cross-unit track fusion ---
    be = geo.Bullseye(cfg.bullseye_lat, cfg.bullseye_lon)
    own_lat, own_lon = geo.to_world(be, cfg.own_east, cfg.own_north)
    gps = hw.gps(own_lat, own_lon)
    imu = hw.imu(cfg.own_heading)
    mesh = Mesh(make_radio(cfg.mesh_channel), self_id=cfg.station_id)
    fuser = TrackFuser(cfg.assoc_gate_k, cfg.vel_gate_ms)
    seq = itertools.count(1)                  # per-unit sequence for composite gids
    local_gids: dict = {}                     # local BoT-SORT id -> stable global gid
    trackers: dict = {}                       # gid -> constant-velocity Kalman tracker

    def ensure_gid(local_id):                 # one stable gid per local track
        gid = local_gids.get(local_id)
        if gid is None:
            gid = make_gid(cfg.station_id, next(seq))
            local_gids[local_id] = gid
        return gid

    def own_velocity(gid, obs, now):          # smoothed ENU velocity via Kalman tracker
        tr = trackers.get(gid)
        if tr is None:
            trackers[gid] = TargetTracker(obs.e, obs.n, now)   # seed at rest
        else:
            tr.update(obs.e, obs.n, now, obs.los, obs.sr, obs.sc)
        return trackers[gid].velocity

    if sim_peer is None:                      # demo peer only when there is no real one
        sim_peer = hw.name == "mock" and radio_kind == "loopback"
    sim = SimPeer(Mesh(make_radio(cfg.mesh_channel), self_id=cfg.sim_peer_station), cfg) \
        if sim_peer else None

    cam = None
    still = None
    synth = source == "test"
    if source == "cam":
        cam = hw.camera(cfg.cam_index, cfg.frame_width, cfg.frame_height)
    elif not synth:
        still = cv2.imread(source)
        if still is None:
            raise SystemExit(f"Cannot read source: {source}")

    display = None
    if not headless:
        display = hw.display("Sentinel", fullscreen=cfg.fullscreen)

    n = 0
    try:
        while True:
            now = time.time()
            if sim is not None:
                sim.tick(now)

            if cam is not None:
                ok, frame = cam.read()
                if not ok:
                    log.warning("frame grab failed -> fail-safe SAFE")
                    actuator.fire(False)
                    break
            elif synth:
                frame = synthetic_frame(cfg, n)
            else:
                frame = still.copy()

            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            frame = apply_zoom(frame, cfg.zoom)
            h, w = frame.shape[:2]
            aim = (w / 2.0 + cfg.bore_x, h / 2.0 + cfg.bore_y)

            results = model.track(frame, persist=True, tracker=cfg.tracker, verbose=False)
            detections = parse_detections(results, cfg, class_names, w, h)
            target = selector.select(detections, w, h, aim)

            if cfg.auto_zoom_enabled and selector.lock_age < cfg.hold_frames:
                cfg.zoom = (min(cfg.max_zoom, cfg.zoom + cfg.auto_zoom_step) if target
                            else max(cfg.min_zoom, cfg.zoom - cfg.auto_zoom_step / 2))

            status = fire.update(target, aim)

            # --- Own fix/heading; locate our locked target for sharing + fusion ---
            fix = gps.read()
            heading = imu.read()

            own_ghost = own_obs = own_gid = None
            if target is not None and fix.ok:
                own_gid = ensure_gid(int(target[6]))
                own_ghost, own_obs = locate_target(cfg, be, fix, heading, target,
                                                   class_names, w, h, own_gid, now,
                                                   source="peer")
                own_obs.ve, own_obs.vn = own_velocity(own_gid, own_obs, now)
                own_ghost.ve, own_ghost.vn = own_obs.ve, own_obs.vn
                own_ghost.id = fuser.canonical(own_gid)   # converge: publish under common id
                if cfg.auto_publish and n % max(1, cfg.publish_period) == 0:
                    mesh.broadcast(own_ghost, local=False)

            for cmd in hw.drain_commands():
                if cmd == "toggle_ghosts":
                    cfg.ghosts_enabled = not cfg.ghosts_enabled
                    log.info("ghost HUD -> %s", "ON" if cfg.ghosts_enabled else "OFF")
                elif cmd == "mark_ghost":
                    if own_ghost is None:
                        log.warning("mark_ghost ignored: %s",
                                    "no GPS fix" if not fix.ok else "no locked target")
                    else:
                        mesh.broadcast(replace(own_ghost, source="manual"), local=False)
                        log.info("MARK %s %s -> %s", gid_label(own_ghost.id),
                                 own_ghost.cls, own_ghost.call())

            # --- Receive peers, predict to now, fuse, triangulate, project ---
            ghosts = mesh.poll(now, cfg.ghost_ttl_s)
            observations = [own_obs] if own_obs is not None else []   # own is already at 'now'
            for g in ghosts:
                dt = min(max(0.0, now - g.t), cfg.max_predict_s)      # advance stale reports
                observations.append(predict(obs_from_ghost(g), dt, cfg.predict_drift_mps))
            canon = fuser.fuse(observations)
            fused = cluster_and_fuse(observations, canon)
            own_canon = canon.get(own_gid) if own_gid is not None else None

            own_reporters = 1
            ghost_views = []
            for ft in fused:
                if ft.gid == own_canon:            # our own target's cluster
                    own_reporters = ft.reporters   # reflected on the CV box, not re-drawn
                    continue
                if cfg.ghosts_enabled and fix.ok:
                    ghost_views.append(
                        (ft, geo.project_point(be, fix, heading, cfg.hfov_deg, ft.e, ft.n)))
            own_shared = own_reporters > 1

            if fix.ok:
                oe, on = geo.to_local(be, fix.lat, fix.lon)
                ob, orng = geo.to_bullseye(oe, on)
                own_call = f"{round(ob):03d}/{round(orng)}"
            else:
                own_call = "---/---"
            nav = {"fix_ok": fix.ok, "own_call": own_call,
                   "heading": heading, "n_ghosts": len(ghost_views)}

            draw_detections(frame, detections, class_names, target)
            draw_ghosts(frame, ghost_views, own_canon, heading)
            if own_gid is not None and target is not None:
                label = gid_label(own_canon) + (f" x{own_reporters}" if own_shared else "")
                draw_track_id(frame, target, label, own_shared)
            draw_crosshair(frame, aim, cfg)
            draw_hud(frame, cfg, selector, status)
            draw_nav(frame, nav)
            # Doctrine cue: operator is trying to fire, but there is no eyes-on
            # locked target -- only ghost SA. Firing is (correctly) inhibited.
            if status["armed"] and status["operator"] and not status["aligned"] and ghost_views:
                cv2.putText(frame, "NO LOS - HOLD", (w // 2 - 95, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if headless:
                log.info("frame %d dets=%d lock=%s armed=%s op=%s aligned=%s "
                         "engaged=%s hdg=%03.0f ghosts=%d id=%s shared=%s(x%d)",
                         n, len(detections), selector.has_lock, status["armed"],
                         status["operator"], status["aligned"], status["engaged"],
                         heading, len(ghost_views),
                         gid_label(own_canon) if own_canon is not None else "-",
                         own_shared, own_reporters)
            else:
                key = display.show(compose_scope(frame, cfg))
                if key == 27:  # ESC
                    break
                hw.feed_key(key)

            n += 1
            if max_frames and n >= max_frames:
                break
    finally:
        actuator.stop()
        if cam is not None:
            cam.release()
        if display is not None:
            display.close()
        mesh.radio.close()
        if sim is not None:
            sim.mesh.radio.close()
        log.info("Sentinel stopped (fail-safe: actuator SAFE).")


def main():
    p = argparse.ArgumentParser(description="Sentinel airsoft aiming assistant")
    p.add_argument("--backend", choices=["mock", "pi"], default=None,
                   help="force a HAL backend (default: auto-detect)")
    p.add_argument("--source", default="cam",
                   help="'cam', 'test' (synthetic), or an image path")
    p.add_argument("--headless", action="store_true", help="no display window")
    p.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = unlimited)")
    p.add_argument("--arm", action="store_true", help="start ARMED (dev/testing only)")
    p.add_argument("--fullscreen", action="store_true", help="fullscreen output (Pi/XReal)")
    p.add_argument("--display", default=None, help="output canvas WxH, e.g. 1920x1080")
    p.add_argument("--hfov", type=float, default=None, help="camera horizontal FOV (deg)")
    p.add_argument("--sim-peer", action=argparse.BooleanOptionalAction, default=None,
                   help="inject a simulated mesh peer broadcasting a drifting ghost "
                        "(default: on for mock+loopback, off otherwise)")
    p.add_argument("--radio", choices=["loopback", "udp"], default="loopback",
                   help="mesh datalink: in-process bus, or UDP multicast for real "
                        "multi-instance operation on a LAN")
    p.add_argument("--station", type=int, default=None, help="this unit's mesh station id")
    p.add_argument("--own", default=None,
                   help="own position as E,N metres from the bullseye, e.g. -150,100")
    p.add_argument("--heading", type=float, default=None, help="initial boresight heading (deg)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config()
    if args.display:
        w, h = args.display.lower().split("x")
        cfg.display_width, cfg.display_height = int(w), int(h)
    if args.hfov:
        cfg.hfov_deg = args.hfov
    if args.station is not None:
        cfg.station_id = args.station
    if args.own:
        e, n = args.own.split(",")
        cfg.own_east, cfg.own_north = float(e), float(n)
    if args.heading is not None:
        cfg.own_heading = args.heading
    cfg.fullscreen = args.fullscreen
    run(cfg, args.backend, args.source, args.headless, args.frames, args.arm,
        args.sim_peer, args.radio)


if __name__ == "__main__":
    main()
