# Sentinel

A **non-lethal airsoft aiming assistant**. A rifle-mounted Raspberry Pi runs
computer-vision detection and tracking (YOLOv8 + BoT-SORT), shows a "remote
scope" view on AR glasses, and pulls the airsoft trigger via a servo **only when
the operator commands it**. Target class is configurable (default `person`);
this is a recreational/sporting rig that fires plastic BBs.

## Safety model

The trigger servo actuates **only when all three hold at once**:

1. the system is **ARMED** by the operator,
2. the operator's **physical GPIO trigger** is pressed, and
3. a target is **locked and the boresight is aligned** with it.

Computer vision is only **one gate of an AND** — it can never fire on its own.
This is enforced in two independent layers (`FireControl` in `main.py` and the
HAL actuator's own interlock), and the system fails **SAFE** on frame loss,
target loss, or shutdown. A hardware interlock wiring the physical trigger in
series with servo power is recommended as a third, non-software layer.

## Architecture

| Piece | Role |
| ----- | ---- |
| `hal/` | Hardware abstraction layer. `mock` backend (webcam + keyboard + simulated GPS/IMU/radio) for desktop dev; `pi` backend (gpiozero, camera, and GPS/IMU/LoRa stubs) for the Raspberry Pi (auto-selected by platform). `hal/udp.py` adds a real UDP-multicast radio usable by either backend. |
| `main.py` | Config, target selection + lock, fire-control state machine, passthrough rendering, ghost projection, main loop. |
| `geo.py` | Bullseye-relative geometry: geolocate a seen target and project shared targets into any receiver's first-person view. |
| `mesh.py` | Compact (27-byte) LoRa-friendly wire codec + freshness-expiring roster for shared targets over the HAL radio. |
| `fusion.py` | Cross-unit track fusion: composite global IDs + union-find to a common canonical ID, plus triangulation (intersecting several units' bearings) for a tighter fix. |
| `tracker.py` | Per-track constant-velocity Kalman filter with anisotropic measurement noise: smooth velocity + course from noisy monocular positions. |
| `legacy/` | The original single-file prototypes, kept for reference. |

The rifle-mounted camera is decoupled from the head-worn glasses, so the display
is a **passthrough remote-scope** (camera image + overlays as a window), not
world-registered AR. Output target: XReal Air 2 Ultra over the Pi's mini-HDMI.

## Shared targets ("ghosts") over the mesh

A **ghost** is a target geolocated once — by a teammate, a drone, or a manual
mark — and shared over the radio mesh so every unit can draw it in its **own**
first-person view, from its own viewpoint, **even with no line of sight** (e.g.
behind cover). Projection is pure geometry from each receiver's GPS + heading.

A ghost is **situational awareness only** — it lets the operator *know something
is there* behind an obstacle, but it can **never** cause a shot. The trigger only
ever engages a target this unit locks and aligns on with its own eyes-on camera
(`FireControl` takes no ghost input at all); there is deliberately no
blind-engagement path. When the operator presses to fire with only a ghost in
view and no local lock, the HUD shows **`NO LOS — HOLD`** and the servo stays
safe.

Everything is exchanged **relative to a common bullseye** as `bearing/range`
(e.g. `BULLSEYE 045/300`): compact for LoRa, a frame everyone shares, and it
never puts an absolute position on the air. The bullseye is the one absolute
lat/lon, agreed by all units; a ghost frame is just 16 bytes (`geo.py` does the
geometry, `mesh.py` the codec + roster, the HAL `Radio` the datalink).

### Common target IDs across units

Local tracker IDs (BoT-SORT) are per-camera and mean nothing across units. So
when two units see the **same** target, they converge on a shared **global ID**
instead (`fusion.py`): every published track carries a globally-unique composite
gid `(station << 16) | seq`; each unit associates its own tracks with peers' by a
spatial gate in the bullseye frame; and the **canonical ID of a merged cluster is
the minimum gid** in it. Every unit computes the same minimum independently, so
the common ID converges over a lossy broadcast mesh with **no leader and no
handshake** (a conflict-free / CRDT-style merge) and stays stable as the target
moves. The HUD shows `local = Gx.y`; a ghost fused with your own locked target
turns amber and is tagged `=LOCK`. A unit re-broadcasts under the canonical ID,
so a third unit that only relays through a peer still converges.

Association is a **Mahalanobis gate under anisotropic uncertainty**: each report's
error ellipse is narrow across the line of sight (heading + GPS) but wide along it
(monocular range is poor), so two units that disagree mainly on *range* still
associate; a **velocity** check keeps two targets crossing the same spot apart.
Once several units corroborate a target, `triangulate()` fuses their crossed
bearings (information-weighted) into a far tighter fix than any one monocular
estimate — shown on the HUD as `Gx.y xN` (N corroborating stations) with the
target's speed.

Velocity comes from a per-track **constant-velocity Kalman filter** (`tracker.py`)
fed the noisy monocular positions, with the same anisotropic measurement noise —
so it trusts bearing over range and outputs smooth speed and **course**. Because
a shared report is already a little stale by the time it arrives (mesh latency),
each ghost carries that velocity and `predict()` advances it by `v · Δt` to the
receiver's *now* before gating and triangulation — inflating its uncertainty for
how far the target could have deviated. This follows a moving target on the HUD
(shown with a short **course arrow**: up = away, down = toward, right = to your
right) and lets reports taken at slightly different times line up as one track.

On the desktop (mock backend) GPS/IMU/radio are simulated: a **simulated peer**
broadcasts a slowly drifting ghost so the HUD is live with no second unit, and
you can swing your heading to watch it slide across the scope and flip to an edge
arrow when it leaves the FOV. Ghosts in view draw as a magenta diamond; those
off-screen as an edge arrow; the top-left shows your own bullseye call + heading.
On the Pi the GPS/IMU/LoRa backends are stubs pending hardware (they degrade to
"no fix / no traffic", never blocking the fire-control path).

## Development (Windows)

Uses the conda env `sentinel` (Python 3.12, CPU PyTorch).

```bash
pip install -r requirements.txt

# Live webcam:
python main.py --backend mock --source cam

# No camera/display (synthetic frames, e.g. CI smoke test):
python main.py --backend mock --source test --headless --frames 30
```

Controls (mock backend): **a** ARM/SAFE · **space** operator trigger ·
**[ ]** menu dial · **m** menu select · **, .** swing heading ·
**g** mark locked target as a ghost · **h** toggle ghost HUD · **ESC** quit.

The simulated mesh peer is on by default for the mock backend; disable it with
`--no-sim-peer`. Override the camera FOV (used for ghost placement) with
`--hfov <deg>` (default 66°, ~Pi Camera Module 3).

### Two real units over the mesh (`--radio udp`)

The default radio is an in-process bus (single-process demo). `--radio udp`
carries the same wire frames over IPv4 multicast, so two instances — on one host
or across a LAN — actually exchange ghosts and converge on common IDs:

```bash
# Unit B (west): publishes a ghost
python main.py --backend mock --source cam --radio udp --station 2 --own 0,300 --heading 200

# Unit A (north): receives it, projects it behind cover, fuses to a common id
python main.py --backend mock --source cam --radio udp --station 1 --own=-200,0 --heading 40
```

`--station` sets the mesh id (must differ per unit); `--own E,N` is the unit's
position in metres from the bullseye; `--heading` its boresight. Note: a value
starting with `-` must use the `=` form (`--own=-200,0`) or argparse reads it as
a flag. With `--radio udp` the simulated peer defaults off (you have a real one).

The HAL auto-detects the platform; force a backend with `--backend {mock,pi}`
or the `SENTINEL_BACKEND` environment variable.

## Raspberry Pi deployment

Target OS is **Raspberry Pi OS Lite** (no desktop) with the app run fullscreen
as a systemd service. Install the Pi-only dependencies (commented at the bottom
of `requirements.txt`) plus an ARM PyTorch build. Detailed bring-up notes are a
work in progress.
