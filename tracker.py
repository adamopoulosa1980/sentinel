"""Per-track constant-velocity Kalman filter.

Replaces finite-difference + EMA velocity with a proper motion model, so both
the speed and the course (direction) come out smooth -- especially along the
range axis, where the monocular position measurement is worst.

The measurement covariance R is the same oriented ellipse the fusion uses
(`fusion.obs_cov`: narrow across the line of sight, wide along it), so the filter
automatically trusts bearing far more than range when it corrects the estimate.

State x = [east, north, v_east, v_north] in the bullseye ENU frame. Position is
measured each frame; the filter estimates the velocity the track then shares over
the mesh, and prediction (fusion.predict) carries it forward through mesh latency.
"""
from __future__ import annotations

import numpy as np

from fusion import obs_cov

_H = np.array([[1.0, 0.0, 0.0, 0.0],      # measurement maps state -> position only
               [0.0, 1.0, 0.0, 0.0]])
_I4 = np.eye(4)


class TargetTracker:
    def __init__(self, e, n, t0, pos_sigma=50.0, vel_sigma=20.0, accel_sigma=2.0):
        self.x = np.array([e, n, 0.0, 0.0])                       # start at rest
        self.P = np.diag([pos_sigma ** 2, pos_sigma ** 2,
                          vel_sigma ** 2, vel_sigma ** 2])
        self.a2 = accel_sigma * accel_sigma                       # process-noise accel var
        self.last_t = t0

    def update(self, e, n, now, los_deg, sr, sc):
        """Fold in a new position measurement (with its oriented uncertainty)."""
        dt = now - self.last_t
        self.last_t = now
        if dt <= 0:
            dt = 1e-3

        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], float)
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        Q = self.a2 * np.array([[dt4 / 4, 0, dt3 / 2, 0],         # constant-velocity Q
                                [0, dt4 / 4, 0, dt3 / 2],
                                [dt3 / 2, 0, dt2, 0],
                                [0, dt3 / 2, 0, dt2]])

        x = F @ self.x                                            # predict
        P = F @ self.P @ F.T + Q

        c00, c01, c11 = obs_cov(los_deg, sr, sc)                  # anisotropic R
        R = np.array([[c00, c01], [c01, c11]])
        y = np.array([e, n]) - _H @ x                            # innovation
        S = _H @ P @ _H.T + R
        K = P @ _H.T @ np.linalg.inv(S)                          # Kalman gain
        self.x = x + K @ y
        self.P = (_I4 - K @ _H) @ P
        return self.x

    @property
    def velocity(self):
        return float(self.x[2]), float(self.x[3])

    @property
    def position(self):
        return float(self.x[0]), float(self.x[1])
