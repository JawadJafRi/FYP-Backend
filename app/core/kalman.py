"""M4 — Kalman filter that fuses visual odometry with map fixes (UTM metres).

State x = [x, y, vx, vy].
* predict(dt, vo_delta): the position is advanced by the odometry displacement (control input),
  so uncertainty grows with every odometry step (drift).
  Without odometry the filter coasts on its velocity (constant-velocity model) with larger noise.
* update(z, sigma): an accepted map fix corrects the position; its weight follows its reliability.
"""
import math

import numpy as np

H_POS = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


class PositionKF:
    def __init__(self, accel_sigma=2.0):
        self.x = np.zeros(4)
        self.P = np.eye(4)
        self.accel_sigma = accel_sigma
        self.ready = False

    def init(self, pos, sigma, vel=(0.0, 0.0), vel_sigma=5.0):
        self.x = np.array([pos[0], pos[1], vel[0], vel[1]], float)
        self.P = np.diag([sigma ** 2, sigma ** 2, vel_sigma ** 2, vel_sigma ** 2])
        self.ready = True

    def predict(self, dt, vo_delta=None, vo_sigma=1.0):
        dt = max(float(dt), 1e-3)
        if vo_delta is not None:
            F = np.diag([1.0, 1.0, 0.0, 0.0])
            B = np.array([[1.0, 0], [0, 1.0], [1 / dt, 0], [0, 1 / dt]])
            u = np.asarray(vo_delta, float)
            self.x = F @ self.x + B @ u
            Q_small = np.diag([0.01, 0.01, 0.01, 0.01])
            self.P = F @ self.P @ F.T + B @ (np.eye(2) * vo_sigma ** 2) @ B.T + Q_small
        else:
            F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            q = self.accel_sigma ** 2
            q1 = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
            Q = np.zeros((4, 4))
            Q[np.ix_([0, 2], [0, 2])] = q1
            Q[np.ix_([1, 3], [1, 3])] = q1
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q

    def innovation(self, z, sigma):
        """Innovation vector and its Mahalanobis distance squared (for outlier gating)."""
        y = np.asarray(z, float) - H_POS @ self.x
        S = H_POS @ self.P @ H_POS.T + np.eye(2) * sigma ** 2
        return y, float(y @ np.linalg.solve(S, y))

    def update(self, z, sigma):
        y = np.asarray(z, float) - H_POS @ self.x
        S = H_POS @ self.P @ H_POS.T + np.eye(2) * sigma ** 2
        K = self.P @ H_POS.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4) - K @ H_POS
        self.P = I_KH @ self.P @ I_KH.T + K @ (np.eye(2) * sigma ** 2) @ K.T  # Joseph form
        return float(np.linalg.norm(y))

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:].copy()

    @property
    def sigma(self):
        """1-sigma position uncertainty (metres), the larger axis of the error ellipse."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0)))

    def shift_to(self, pos):
        """Hard reset of the position (after a re-localization), keeping the velocity."""
        self.x[:2] = pos


def fix_sigma(inliers, map_gsd):
    """1-sigma error of a map fix in metres: fewer inliers -> less trust. Never below 2 m
    (satellite imagery itself is only aligned to a few metres)."""
    return float(max(2.0, map_gsd * 6.0 * math.sqrt(30.0 / max(inliers, 1))))


def vo_sigma(delta_m, footprint_m):
    """1-sigma error of one odometry step in metres."""
    return float(0.2 + 0.03 * np.linalg.norm(delta_m) + 0.004 * footprint_m)
