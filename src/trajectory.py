"""
Stage 3: Trajectory Prediction

Baseline: constant-velocity Kalman filter per track.
Stretch goal (not implemented here yet): LSTM trained on tracked sequences,
worth exploring because drone motion (hover, sudden direction change) breaks
the smooth-motion assumption that standard pedestrian/vehicle trajectory
predictors rely on. That mismatch is a genuinely interesting thing to
measure and discuss, not just implement.
"""

import numpy as np
from filterpy.kalman import KalmanFilter


class ConstantVelocityKF:
    """
    State: [x, y, vx, vy]
    Measurement: [x, y]
    """

    def __init__(self, dt: float = 1 / 30):
        self.dt = dt
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        self.kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ])
        self.kf.R *= 5.0        # measurement noise
        self.kf.P *= 100.0      # initial uncertainty
        self.kf.Q *= 0.05       # process noise (tune: drones accelerate more than cars)
        self.initialized = False

    def update(self, x: float, y: float):
        if not self.initialized:
            self.kf.x = np.array([x, y, 0, 0])
            self.initialized = True
        else:
            self.kf.predict()
            self.kf.update(np.array([x, y]))

    def predict_future(self, n_steps: int) -> list[tuple[float, float]]:
        """Roll the filter forward n_steps without new measurements to get
        a predicted trajectory. Used for time-to-intrusion risk scoring."""
        x_pred = self.kf.x.copy()
        F = self.kf.F
        preds = []
        for _ in range(n_steps):
            x_pred = F @ x_pred
            preds.append((float(x_pred[0]), float(x_pred[1])))
        return preds


def predict_trajectory_for_track(track_history: list[dict], horizon_seconds: float = 3.0, fps: float = 30.0):
    """
    track_history: list of {"frame": int, "cx": float, "cy": float, ...}
                   sorted by frame (from DroneTracker.get_trajectory)
    Returns: list of (x, y) predicted positions covering horizon_seconds ahead.
    """
    if len(track_history) < 2:
        return []

    kf = ConstantVelocityKF(dt=1 / fps)
    for point in track_history:
        kf.update(point["cx"], point["cy"])

    n_steps = int(horizon_seconds * fps)
    return kf.predict_future(n_steps)


def compute_ate(predicted: list[tuple[float, float]], ground_truth: list[tuple[float, float]]) -> float:
    """Absolute Trajectory Error — average Euclidean distance between
    predicted and ground-truth positions at matching timesteps."""
    n = min(len(predicted), len(ground_truth))
    if n == 0:
        return float("nan")
    errors = [
        np.linalg.norm(np.array(predicted[i]) - np.array(ground_truth[i]))
        for i in range(n)
    ]
    return float(np.mean(errors))
