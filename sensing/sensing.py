"""Simulated sensing errors and a simple Kalman tracker. NumPy only.

The errors change what the robot PERCEIVES. They never change where people
really are, so collisions and intrusions are still scored on the truth.
"""
from collections import deque

import numpy as np

FAR = 15.0  # GenSafeNav's placeholder for "no person in this slot"


class KalmanTracker:
    """One constant-velocity filter per person, in world coordinates.

    Assumes perfect data association (it knows which detection belongs to whom).
    This is optimistic and must be stated as a limitation.
    """

    def __init__(self, n, dt=0.25, accel_std=1.0, meas_std=0.1, max_coast=4):
        self.n, self.max_coast = n, max_coast
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.Q = G @ G.T * accel_std**2
        self.H = np.eye(2, 4)
        self.R = np.eye(2) * meas_std**2
        self.reset()

    def reset(self):
        self.x = np.zeros((self.n, 4))
        self.P = np.zeros((self.n, 4, 4))
        self.alive = np.zeros(self.n, dtype=bool)
        self.missed = np.zeros(self.n, dtype=int)

    def step(self, pos, detected):
        out = np.zeros((self.n, 2))
        for i in range(self.n):
            if self.alive[i]:
                self.x[i] = self.F @ self.x[i]
                self.P[i] = self.F @ self.P[i] @ self.F.T + self.Q
            if detected[i]:
                if not self.alive[i]:
                    self.x[i] = [pos[i, 0], pos[i, 1], 0.0, 0.0]
                    self.P[i] = np.diag([self.R[0, 0], self.R[1, 1], 1.0, 1.0])
                    self.alive[i] = True
                else:
                    S = self.H @ self.P[i] @ self.H.T + self.R
                    K = self.P[i] @ self.H.T @ np.linalg.inv(S)
                    self.x[i] = self.x[i] + K @ (pos[i] - self.H @ self.x[i])
                    self.P[i] = (np.eye(4) - K @ self.H) @ self.P[i]
                self.missed[i] = 0
            elif self.alive[i]:
                self.missed[i] += 1
                if self.missed[i] > self.max_coast:
                    self.alive[i] = False
            out[i] = self.x[i, :2]
        return out, self.alive.copy()


class Perception:
    """Applies delay, then missed detections, then position noise, then tracking."""

    def __init__(self, n, miss=0.0, noise=0.0, delay=0, track=False, seed=0, dt=0.25):
        self.n, self.miss, self.noise, self.delay = n, miss, noise, int(delay)
        self.seed, self.dt = seed, dt
        self.tracker = KalmanTracker(n, dt=dt) if track else None
        self.episode = -1
        self.reset()

    def reset(self, new_episode=True):
        """Call at the start of each episode."""
        if new_episode:
            self.episode += 1
        # A private random stream, so the simulator's own randomness is untouched.
        self.rng = np.random.default_rng([self.seed, max(self.episode, 0)])
        self.buffer = deque(maxlen=self.delay + 1)
        if self.tracker:
            self.tracker.reset()

    def __call__(self, rel, visible, robot_xy):
        """rel: (n, 2) true positions relative to the robot, one row per person ID.
        visible: (n,) bool. Returns perceived (rel, visible) in the same layout."""
        rel = np.asarray(rel, dtype=float)
        robot_xy = np.asarray(robot_xy, dtype=float)
        visible = np.asarray(visible, dtype=bool)

        self.buffer.append((rel + robot_xy, visible.copy()))
        world, seen = self.buffer[0]  # oldest frame = `delay` steps old
        world, seen = world.copy(), seen.copy()

        # Draw every time so the same seed gives the same draws across conditions.
        keep = self.rng.random(self.n) >= self.miss
        jitter = self.rng.standard_normal((self.n, 2))
        seen &= keep
        world += jitter * self.noise

        if self.tracker:
            world, seen = self.tracker.step(world, seen)
            # Compensate a known delay using the estimated velocity.
            lag = len(self.buffer) - 1
            world = world + self.tracker.x[:, 2:] * self.dt * lag

        out = world - robot_xy
        out[~seen] = FAR
        return out, seen
