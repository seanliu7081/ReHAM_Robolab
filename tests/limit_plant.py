"""v9 F5 test plant: panda_joint5 of a PD-driven arm at its upper hard stop (Python, no Isaac).

The drive is Isaac's joint PD of this harness (kp 400 N*m/rad, kd 80 N*m*s/rad, 8 substeps of 1/120 s per 15 Hz
step). kd/kp = 0.2 s >> the forearm's inertia time I/kd (~0.4 ms for I ~ 0.03 kg*m^2), so the joint is a first-order
overdamped system: kd*qdot = kp*(c - q) + load - friction, solved exactly per substep. A PD dead zone is Coulomb
friction tau_s = KP * dead_zone (a command within dead_zone of the joint does not move it); `load` is an external
torque pushing the joint outward into its stop (a pinched object, a wedged payload); `creep` moves that stop inward
by so much per step (the slow give of whatever holds a loaded joint: v8's load-held J5 changed by 1-15 urad per step);
the hard stop sits `past` beyond the model limit (v8's pinned J5 read -0.3 mrad); `jitter` adds an alternating
+-jitter to each reading, phased so that the first step reads as a margin gain of 2*jitter (the worst case of a
reading noise of that amplitude: every step changes by 2*jitter, every other one an apparent gain).

The harness's J5 command is the DLS target (it holds J5, clipped 1 mrad inside the limit; DroidControllerModel
semantics) plus the F5 q_bias. model() is the controller model's view: the same PD, without friction, load or stop,
clipped to the limits like predict_joint_step. The other six joints hold.
"""
from __future__ import annotations

import numpy as np

KP, KD, STEP_S, SUBSTEPS = 400.0, 80.0, 1.0 / 15.0, 8
J5 = 4


def command(q_read, upper, bias):
    """The harness's J5 command from the reading: DLS target (hold, clipped 1 mrad inside the limit) + bias."""
    return min(float(q_read[J5]), upper - 0.001) + (0.0 if bias is None else float(bias[J5]))


class J5Plant:
    def __init__(self, limits, q0, dead_zone=0.0, load=0.0, past=0.0003, jitter=0.0, creep=0.0):
        self.limits = np.asarray(limits, dtype=float)
        self.upper = float(self.limits[J5, 1])
        self.stop = self.upper + past
        self.q = np.asarray(q0, dtype=float).copy()
        self.q[J5] = min(self.q[J5], self.stop)
        self.tau_s, self.load, self.jitter, self.creep, self.k = KP * dead_zone, load, jitter, creep, 0

    def reading(self):
        q = self.q.copy()
        q[J5] += self.jitter * (1 if self.k % 2 == 0 else -1)   # upper limit: +q = less margin
        return q

    def advance(self, q_read, bias):
        """ScriptedArm advance(q7, q_bias): one 15 Hz step; returns the new reading."""
        c = command(q_read, self.upper, bias)
        self.stop -= self.creep
        x, dt = self.q[J5], STEP_S / SUBSTEPS
        for _ in range(SUBSTEPS):
            drive = KP * (c - x) + self.load
            if abs(drive) > self.tau_s:
                x_eq = c + (self.load - np.sign(drive) * self.tau_s) / KP
                x = x_eq + (x - x_eq) * np.exp(-KP * dt / KD)
            x = min(x, self.stop)
        self.q[J5] = x
        self.k += 1
        return self.reading()


def model(limits):
    """Controller-model stand-in for contact_rig: the ideal PD response to the same command, clipped to the limits."""
    limits = np.asarray(limits, dtype=float)
    alpha = 1.0 - np.exp(-KP * STEP_S / KD)

    def predict(q7, bias):
        q = np.asarray(q7, dtype=float).copy()
        q[J5] += alpha * (command(q, limits[J5, 1], bias) - q[J5])
        return np.clip(q, limits[:, 0], limits[:, 1])

    return predict
