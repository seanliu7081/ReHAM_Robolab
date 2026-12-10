"""thin_attach: proprioceptive thin-object grasp certification and slip-to-thin handover helpers.

A close that settles at or below v8's 2 mm floor is a thin hold when proprioception alone shows it:
- the finger joint stays off its closed stop, so something between the pads loads the finger drive
  (an empty close lands on the joint limit, which is also the close command), and
- during one uninterrupted run of such readings the hand rose at least lift_m (a press of the closed fingers on a
  surface also lifts the finger off its stop, but the press ends within a few mm of rise).
Once attached, the hold is lost when the finger is back at its stop on release_readings consecutive readings.

The finger joint is read through the measured pad opening and DroidRobotModel's own gap table (pad_gaps, pad_thetas,
theta_max): joint state and the harness's model only. ReHAMMotion calls these only behind `config.on("thin_attach")`.
"""
from __future__ import annotations

import numpy as np

from . import config
def deficit(opening, rm):
    """Finger-joint distance (rad) from its closed stop for a measured pad opening (0 at or below the empty gap)."""
    theta = np.interp(float(opening), rm.pad_gaps[::-1], rm.pad_thetas[::-1])
    return float(rm.theta_max - theta)


def off_stop(opening, rm, prm=None):
    """A thin-class reading (opening <= thin_gap_m) with the finger at least hold_deficit_rad off its stop."""
    prm = config.P_THIN_ATTACH if prm is None else prm
    return float(opening) <= prm.thin_gap_m and deficit(opening, rm) >= prm.hold_deficit_rad


def at_stop(opening, rm, prm=None):
    """The finger is back at its closed stop: nothing squeezed between the pads."""
    prm = config.P_THIN_ATTACH if prm is None else prm
    return deficit(opening, rm) < prm.release_deficit_rad


class HoldRun:
    """Hand rise during the current uninterrupted run of thin readings off the finger stop.

    read() takes one finger reading with the robot's control-step counter and the grip-site height. A reading that is
    not off the stop ends the run; so does a gap in the step counter (steps the harness did not read, e.g. an unattached
    transit), after which the run restarts at this reading. rise is the largest height gained over the run's lowest
    point so far."""

    def __init__(self, prm=None):
        self.prm = config.P_THIN_ATTACH if prm is None else prm
        self.deficit = 0.0
        self.clear()

    def clear(self):
        self.step, self.z_low, self.rise, self.readings = None, np.inf, 0.0, 0

    def read(self, step, z, opening, rm, closed=True):
        self.deficit = deficit(opening, rm)
        if not (closed and off_stop(opening, rm, self.prm)):
            self.clear()
            return False
        if step is None or self.step is None or not 0 <= step - self.step <= 1:
            self.clear()
        self.step, self.readings = step, self.readings + 1
        self.z_low = min(self.z_low, float(z))
        self.rise = max(self.rise, float(z) - self.z_low)
        return self.certified

    @property
    def certified(self):
        return self.readings > 0 and self.rise >= self.prm.lift_m

    def record(self):
        return {"deficit_mrad": round(1e3 * self.deficit, 4), "rise_mm": round(1e3 * self.rise, 1),
                "readings": int(self.readings), "certified": bool(self.certified)}
