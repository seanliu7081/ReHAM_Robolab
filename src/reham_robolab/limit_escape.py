"""limit_escape (joint-limit release, active brake recovery, and upright-first wrist fallback).

v8 stops a contact step whenever a joint ends within 1 mrad of its limit, even when the step moved it away, so a
wrist pinned at panda_joint5's limit (+-2.8973 rad) deadlocked: 68 joint_limit stops in 6 incidents of 3 episodes.
TRACE could not start from there either (body.make_arm_check asks 2 mrad of the start), and every empty-hand transit
offered the q7 +- pi flipped wrist, which left the wrist camera upside down on 14 of 286 arrivals.

Pure helpers, each used only behind config.on("limit_escape"):
  released       post-step: a joint that started within near_limit_rad of its limit may go on if its margin grew
                 by more than the reading noise (release_floor_rad);
  brake_target   _brake_posture: such a joint asks its posture solve for margin + brake_target_offset_rad;
  escape_bias    an inward joint-command bias when the nominal step would not free such a joint;
  start_need     make_arm_check: TRACE's start-zone joint margin, relieved so a pinned start passes;
  flip_fallback  the flipped wrist only when the hand is open and empty and the original wrist has no safe IK.
Joint gaps are margins to the nearer limit (negative past it), as in v3_trace._contact.
"""
from __future__ import annotations

import numpy as np

from . import config
def released(prev_gap, gap, params=config.P_LIMIT_ESCAPE):
    """Joints the post-step check must not stop for: they started within near_limit_rad of a limit and the step moved
    them away from it by more than release_floor_rad (the joint-reading noise of an arm at rest; M0 round 3: a strict
    gap > prev_gap released 22 of v8's 42 J5 stops on changes <= 0.015 mrad of a joint held at its stop by an external
    load). Every other joint keeps v8's rule, so a step still stops when another joint degrades below 0.010 rad.
    A biased step without that gain therefore ends the segment with v8's joint_limit result on that step: the bias
    can never run two steps without margin gain and be released again (round 3 (iii))."""
    prev_gap, gap = np.asarray(prev_gap, dtype=float), np.asarray(gap, dtype=float)
    return (prev_gap <= params.near_limit_rad) & (gap > prev_gap + params.release_floor_rad)


def brake_target(gap, target, params=config.P_LIMIT_ESCAPE):
    """_brake_posture's coast-margin target with the inward target for joints within near_limit_rad of a limit:
    at least gap + brake_target_offset_rad (v8 asks only to keep the margin there). max() keeps v8's stopping
    target where it is larger (a joint still moving into its limit)."""
    gap, target = np.asarray(gap, dtype=float), np.asarray(target, dtype=float)
    near = gap <= params.near_limit_rad
    return np.where(near, np.maximum(target, gap + params.brake_target_offset_rad), target)


def inward_sign(q, limits):
    """+1 for joints nearer their lower limit (inward = increasing q), -1 nearer the upper (as _brake_posture)."""
    q, limits = np.asarray(q, dtype=float), np.asarray(limits, dtype=float)
    return np.where(q - limits[:, 0] <= limits[:, 1] - q, 1.0, -1.0)


def escape_bias(q, limits, prev_gap, pred_gap, params=config.P_LIMIT_ESCAPE):
    """Joint-command bias (7,) or None: inward_bias_rad toward the inside for each joint within near_limit_rad of a
    limit whose predicted margin gain from the nominal step is below bias_trigger_rad (the PD sits in its boundary
    dead zone), else 0. The gain is measured from max(prev_gap, 0): the controller model clips its prediction at the
    limit, so for a joint already past it pred_gap - prev_gap would count |prev_gap| of gain that is not there."""
    prev_gap, pred_gap = np.asarray(prev_gap, dtype=float), np.asarray(pred_gap, dtype=float)
    stuck = (prev_gap <= params.near_limit_rad) & (pred_gap - np.maximum(prev_gap, 0.0) < params.bias_trigger_rad)
    if not stuck.any():
        return None
    return np.where(stuck, inward_sign(q, limits) * params.inward_bias_rad, 0.0)


def start_need(need, lim_min0, m_lim, params=config.P_LIMIT_ESCAPE):
    """Start-zone joint margin of make_arm_check: v8's need, relieved to min(m_lim, lim_min0 - trace_start_relief_rad)
    where that is smaller. lim_min0 is the rollout start's margin, which the rollout clips to >= 1 mrad, so the
    relieved need stays >= 0.5 mrad. Only relief: where v8 needs less (start margin >= 2.5 mrad) v8 is kept."""
    relieved = min(float(m_lim), float(lim_min0) - params.trace_start_relief_rad)
    return np.minimum(need, relieved)


def flip_fallback(held, gripper_command, original_has_safe_ik) -> bool:
    """F5.2: offer the q7 +- pi wrist (R @ diag(-1, -1, 1)) only for an empty, open hand whose requested orientation has
    no IK solution keeping JOINT_SLACK from every limit."""
    return held is None and gripper_command == "open" and not original_has_safe_ik
