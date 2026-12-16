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

limit_escape_v2 (F6) closes the band F5 leaves alone. F5 acts only within near_limit_rad (2 mrad) of a limit, while
_contact's preview and post-step checks stop any step that takes a joint below 10 mrad closer to its limit; between
the two, a joint whose brake posture only holds its margin and whose nominal step drives it closer stops every segment
(RoboLab-120 T1 run: TakeSpatulaOffShelf 159 joint_limit stops, PutMugsOnShelf 107, WhiteMugsInBin 47). Pure helpers,
each used only behind config.on("limit_escape_v2"):
  brake_target_v2     _brake_posture: joints within band_rad ask their posture solve for inward_step_rad more margin
                      per step, up to recenter_rad (v8 recentres 10-22 mrad only when every joint has 10 mrad);
  release_joints      move_relative with a null quaternion: joints within release_band_rad that the nominal step drives
                      closer to their limit;
  relief_rotation     ... the hand rotation (orientation tracking down-weighted to zero) that turns them inward;
  destacked_margins   make_arm_check: TRACE's rollout clip and certificate joint margin, 10 + 4 mrad (v8: 20 + 10);
  retreat_end_need    make_arm_check under retreat: per-joint margin the end of an escape path needs (every joint
                      within m_lim gains retreat_gain_rad, every other joint keeps m_lim).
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


# ------------------------------------------------------------------------------------------- F6 limit_escape_v2
def brake_target_v2(gap, target, params=config.P_LIMIT_ESCAPE_V2):
    """_brake_posture's coast-margin target with F6's inward target for joints within band_rad of a limit:
    min(gap + inward_step_rad, recenter_rad), never below v8's or F5's target. Within F5's 2 mrad this equals F5's
    gap + brake_target_offset_rad (both 2 mrad), so F5 and F6 together ask what either asks."""
    gap, target = np.asarray(gap, dtype=float), np.asarray(target, dtype=float)
    near = gap < params.band_rad
    return np.where(near, np.maximum(target, np.minimum(gap + params.inward_step_rad, params.recenter_rad)), target)


def release_joints(prev_gap, pred_gap, params=config.P_LIMIT_ESCAPE_V2):
    """Joints within release_band_rad of a limit that the nominal step (the controller model's preview) drives closer
    to it: the trigger of F6's orientation release."""
    prev_gap, pred_gap = np.asarray(prev_gap, dtype=float), np.asarray(pred_gap, dtype=float)
    return (prev_gap < params.release_band_rad) & (pred_gap < prev_gap - 1e-6)


def relief_rotation(J, lam, q, limits, command, toward, rot_cap, params=config.P_LIMIT_ESCAPE_V2):
    """Rotation part (3,) of a one-step contact command (6,) whose orientation tracking is down-weighted to zero and
    which turns each joint in `toward` inward by release_step_rad: the minimum-norm rotation x with
    s_j (Jp[j, :3] @ dp + Jp[j, 3:] @ x) >= release_step_rad for those joints (Jp the damped pseudo-inverse of the
    grip-site Jacobian J, s_j the inward sign), clipped to rot_cap. None when no rotation reaches them (a joint whose
    motion the hand's rotation does not move)."""
    J, command = np.asarray(J, dtype=float), np.asarray(command, dtype=float)
    Jp = J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(6))
    s = inward_sign(q, limits)
    A = s[toward, None] * Jp[toward, 3:]
    b = params.release_step_rad - s[toward] * (Jp[toward, :3] @ command[:3])
    if np.linalg.norm(A, axis=1).min() < 1e-6:
        return None
    x = np.linalg.lstsq(A, np.maximum(b, 0.0), rcond=None)[0]
    norm = float(np.linalg.norm(x))
    if norm > rot_cap:
        x = x * (rot_cap / norm)
    return x


def destacked_margins(params=config.P_LIMIT_ESCAPE_V2):
    """(rollout clip margin, certificate margin above the clip) of make_arm_check under F6: 10 + 4 mrad. v8 stacks the
    controller model's 20 mrad clip and ARM's 10 mrad at_limit (30 mrad), so a pinned start (retreat) had to reach
    30 mrad by the path's end and TRACE refused most escapes of a wrist 2-15 mrad from its limit."""
    return params.rollout_limit_margin_rad, params.at_limit_rad


def retreat_end_need(start_gap, m_lim, end_in_start_zone, floor, params=config.P_LIMIT_ESCAPE_V2):
    """Per-joint margin (7,) the end of a retreat path needs under F6 (instead of m_lim for every joint): a joint
    that starts within m_lim of its limit must gain retreat_gain_rad (at most m_lim), every other joint keeps m_lim.
    Outside the start zone the end also keeps `floor`, the step guard's joint margin (guard.GUARD), which relaxes
    only near the start, so the certified end is one the executor does not stop short of."""
    start_gap = np.asarray(start_gap, dtype=float)
    need = np.where(start_gap < m_lim, np.minimum(m_lim, start_gap + params.retreat_gain_rad), m_lim)
    return need if end_in_start_zone else np.maximum(need, floor)
