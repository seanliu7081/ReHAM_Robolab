"""self_clearance: stop the robot's own body and its
mounting plate from pinning TRACE's free-space cruise at the 0.05 m/s floor.

F1.1  A voxel whose projection falls inside a frame's robot_mask is not seen through that frame. SceneMap keeps v8's
      `seen` (every in-frustum voxel) and, under F1, `seen_clear` (in the frustum and outside robot_mask). Invalid
      depth (NaN, +inf) outside robot_mask still counts as seen, as in v8.
F1.2  An off-table column protects the out-of-view free prior only if it has OCC above table_z + 0.02 m, or it has
      OCC, no FREE voxel above table_z + 0.15 m, and lies farther than r_mount from the robot base axis
      (v8 perception.py:305: any OCC in an off-table column protects it).
F1.4  The retimer caps the path speed so that no joint exceeds qd_max (traceplan.retime, cfg["qd_max"]); the harness
      passes the limit in the TRACE request (trace_limits below).

out_of_view_prior() is F1's whole out-of-view prior as a pure function of the voxel grid. SceneMap calls it at run
time; scripts/f1_snapshot_replay.py calls it on the archived v8 TRACE snapshots (plan §3, M0 gate 2).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config
UNKNOWN, FREE, OCC = -1, 0, 1           # perception.py's voxel states (not imported: perception imports this module)
HIGH_DZ = 0.25                          # v8: OCC this far above the table protects a column anywhere
TABLE_MARGIN = 0.03                     # v8: a column is off-table this far outside table_xy
BUFFER = 0.10                           # v8: the prior keeps this horizontal distance from protected columns


def seen_clear_index(idx, ui, vi, robot_mask):
    """F1.1: the in-frustum voxels (flat indices idx; pixel columns ui, rows vi) whose pixel is outside robot_mask."""
    return idx[~robot_mask[vi, ui]]


def offtable_protected(occ, free, zc, table_z, base_dist, p=None):
    """F1.2 for off-table columns: (nx, ny) bool, True where the column protects the out-of-view prior.

    occ, free: (nx, ny, nz) bool; zc: (nz,) voxel-centre heights; base_dist: (nx, ny) horizontal distance of each
    column centre from the robot base axis (np.inf disables the mount exemption)."""
    p = config.P_SELF_CLEARANCE if p is None else p
    tall = occ[:, :, zc > table_z + p.offtable_occ_dz_m].any(axis=2)
    crossed = free[:, :, zc > table_z + p.free_ray_dz_m].any(axis=2)
    return tall | (occ.any(axis=2) & ~crossed & (base_dist > p.r_mount_m))


def protected_columns(occ, free, zc, xy, table_z, table_xy, base_xy, p=None):
    """(nx, ny) bool: the columns the out-of-view prior keeps BUFFER away from, under F1.2. The tall-column rule
    and the off-table test are v8's (perception.py:296-305). xy: (nx, ny, 2) column centres; base_xy: (2,) or None."""
    protected = occ[:, :, zc > table_z + HIGH_DZ].any(axis=2)
    if table_xy is None:
        return protected
    xmin, xmax, ymin, ymax = table_xy
    x, y = xy[..., 0], xy[..., 1]
    off_table = ((x < xmin - TABLE_MARGIN) | (x > xmax + TABLE_MARGIN)
                 | (y < ymin - TABLE_MARGIN) | (y > ymax + TABLE_MARGIN))
    if base_xy is None:
        base_dist = np.full(x.shape, np.inf)
    else:
        base_dist = np.sqrt((x - base_xy[0]) ** 2 + (y - base_xy[1]) ** 2)
    return protected | (off_table & offtable_protected(occ, free, zc, table_z, base_dist, p))


def object_shadow(state, label):
    """Per voxel, the label of the object hiding it from above, 0 if none: SceneMap.finalize's shadow rule (an UNKNOWN
    voxel below a labelled OCC voxel of its column, with no FREE or unlabelled OCC voxel between them)."""
    shadow = np.zeros(state.shape, label.dtype)
    cur = np.zeros(state.shape[:2], label.dtype)
    for k in range(state.shape[2] - 1, -1, -1):
        s, lab = state[:, :, k], label[:, :, k]
        cur = np.where((s == OCC) & (lab > 0), lab, cur)
        cur = np.where((s == FREE) | ((s == OCC) & (lab == 0)), 0, cur)
        shadow[:, :, k] = np.where(s == UNKNOWN, cur, 0)
    return shadow


def out_of_view_prior(state, label, unknown, seen, seen_clear, zc, xy, table_z, table_xy, base_xy, z_min, res,
                      p=None):
    """F1's out-of-view free prior: (nx, ny, nz) bool, the voxels to mark FREE (v8: perception.py:295-309).

    unknown: UNKNOWN and not inferred; seen: v8's seen (in any frustum); seen_clear: F1.1's (in a frustum and outside
    that frame's robot_mask). A voxel only F1.1 un-sees (seen, not seen_clear) stays UNKNOWN when it lies in an
    object's shadow: the plan keeps real object shadows (§2.1 item 2), and v8 never freed such a voxel."""
    occ = state == OCC
    protected = protected_columns(occ, state == FREE, zc, xy, table_z, table_xy, base_xy, p)
    far = ~protected
    if protected.any():
        far = ndimage.distance_transform_edt(~protected, sampling=res) > BUFFER + 1e-9
    # RoboLab integrates frames without labels, so a shadow exists only while a transit target is labelled
    no_shadow = (object_shadow(state, label) == 0) if (label > 0).any() else True
    unseen = ~seen | (~seen_clear & no_shadow)
    return unknown & unseen & far[..., None] & (zc >= z_min)


def trace_limits(limits):
    """F1.4: TRACE request limits with the retime joint-speed limit added when F1 is on; v8 gets the same dict."""
    if not config.on("self_clearance"):
        return limits
    return {**limits, "qd_max": tuple(float(x) for x in config.P_SELF_CLEARANCE.qd_max)}
