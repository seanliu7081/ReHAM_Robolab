"""ReHAM DROID execution harness: calibrated 3-view RGB-D, SAM 3.1 ranging, TRACE planning, and compliant contact."""
from __future__ import annotations

from traceplan.support import support_witness
from collections import deque
from copy import copy
from dataclasses import replace
from itertools import groupby
import json
from pathlib import Path
import time
from time import monotonic

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree
from traceplan.contract import EndCandidate

from . import contact_leash, limit_escape, limit_pin, thin_attach, config, self_escape
from .body import JOINT_SLACK
from .close_gate import CloseMotionGate, TipAdvance, gate_scope
from .droid_model import DroidControllerModel, DroidSelfCollisionCheck, dls_joint_target
from .droid_sim import CONTROL_HZ, LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA
from .exceptions import EpisodeStopped, StageFailure
from .geometry import mat_to_quat_wxyz, rot_err, rotvec_to_mat
from .guard import ContactDetector
from .llm import AstraError
from .motion import Attached, Checker, Executor, Planner
from .perception import (
    FREE,
    OCC,
    UNKNOWN,
    ObjectModel,
    SceneMap,
    depth_disproves_points,
    estimate_table_support,
    hull_surface_samples,
    mask_points,
    project_mask,
    voxel_down,
)
from .snapshot import build_snapshot
from .standoff_relay import StandoffRelay
from .tracemotion import TraceMotion
from .measure import measure
from .protocol import ProtocolRepairError, TransitObstacleMap, ReHAMProtocol


HELD_MAX_RADIUS = 0.38
HELD_MASK_MARGIN = 0.015
FINISH_SETTLE_STEPS = 30
# v9 P1: private key of ReHAMMotion.execute()'s result; run_reham pops it into segment_history.target_xyz_m before the
# result reaches the log or the evidence. Never set without P1.
P1_TARGET_KEY = "_p1_target_xyz_m"


def _set_held_masks(frames, R, p, site_points):
    world = p + site_points @ R.T
    box = (R.copy(), p.copy(), site_points.min(0) - HELD_MASK_MARGIN, site_points.max(0) + HELD_MASK_MARGIN)
    for fr in frames:
        fr.meta["held_mask"] = ndimage.binary_fill_holes(project_mask(fr, world, radius_px=5))
        fr.meta["held_box"] = box


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return str(x)


# v9 chassis switches (F7/F8/F9; PLAN 1.7): the one logging path of every switch event. ReHAMHarness.log builds
# {"t", "step": rb.steps, "event"} and then applies the fields, so a field with one of these names would replace them.
SWITCH_LOG_RESERVED = ("t", "step", "event")


def _switch_log_error(h, name, error: str) -> None:
    """Record a switch-log problem in h.switch_log_errors (created on first use) and log it once as
    v9_switch_log_error through a bare, guarded h.log. Never raises."""
    try:
        errors = getattr(h, "switch_log_errors", None)
        if errors is None:
            errors = []
            h.switch_log_errors = errors
        errors.append({"name": str(name), "error": str(error)})
    except Exception:
        pass
    try:
        h.log("v9_switch_log_error", name=str(name), error=str(error))
    except Exception:
        pass


def switch_log(h, name: str, **fields) -> None:
    """h.log(name, **fields) for a v9 switch event, inside try/except Exception: it never raises, so no switch log can
    replace an EpisodeStopped or a StageFailure on an exception path. A reserved key (t, step, event) is renamed to
    `<key>_kw` and recorded; an exception is recorded (h.switch_log_errors, v9_switch_log_error). No-op when h has no
    log."""
    log = getattr(h, "log", None)
    if not callable(log):
        return
    bad = [k for k in SWITCH_LOG_RESERVED if k in fields]
    for k in bad:
        new = f"{k}_kw"
        while new in fields:
            new += "_"
        fields[new] = fields.pop(k)
    if bad:
        _switch_log_error(h, name, "reserved key renamed: " + ", ".join(bad))
    try:
        log(name, **fields)
    except Exception as exc:
        _switch_log_error(h, name, f"{type(exc).__name__}: {exc}")


def switch_safe(h, fn, *args, fallback=None, **kwargs):
    """Run a switch helper (`_log_f8`, `_f7_transit_log`, `_promote_pin_fields`, the R7 segment log, ...) the way
    switch_log runs h.log: its value, or `fallback` when it raises an Exception (recorded in h.switch_log_errors and
    logged as v9_switch_log_error). BaseExceptions such as EpisodeStopped pass through."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        _switch_log_error(h, getattr(fn, "__name__", repr(fn)), f"{type(exc).__name__}: {exc}")
        return fallback


# v9 F9 limit_pin_escape (PLAN 1.6): the pin fields a transit StageFailure's run_timed detail may carry, promoted to
# the top level of the transit result (P1's _stop_details keeps only top-level scalars).
PIN_KEYS = ("pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape", "joint",
            "pinned_start", "start_margin_rad", "pin_reason")


def _promote_pin_fields(info):
    """v9 F9 (PLAN 1.6, hygiene B2): a copy of a transit StageFailure's info with PIN_KEYS of its detail (a dict, shape
    1: {"request", "detail"}) at the top level; shapes 2 (trace_conflict) and 3 (measured_gap_mm) come back as copies
    of their own dicts. Never mutates exc.info."""
    out = dict(info)
    d = info.get("detail")
    if isinstance(d, dict):
        out.update({k: d[k] for k in PIN_KEYS if k in d})
    return out


# v9 F7 self_collision_escape (PLAN step 1): d12 cap of the transit record (F7_DESIGN 2.5: 20 mm), and the agent-visible
# result fields of a robot_self_collision result (flat; protocol.CHASSIS_FEEDBACK_FIELDS documents them).
F7_TRANSIT_CAP_M = 0.02
F7_FEEDBACK_KEYS = ("self_stop", "self_pair", "self_clearance_m", "self_predicted_clearance_m",
                    "hand_escape_translation_dir", "hand_escape_rotation_axis", "hand_escape_valid_mm",
                    "hand_escape_gain_mm", "hand_escape_valid_rad", "hand_escape_rot_gain_mm", "hand_escape_mm_per_cm",
                    "hand_escape_mm_per_0p1_rad", "self_escalated_reason", "self_escalated_candidates")


def _m5(x):
    """Event distance in m rounded to 1e-5 (PLAN 1.7), None stays None."""
    return None if x is None else round(float(x), 5) + 0.0


def _f7_rows(rows):
    """v9 F7 relief-gate log: the arm, palm and plane (min of plane_arm / plane_palm) clearances of one
    _contact_clearances result, m rounded to 1e-5 (None where the scene has no such row)."""
    planes = [rows[k][0] for k in ("plane_arm", "plane_palm") if k in rows]
    return {"arm": _m5(rows["arm"][0]) if "arm" in rows else None,
            "palm": _m5(rows["palm"][0]) if "palm" in rows else None,
            "plane": _m5(min(planes)) if planes else None}


class ReHAMHarness:
    """Minimal policy-legal harness state backing ReHAMProtocol, TraceMotion, and ReHAMMotion on DROID."""

    def __init__(
        self,
        robot,
        instruction: str,
        run_dir: str | Path,
        astra,
        segmenter,
        max_wall_s: float | None = None,
        log_images: bool = True,
        motion: str = "trace",
        trace_device: str = "cuda:0",
        trace_budget_ms: float = 2000.0,
    ):
        self.placement = "v3_trace"
        self.rb = robot
        self.rm = robot.model
        self.instruction = instruction
        self.run_dir = Path(run_dir)
        (self.run_dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "trace").mkdir(parents=True, exist_ok=True)
        self.astra = astra
        self.seg = segmenter
        self.max_wall_s = float(max_wall_s) if max_wall_s is not None and max_wall_s > 0 else None
        self.log_images = bool(log_images)
        self.t0 = time.time()
        self._events = open(self.run_dir / "events.jsonl", "w")

        self.objects = {}
        self.id_map = {}
        self.frames = []
        self.ledger = []
        self.program = None
        self.timing = {}
        self.ex = Executor(robot, self.rm, log=self.log)
        self.gripper_geom = self.rm.gripper_geometry(robot.q()[:7])
        self.log("gripper_geometry", **self.gripper_geom)

        self.held = None
        self.held_width = None
        self.finished = False
        self.swept = []
        self.recorder = None
        self.last_move = None

        self.motion = motion
        self.cm = DroidControllerModel(self.rm)
        self.detector = ContactDetector(self.cm)
        self.cur_stage = None
        self.dropped_terms = []
        self.tm = TraceMotion(self, motion, trace_device, trace_budget_ms, self.run_dir / "trace")

    def close(self):
        if getattr(self, "_events", None) is not None and not self._events.closed:
            self._events.close()

    def log(self, event: str, **kw):
        rec = {"t": round(time.time() - self.t0, 3), "step": self.rb.steps, "event": event}
        rec.update(kw)
        self._events.write(json.dumps(rec, default=_jsonable) + "\n")
        self._events.flush()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def _rec(self, kind: str, *args):
        if self.recorder is None:
            return
        try:
            getattr(self.recorder, kind)(self, *args)
        except Exception as exc:
            self.log("recorder_error", kind=kind, error=repr(exc))

    def _tick(self, name: str, t_start: float):
        self.timing[name] = round(self.timing.get(name, 0.0) + (time.time() - t_start), 3)

    def save_img(self, name: str, rgb: np.ndarray):
        if self.log_images:
            cv2.imwrite(str(self.run_dir / "frames" / f"{self.rb.steps:05d}_{name}.png"), rgb[:, :, ::-1])

    # -------------------------------------------------------------- perception
    def capture(self, cam: str):
        fr = self.rb.capture(cam)
        if self.held is not None and getattr(self, "checker", None) is not None and self.checker.attached is not None:
            R, p = self.rb.eef_pose()
            _set_held_masks((fr,), R, p, self.checker.attached.pts_site)
        return fr

    def capture_triplet(self):
        return (self.capture(LEFT_CAMERA), self.capture(RIGHT_CAMERA), self.capture(WRIST_CAMERA))

    def build_scene(self, external_frames):
        base = self.rm.root_p
        vtz, txy = estimate_table_support(external_frames, base[:2])
        self.visual_table_z = float(vtz)
        self.table_z_visual = self.visual_table_z
        self.table_xy = txy
        self.table_z = self.visual_table_z
        # Keep grid coverage below the measured tabletop for independent lower shelves.
        lo = np.array([base[0] - 0.30, base[1] - 0.96, self.table_z - 0.20], dtype=float)
        hi = np.array([base[0] + 1.05, base[1] + 0.92, self.table_z + 0.78], dtype=float)
        self.scene = SceneMap(lo, hi, res=0.01, table_z=self.table_z, table_xy=txy)
        self.scene.robot_zone = (base[0], base[1], 0.15, base[2] - 0.05, base[2] + 0.45)
        self.scene.out_of_view_free_z = self.visual_table_z + 0.12

        self.checker = Checker(self.rm, self.scene, self.objects)
        self.planner = Planner(self.checker, log=self.log)
        self.log(
            "scene_built",
            visual_table_z=round(self.visual_table_z, 4),
            grid_bottom_z=round(lo[2], 4),
            table_xy=[round(v, 3) for v in self.table_xy],
            far_ray_fraction={fr.name: float(np.isposinf(fr.depth).mean()) for fr in external_frames},
            lo=lo.tolist(),
            hi=hi.tolist(),
            shape=list(self.scene.shape),
        )

    def _remember_free(self):
        mem = getattr(self, "free_mem", None)
        if mem is None or mem.shape != self.scene.shape:
            self.free_mem = mem = np.zeros(self.scene.shape, bool)
        mem |= (self.scene.state == FREE) & ~self.scene.prior_free

    def _recall_free(self):
        mem = getattr(self, "free_mem", None)
        if mem is None or mem.shape != self.scene.shape:
            return
        sel = (self.scene.state == UNKNOWN) & mem
        if sel.any():
            self.scene.state[sel] = FREE
            self.scene._touch()

    def _forget_free(self, pts, pad=0.015):
        mem = getattr(self, "free_mem", None)
        pts = np.asarray(pts, float).reshape(-1, 3)
        if mem is None or len(pts) == 0:
            return
        a = np.clip(self.scene.index(pts.min(0) - pad), 0, np.array(mem.shape) - 1)
        b = np.clip(self.scene.index(pts.max(0) + pad), 0, np.array(mem.shape) - 1)
        mem[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] = False

    def _clear_vacated(self, name, lo, hi, observed_origin):
        n = self.scene.clear_box(np.eye(3), np.zeros(3), lo, hi, 0.0, observed_origin)
        if n:
            self.log("vacated_cleared", object=name, points=n)

    def _clear_held_ghost(self, R, p, observed_world, margin=HELD_MASK_MARGIN):
        shape = self.checker.attached.pts_site
        n = self.scene.clear_box(R, p, shape.min(0), shape.max(0), margin, observed_world)
        if n:
            self.log("held_ghost_cleared", points=int(n))

    def carve_robot(self, Q=None, hulls=True):
        is_live = Q is None
        Q = self.rb.q()[None, :7] if Q is None else np.atleast_2d(Q)
        for q in Q[:, :7]:
            if not self.swept or np.abs(np.asarray(self.swept) - q).max(axis=1).min() > 0.08:
                self.swept.append(np.array(q, float))
        W, att = self.checker.world_points(Q, finger=0.04)
        pts = W.reshape(-1, 3)
        if att is not None:
            pts = np.concatenate([pts, att.reshape(-1, 3)])
        if is_live and hasattr(self.rb, "robot_surface_world"):
            pts = np.concatenate([pts, self.rb.robot_surface_world()], axis=0)
        self.scene.carve_points(pts, radius=0.012)
        if not hulls:
            return
        if not hasattr(self, "_link_tri"):
            self._link_tri = []
            for bi, loc in enumerate(self.rm.points.local):
                if len(loc) >= 8:
                    try:
                        tri = Delaunay(loc)
                        self._link_tri.append((bi, tri, loc[tri.convex_hull.ravel()]))
                    except Exception:
                        pass
        Qh = Q[::max(1, int(np.ceil(len(Q) / 8)))]
        q_full = self.rm.full_q(Qh[:, :7], 0.04)
        R, P = self.rm.fk(q_full)
        posed = []
        for n in range(len(Qh)):
            for bi, tri, verts in self._link_tri:
                posed.append((tri, R[n, bi], P[n, bi], P[n, bi] + verts @ R[n, bi].T))
        if self.checker.attached is not None:
            surface = self.checker.attached.pts_site
            if getattr(self, "_carve_surface", None) is not surface:
                self._carve_surface, self._payload_hull = surface, None
                if len(surface) >= 12 and np.all(np.ptp(surface, axis=0) >= 0.020):
                    try:
                        tri = Delaunay(surface)
                    except QhullError:
                        pass  # An oblique planar surface can span all three axes.
                    else:
                        self._payload_hull = tri, surface[np.unique(tri.convex_hull)]
            if self._payload_hull is not None:
                tri, verts = self._payload_hull
                Rs, ps = self.rm.site_pose(q_full, R, P)
                for rotation, position in zip(Rs, ps):
                    posed.append((tri, rotation, position, position + verts @ rotation.T))
        self.scene.carve_hulls(posed)

    def reobserve(self):
        left_fr, right_fr, wrist_fr = self.capture_triplet()
        if hasattr(self, "motion_v3"):
            self.motion_v3.observe(left_fr, right_fr, wrist_fr)

    def observed_obstacles(self, P, exclude=()):
        """For each query, the nearest measured non-payload surface or calibrated support."""
        near = self.checker.near
        near._labels(self.scene)
        excl = set(int(e) for e in exclude) | set(near.held) | ({self.held} if self.held is not None else set())
        keep = ~np.isin(near.lab, list(excl)) if excl else np.ones(len(near.lab), bool)
        dist = self.scene.plane_distance(P) if self.scene.table_z is not None else np.full(len(P), np.inf)
        names = np.full(len(P), "table", dtype=object)
        if keep.any():
            d, i = cKDTree(near.cloud[keep]).query(P)
            closer = d < dist
            labels = near.lab[keep][i]
            for lab in np.unique(labels[closer]):
                names[closer & (labels == lab)] = self.objects[lab].name if lab in self.objects else "unsegmented surface"
            dist = np.minimum(dist, d)
        return dist, names

    def nearest_obstacle(self, P, exclude=()):
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P):
            return None
        distances, names = self.observed_obstacles(P, exclude)
        k = int(np.argmin(distances))
        best = names[k], float(distances[k])
        excl = set(exclude) | set(self.checker.near.held) | ({self.held} if self.held is not None else set())
        c = self.scene.clearance(P, tuple(excl))
        if float(c.min()) + 0.01 < best[1] - 0.01:
            best = ("unobserved space", max(0.0, float(c.min())))
        return {"object": best[0], "distance_m": round(best[1], 4)}

    def _lift_heights(self, q0, goals, finger):
        if not goals:
            return [self.visual_table_z + 0.32]
        Q = np.array([np.asarray(q0, float)[:7], np.asarray(goals[0], float)[:7]])
        W, att = self.checker.world_points(Q, finger)
        _, ps = self.rm.site_pose(self.rm.full_q(Q, finger))
        hang = W[0][self.checker.pg >= 1]
        if att is not None:
            hang = np.concatenate([hang, att[0]])
        below = float(ps[0][2] - hang[:, 2].min())
        reach = float(np.linalg.norm(hang[:, :2] - ps[0][:2], axis=1).max()) + 0.03
        a, b = ps[0][:2], ps[1][:2]
        lo, hi = np.minimum(a, b) - reach, np.maximum(a, b) + reach
        excl = (self.held,) if self.held is not None else ()
        hmap, org = self.scene.heightmap((lo[0], hi[0]), (lo[1], hi[1]), exclude=excl)
        ij = np.argwhere(np.isfinite(hmap))
        top = self.visual_table_z
        if len(ij):
            xy = np.array(org) + (ij + 0.5) * self.scene.res
            ab = b - a
            tt = np.clip(((xy - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
            dseg = np.linalg.norm(xy - (a + tt[:, None] * ab), axis=1)
            sel = dseg <= reach
            if sel.any():
                top = max(top, float(hmap[ij[sel, 0], ij[sel, 1]].max()))
        need = top + below + 0.035
        cap = self.visual_table_z + 0.68
        base = self.visual_table_z + 0.32
        if need <= base:
            return [base] + ([need] if self.held is not None and base - need > 0.03 else [])
        out = [min(need, cap)]
        if need + 0.08 <= cap:
            out.append(need + 0.08)
        if self.held is None:
            out.append(base)
        return out


class _BoxChecker(Checker):
    boxes = ()

    def point_clearance(self, P, *args, **kw):
        dist = super().point_clearance(P, *args, **kw)
        for lo, hi in self.boxes:
            delta = np.maximum(lo - P, P - hi)
            box_dist = np.linalg.norm(delta.clip(min=0), axis=-1) + np.minimum(delta.max(axis=-1), 0)
            dist = np.minimum(dist, box_dist)
        return dist


class _ReHAMTransit(TraceMotion):
    def _snapshot(self, tag):
        ck = self.h.checker
        snap = build_snapshot(self.h, version_key=self.h.motion_v3.box_revision)
        if not ck.boxes:
            return snap
        occ, labels = snap.occ.copy(), snap.labels.copy()
        for lo, hi in ck.boxes:
            a = np.maximum(self.h.scene.index(lo), 0)
            b = np.minimum(self.h.scene.index(hi) + 1, snap.shape)
            if np.all(a < b):
                region = tuple(slice(i, j) for i, j in zip(a, b))
                occ[region], labels[region] = True, 0
        return replace(snap, occ=occ, labels=labels, unknown=snap.unknown & ~occ)

    def look_unseen(self, at, approach=None):
        return False

    def look(self, snap, look_at):
        return False

    def execute(self, req, resp, snap, grip, finger):
        try:
            result = super().execute(req, resp, snap, grip, finger)
        except BaseException as exc:  # drop-check StageFailure, EpisodeStopped: re-raised unchanged
            if config.on("self_collision_escape"):
                switch_safe(self.h, self._f7_transit_log, req, resp, finger, None, exc)
            raise
        if config.on("self_collision_escape"):
            switch_safe(self.h, self._f7_transit_log, req, resp, finger, result, None)
        if result.status != "done":
            raise StageFailure(result.status, request=req.request_id, detail=result.info)
        return result

    def _f7_transit_log(self, req, resp, finger, result, exc):
        """v9 F7 (PLAN 1.6, F7_DESIGN 2.5): v9_f7_transit for every executed transit, including the ones that raised
        (status "raised:<reason or type>"): d12 minimum and end of the certified path (resp.timed.q with the transit's
        finger), the measured end (rb.q()) and the minimum over the encoder poses up to a stop (result.measured_q). All
        four capped at F7_TRANSIT_CAP_M. Robot model and joint encoders only."""
        h = self.h
        sg = self_escape.guard_of(h)
        T = getattr(resp, "timed", None)
        planned_min = planned_end = measured_min = None
        if T is not None and len(T.q):
            d, _ = sg.distance_many(h.rm.full_q(np.asarray(T.q, dtype=float), finger), cap=F7_TRANSIT_CAP_M)
            planned_min, planned_end = float(d.min()), float(d[-1])
        measured_end = float(sg.distance(h.rb.q(), cap=F7_TRANSIT_CAP_M).d)
        mq = getattr(result, "measured_q", None)
        if mq is not None and len(mq):
            dm, _ = sg.distance_many(np.asarray(mq, dtype=float), cap=F7_TRANSIT_CAP_M)
            measured_min = float(dm.min())
        if exc is None:
            status = str(result.status)
        else:
            status = "raised:" + str(getattr(exc, "reason", None) or type(exc).__name__)
        switch_log(h, "v9_f7_transit", decision="info", request_id=getattr(req, "request_id", None), status=status,
                   planned_min_d=_m5(planned_min), planned_end_d=_m5(planned_end), measured_end_d=_m5(measured_end),
                   measured_min_d=_m5(measured_min))


class ReHAMMotion:
    def __init__(self, harness: ReHAMHarness, bridge: ReHAMProtocol):
        h = self.h = harness
        self.rb, self.bridge = h.rb, bridge
        self.gripper_command = "close" if self.rb.grip_cmd > 0 else "open"
        self.grasp_name = self.close_pose = self.gap_floor = None
        self.gaps = deque(maxlen=5)
        self.frames = ()
        self.box_revision = 0
        self._obstacle_stop = None
        self._held_radius = HELD_MAX_RADIUS
        self._held_span_ref = 0.0
        h.motion_v3 = self
        h.checker = h.planner.ck = _BoxChecker(h.rm, h.scene, h.objects)
        tm = h.tm
        h.tm = _ReHAMTransit(h, tm.mode, tm.svc_cfg["device"], tm.budget_ms, tm.log_dir, tm.cfg)
        h.tm.true_scene_hook = tm.true_scene_hook
        # Denser surface sampler for contact obstacle checks (arm 8 mm, palm 8 mm, finger 4 mm)
        self._contact_model = copy(h.rm)
        self._contact_model.points = h.rm._collision_points(0.008, 0.008, 0.004)
        self.self_guard = DroidSelfCollisionCheck(h.rm)
        if config.on("self_collision_escape"):
            # v9 F7 (PLAN 1.5 R10): holding-hand wrist residual, carried across contact segments
            self._f7_resid = self_escape.WristResidual(config.P_SELF_COLLISION_ESCAPE)
            # DECISIONS D34: the guard's one-time caches at construction, not in the first TRACE term or D26 search
            self_escape.warm_guard(self.self_guard, config.P_SELF_COLLISION_ESCAPE.fine_spacing_m)
        if config.on("limit_pin_escape") and not callable(getattr(self.self_guard, "distance", None)):
            # v9 F9 (F9_DESIGN 2.5, Q15): F9 never runs without its self gate
            raise TypeError("limit_pin_escape needs DroidSelfCollisionCheck.distance")
        h._drop_check = self._transit_grip

    def _disproved_held_surface(self, att, R, p):
        old_world = p + att.model_site @ R.T
        return np.logical_or.reduce([
            depth_disproves_points(fr, old_world, 0.012, occlusion_mask=fr.robot_mask) for fr in self.frames
        ])

    def _update_held_surface(self, att, live, R, p, opening, disproved=None):
        """Fuse an accepted pad observation with the held surface at the capture pose."""
        h = self.h
        old = att.model_site
        if disproved is None:
            disproved = self._disproved_held_surface(att, R, p)
        old_span = np.linalg.norm(np.ptp(old, axis=0))
        live_span = np.linalg.norm(np.ptp(live, axis=0))
        pivot = (disproved.sum() >= 30 and disproved.mean() >= 0.25
                 and len(live) >= 48 and live_span >= 0.65 * old_span)
        width_changed = abs(opening - h.held_width) >= 0.004
        if pivot:
            # Occluded points can belong to the pivoted body if they remain connected to a live return.
            combined = np.concatenate([live, old[~disproved]])
            tree = cKDTree(combined)
            graph = tree.sparse_distance_matrix(tree, 0.010, output_type="coo_matrix")
            _, labels = connected_components(graph, directed=False)
            base = voxel_down(combined[np.isin(labels, labels[:len(live)])], 0.004)
        elif width_changed and len(live) >= 32 and live_span >= 0.75 * old_span:
            base = live
        else:
            base = voxel_down(np.concatenate([old[~disproved], live]), 0.004)
            if len(base) < 16:
                base = voxel_down(np.concatenate([old, live]), 0.004)
        if width_changed:
            h.held_width = opening
        c_pad = np.array([0.0, 0.0, np.mean(h.gripper_geom["pad_z"])])
        radius = np.linalg.norm(base - c_pad, axis=1)
        keep = radius <= HELD_MAX_RADIUS
        base = base[keep]
        self._held_span_ref = max(float(getattr(self, "_held_span_ref", 0.0)),
                                  float(np.linalg.norm(np.ptp(base, axis=0))))
        self._held_radius = float(np.clip(radius[keep].max() + 0.030, 0.080 if pivot else self._held_radius,
                                          HELD_MAX_RADIUS))
        if pivot:
            if wrist := getattr(self, "_wrist_load", None):
                wrist.invalidate("payload_pivot")
            h.log("v3_payload_pivot", previous=len(old), disproved=int(disproved.sum()), live=len(live),
                  retained=len(base), held_radius_m=round(self._held_radius, 4))
        hull = hull_surface_samples(base)
        shape = voxel_down(np.concatenate([base, hull]), 0.005) if len(hull) else voxel_down(base, 0.005)
        return Attached(h.held, shape, float(base[:, 2].min()), base, att.up_site)

    def _observe_held_surface(self, att, live_pts, R, p, opening):
        h = self.h
        live = (live_pts - p) @ R
        disproved = self._disproved_held_surface(att, R, p)
        old_span = float(np.linalg.norm(np.ptp(att.model_site, axis=0)))
        ref_span = max(old_span, float(getattr(self, "_held_span_ref", 0.0)))
        live_span = np.linalg.norm(np.ptp(live, axis=0))
        swing = (disproved.sum() >= 60 and disproved.mean() >= .50 and
                 len(live) >= 64 and live_span >= .65 * old_span)
        if swing:
            # A connected surface that grew beyond the rigid span can include a touching fixture.
            if live_span > 1.20 * ref_span or any(
                obj.signed_clearance(live_pts).min() < .020
                for oid, obj in h.objects.items() if oid != h.held and len(obj.points)
            ):
                return att
        else:
            lo, hi = att.pts_site.min(0) - .025, att.pts_site.max(0) + .025
            outside = live_pts[np.any((live < lo) | (live > hi), axis=1)]
            if len(outside):
                h.scene.clear_disproved_near(self.frames, outside, .020 + h.checker.near.SAMPLING)
                clearance = Checker.point_clearance(h.checker, outside, exclude=(h.held,), unknown=False)
                if not np.all(clearance >= .020):
                    return att
        h.checker.attached = self._update_held_surface(att, live, R, p, opening, disproved=disproved)
        if config.on("limit_escape_v2") and getattr(self, "_payload_cache", None) is not None:
            self._payload_cache["attached"] = h.checker.attached  # F6: the cache follows the refreshed model
        if swing:
            h._clear_held_ghost(R, p, live_pts)
        return h.checker.attached

    def observe(self, left_fr, right_fr, wrist_fr):
        if self.frames and self.frames[0].step == left_fr.step:
            return
        h = self.h
        self.frames = (left_fr, right_fr, wrist_fr)
        att = h.checker.attached
        held_points = None
        if h.held is not None:
            q = left_fr.q
            opening = float(q[7] - q[8] + 2.0 * (h.gripper_geom["pad_inner_open"] - 0.04))
            # v9 F4: a thin grip sits at or below 2 mm by definition; only _gap_event's finger-stop rule releases it.
            if (opening <= 0.002 and config.on("thin_attach") and not getattr(self, "_thin_attached", False)
                    and self.gap_floor is not None and thin_attach.off_stop(opening, h.rm)):
                self._grip_handover(opening)  # Rev 6.6 section F, as in _gap_event (finger still off its stop)
            if opening <= 0.002 and not (config.on("thin_attach") and getattr(self, "_thin_attached", False)):
                self._detach()
                if config.on("limit_escape_v2"):
                    self._forget_payload_cache()
                att = None
                for fr in self.frames:
                    fr.meta.pop("held_box", None)
                    fr.meta.pop("held_mask", None)
        if h.held is not None and att is not None:
            R_obs, p_obs = h.rm.site_pose(q[None])
            R0, p0 = R_obs[0], p_obs[0]
            live_pts = self._pad_component(R0, p0, opening, max_radius=HELD_MAX_RADIUS)
            if len(live_pts) >= 8:
                held_points = live_pts
                if live_pts[:, 2].min() > h.visual_table_z + 0.012:
                    att = self._observe_held_surface(att, live_pts, R0, p0, opening)
            S = att.pts_site
            att_world = p0 + S @ R0.T
            if h.held in h.objects:
                h.objects[h.held].set_points(att_world)
            _set_held_masks(self.frames, R0, p0, S)
        for fr in self.frames:
            h.scene.integrate(
                fr,
                extra_mask=fr.meta.get("held_mask"),
                held_box=fr.meta.get("held_box"),
                held_points=held_points,
            )
        h._remember_free()
        h.carve_robot()
        h._recall_free()
        h.scene.finalize()
        h._rec("on_map", "v3_rgbd")

    def _refresh(self):
        if not self.frames or self.frames[0].step != self.rb.steps:
            self.observe(*self.h.capture_triplet())

    def set_obstacles(self, snapshot):
        if snapshot is None:
            return
        pad = snapshot["clearance_m"]
        self.h.checker.boxes = [
            (np.asarray(b["lower_xyz_m"]) - pad, np.asarray(b["upper_xyz_m"]) + pad)
            for b in snapshot["avoid_boxes"]
        ]
        self.box_revision += 1

    def _payload_world(self):
        att = self.h.checker.attached
        if att is not None:
            R, p = self.rb.eef_pose()
            return p + att.pts_site @ R.T
        return None

    def _object_points(self, name, refs, holding=False):
        """Choose the named observed mask nearest the requested hand/pose in each camera."""
        clouds = []
        txy = self.h.table_xy
        vtz = self.h.visual_table_z
        for fr in self.frames:
            nearest = None
            if name:
                for mask, score in self.h.seg.detect(fr.rgb, name):
                    pts = voxel_down(mask_points(fr, mask, erode=1), 0.004)
                    if len(pts) < 3:
                        continue
                    # Strip any stray tabletop bleed pixels right at z ~ visual_table_z
                    on_table = (
                        (pts[:, 0] >= txy[0] - 0.02)
                        & (pts[:, 0] <= txy[1] + 0.02)
                        & (pts[:, 1] >= txy[2] - 0.02)
                        & (pts[:, 1] <= txy[3] + 0.02)
                        & (pts[:, 2] <= vtz + 0.004)
                    )
                    pts = pts[~on_table]
                    if len(pts) < 3:
                        continue
                    tree = cKDTree(pts)
                    distance = float(tree.query(refs)[0].min())
                    if holding and distance > 0.05:
                        continue
                    if nearest is None or (distance, -score) < nearest[:2]:
                        nearest = (distance, -score, pts)
            if nearest is not None:
                clouds.append(nearest[2])
        if clouds:
            return voxel_down(np.concatenate(clouds), 0.004)
        return np.empty((0, 3))

    @staticmethod
    def _support_planes(points, not_table, hand):
        """Identify broad connected horizontal surfaces below the hand in the full fused view."""
        support = np.zeros(len(points), bool)
        indices = np.flatnonzero(not_table & (points[:, 2] < hand[2] - 0.006))
        if len(indices) < 600:
            return support
        indices = indices[np.argsort(points[indices, 2])]
        z = points[indices, 2]
        band = 0.006
        heights = np.arange(np.floor(z[0] / band), np.ceil(z[-1] / band) + 1) * band
        left, right = np.searchsorted(z, heights - band), np.searchsorted(z, heights + band, side="right")
        counts = right - left
        peaks = np.flatnonzero((counts >= 600) & (counts == ndimage.maximum_filter1d(counts, 3)))
        for k in peaks:
            z_plane = float(np.median(z[left[k]:right[k]]))
            if z_plane >= hand[2] - 0.012:
                continue
            lo = np.searchsorted(z, z_plane - band)
            hi = np.searchsorted(z, z_plane + band, side="right")
            coplanar = points[indices[lo:hi], :2]
            if len(coplanar) < 600 or np.ptp(coplanar, axis=0).max() < 0.35:
                continue
            # Two remote objects at the same height do not make one support plane.
            pitch = 0.012
            cells = np.floor(coplanar / pitch).astype(int)
            origin = cells.min(0) - 1
            cells -= origin
            raster = np.zeros(cells.max(0) + 2, bool)
            raster[tuple(cells.T)] = True
            neighbors = np.ones((3, 3), bool)
            components, _ = ndimage.label(ndimage.binary_dilation(raster, structure=neighbors), structure=neighbors)
            labels = components[tuple(cells.T)]
            enough = np.bincount(labels) >= 600
            far = np.linalg.norm(coplanar - hand[:2], axis=1) >= 0.18
            enough &= np.bincount(labels[far], minlength=len(enough)) >= 200
            for label in np.flatnonzero(enough):
                if np.ptp(coplanar[labels == label], axis=0).max() < 0.35:
                    continue
                sheet = components == label
                slab_idx = np.flatnonzero(not_table & (abs(points[:, 2] - z_plane) <= 0.007))
                slab_xy = np.floor(points[slab_idx, :2] / pitch).astype(int) - origin
                inside = np.all((slab_xy >= 0) & (slab_xy < sheet.shape), axis=1)
                support[slab_idx[inside]] |= sheet[tuple(slab_xy[inside].T)]
        return support

    def _pad_component(self, R, p, opening, max_radius=HELD_MAX_RADIUS, link=0.008, seed_margin=0.008):
        """Measured connected surface through the calibrated pads in the captured views, excluding flat support planes.
        link (linking distance) and seed_margin (around the pads) default to v8's 8 mm; P2's whole-object height
        widens both."""
        geom = self.h.gripper_geom
        all_pts = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in self.frames]), 0.004)
        if len(all_pts) == 0:
            return np.empty((0, 3))
        txy = self.h.table_xy
        vtz = self.h.visual_table_z
        not_table = ~(
            (all_pts[:, 0] >= txy[0] - 0.02)
            & (all_pts[:, 0] <= txy[1] + 0.02)
            & (all_pts[:, 1] >= txy[2] - 0.02)
            & (all_pts[:, 1] <= txy[3] + 0.02)
            & (all_pts[:, 2] <= vtz + 0.006)
        )
        support = self._support_planes(all_pts, not_table, p)

        local_all = (all_pts - p) @ R
        c_pad = np.array([0.0, 0.0, np.mean(geom["pad_z"])])
        visible = (
            (self.h.scene.plane_distance(all_pts) > 0.005)
            & not_table
            & ~support
            & (np.linalg.norm(local_all - c_pad, axis=1) < max_radius)
        )
        candidates, local = all_pts[visible], local_all[visible]
        if len(candidates) == 0:
            return np.empty((0, 3))
        # Account for Robotiq 2F-85 pad forward shift (+0..13.5 mm along +Z_site as jaws close)
        z_lo = geom["pad_z"][0] - 0.008
        z_hi = geom["pad_z"][1] + 0.020
        seed = (
            (np.abs(local[:, 0]) <= 0.5 * opening + seed_margin)
            & (np.abs(local[:, 1]) < geom["pad_y"] + seed_margin)
            & (local[:, 2] >= z_lo)
            & (local[:, 2] <= z_hi)
        )
        if seed.any():
            tree = cKDTree(candidates)
            _, labels = connected_components(tree.sparse_distance_matrix(tree, link, output_type="coo_matrix"))
            return candidates[labels == np.bincount(labels[seed]).argmax()]
        return np.empty((0, 3))

    def _attach(self, name):
        if self.gripper_command != "close" or self.h.held is not None:
            return True
        # v9 F4: a close at or below v8's 2 mm floor attaches only as a certified thin hold (finger off its stop while
        # the hand rose); the payload model then comes from v8's own attach below.
        thin = config.on("thin_attach") and self._thin_hold()
        if config.on("thin_attach") and not thin and getattr(self, "_thin_attached", False):
            # Rev 6.6 section F: a grip handover before any payload model existed (v8 attaches at the transit start)
            # is a hold under F4's thin rule already; model it now instead of refusing the transit.
            thin = True
            self.h.log("v9_f4_handover_attach", object=self.grasp_name or name)
        if not thin and (len(self.gaps) < 5 or min(self.gaps) <= 0.002 or np.ptp(self.gaps) > 0.0008):
            return self.gap_floor is None and self.rb.finger_opening() <= 0.002
        h, (R, p) = self.h, self.rb.eef_pose()
        name = self.grasp_name or name
        opening = self.rb.finger_opening()
        # grip_site is the open-pad midpoint; the Robotiq pads sweep forward by up to 13.5 mm.
        z_pad = float(np.mean(h.gripper_geom["pad_z"])) + 0.0135
        refs = np.array([p, p + z_pad * R[:, 2], p - 0.5 * opening * R[:, 0], p + 0.5 * opening * R[:, 0]])
        pts_sam = self._object_points(name, refs, holding=True)
        pts_pad = self._pad_component(R, p, opening, max_radius=HELD_MAX_RADIUS)
        merged = False
        pts, source = (pts_sam, "SAM") if len(pts_sam) else (pts_pad, "RGBD_pad_component")
        target_oid = h.id_map.get(name)
        exclude = () if target_oid is None else (target_oid,)
        other_models_clear = len(pts_pad) > 0 and all(
            obj.signed_clearance(pts_pad).min() >= 0.020
            for oid, obj in h.objects.items() if oid not in exclude and len(obj.points)
        )
        if len(pts_sam) and len(pts_pad) and cKDTree(pts_sam).query(pts_pad)[0].min() <= 0.015:
            # Collision checks can see the target at both its current and pre-lift poses.
            checker = copy(h.checker)
            checker.free_near = [(np.concatenate((pts_sam, pts_pad)), .012, True)]
            if self.close_pose is not None:
                R_close, p_close = self.close_pose
                origin_sam = p_close + ((pts_sam - p) @ R) @ R_close.T
                checker.free_near.append((origin_sam, .015, True))
            if other_models_clear and np.all(Checker.point_clearance(checker, pts_pad, exclude=exclude,
                                                                     unknown=False) >= 0.020):
                pts, source = voxel_down(np.concatenate((pts_sam, pts_pad)), 0.004), "SAM+RGBD_pad_component"
                merged = True
        if len(pts) < 3:
            if config.on("limit_escape_v2") and self._payload_recall(name, "occluded", thin=thin):
                return True  # F6: payload hidden from every camera while the grip holds
            return self._thin_unmodelled(name, len(pts_sam), len(pts_pad)) if thin else False
        name = name or "held object"
        local = (pts - p) @ R
        c_pad = np.array([0.0, 0.0, np.mean(h.gripper_geom["pad_z"])])
        radius = np.linalg.norm(local - c_pad, axis=1)
        keep = radius <= HELD_MAX_RADIUS
        if keep.sum() < 3:
            if config.on("limit_escape_v2") and self._payload_recall(name, "occluded", thin=thin):
                return True
            return self._thin_unmodelled(name, len(pts_sam), len(pts_pad)) if thin else False
        pts, local = pts[keep], local[keep]
        model_span = float(np.linalg.norm(np.ptp(local, axis=0)))
        span_ref = model_span
        if len(pts_pad) >= 16 and other_models_clear and (
            not len(pts_sam) or cKDTree(pts).query(pts_pad)[0].min() <= 0.015
        ):
            # Before lift, nearby unlabelled returns can veto fusion even when the
            # connected pad surface already measures the full span of the payload.
            pad_local = (pts_pad - p) @ R
            pad_local_kept = pad_local[np.linalg.norm(pad_local - c_pad, axis=1) <= HELD_MAX_RADIUS]
            if len(pad_local_kept) >= 16:
                span_ref = max(model_span, float(np.linalg.norm(np.ptp(pad_local_kept, axis=0))))
        self._held_span_ref = span_ref
        self._held_radius = float(np.clip(radius[keep].max() + 0.03, 0.08, HELD_MAX_RADIUS))
        hull = hull_surface_samples(local)
        pts_cat = np.concatenate([local, hull]) if len(hull) else local
        shape = voxel_down(pts_cat, 0.005)
        obj = ObjectModel(1, name, name, "payload", float(pts[:, 2].min()), held=True)
        obj.set_points(pts)
        h.held, h.held_width, h.objects[1], h.id_map[name] = 1, opening, obj, 1
        if getattr(self, "gap_floor", None) is None or opening < self.gap_floor:
            self.gap_floor = opening
        h.checker.attached = Attached(1, shape, float(local[:, 2].min()), local, R[2].copy())
        if config.on("limit_escape_v2"):
            # F6: kept for this grip (cleared when the fingers open or reach their closed stop)
            self._payload_cache = {"name": name, "attached": h.checker.attached,
                                   "held_radius": self._held_radius, "span_ref": span_ref}
        Rc, pc = self.close_pose if self.close_pose is not None else (R, p)
        origin = pc + local @ Rc.T
        lo, hi = origin.min(0) - HELD_MASK_MARGIN, origin.max(0) + HELD_MASK_MARGIN
        # Keep underlying tabletop/shelf intact when clearing vacated object volume
        if (
            origin[:, 0].mean() >= h.table_xy[0] - 0.02
            and origin[:, 0].mean() <= h.table_xy[1] + 0.02
            and origin[:, 1].mean() >= h.table_xy[2] - 0.02
            and origin[:, 1].mean() <= h.table_xy[3] + 0.02
        ):
            lo[2] = max(lo[2], h.visual_table_z + 0.008)
        else:
            lo[2] = max(lo[2], h.scene.lo[2])
        # These measurements identify the grasped part only at acquisition. Later views
        # already filter the payload before fusion and keep independent history at either pose.
        h._clear_vacated(obj.name, lo, hi, origin)
        h._clear_held_ghost(R, p, pts)
        _set_held_masks(self.frames, R, p, shape)
        h.scene.finalize()
        h.log("v3_attached", object=name, source=source, points=len(pts), gap_mm=round(1e3 * opening, 2),
              sam_points=len(pts_sam), pad_points=len(pts_pad), merged=merged,
              model_extent_m=np.ptp(local, axis=0).round(4).tolist(), held_radius_m=round(self._held_radius, 4))
        if thin:
            self._thin_attached, self._thin_low = True, 0
            self._set_payload_flag(True)
        return True

    # ------------------------------------------------- v9 F6 payload cache across camera occlusion
    def _payload_recall(self, name, why, thin):
        """F6: model the held payload when no camera sees it while the grip holds: the model this harness built for
        the same grip (kept in _payload_cache until the fingers open or reach their closed stop), else, for a hold
        F4 certified, the slab between the pads (the part of the payload the pads touch; the rest of the object is
        unseen and unchecked). False when neither exists: the transit is refused as before (payload_not_visible)."""
        h, (R, p) = self.h, self.rb.eef_pose()
        opening = self.rb.finger_opening()
        cache = getattr(self, "_payload_cache", None)
        if cache is not None:
            att, source = cache["attached"], "cached_model"
            name = cache["name"]
            self._held_radius, self._held_span_ref = cache["held_radius"], cache["span_ref"]
        elif thin:
            geom = h.gripper_geom
            xs = np.linspace(-0.5 * opening, 0.5 * opening, 2)
            ys = np.arange(-geom["pad_y"], geom["pad_y"] + 1e-9, 0.004)
            zs = np.arange(geom["pad_z"][0], geom["pad_z"][1] + 1e-9, 0.004)
            local = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
            att, source = Attached(1, local, float(local[:, 2].min()), local, R[2].copy()), "thin_pad_slab"
            name = name or "held object"
            self._held_radius = float(np.clip(np.linalg.norm(local, axis=1).max() + 0.03, 0.08, HELD_MAX_RADIUS))
            self._held_span_ref = float(np.linalg.norm(np.ptp(local, axis=0)))
        else:
            return False
        world = p + att.model_site @ R.T
        obj = ObjectModel(1, name, name, "payload", float(world[:, 2].min()), held=True)
        obj.set_points(world)
        h.held, h.held_width, h.objects[1], h.id_map[name] = 1, opening, obj, 1
        if getattr(self, "gap_floor", None) is None or opening < self.gap_floor:
            self.gap_floor = opening
        h.checker.attached = att
        _set_held_masks(self.frames, R, p, att.pts_site)
        h.scene.finalize()
        h.log("v9_f6_payload_cache", object=name, source=source, trigger=why, points=len(att.pts_site),
              gap_mm=round(1e3 * opening, 2), thin=bool(thin))
        if thin:
            self._thin_attached, self._thin_low = True, 0
            self._set_payload_flag(True)
        return True

    def _forget_payload_cache(self):
        """F6: the grip ended (fingers opened or closed onto their stop); no later transit may recall its model."""
        self._payload_cache = None

    # ------------------------------------------------- v9 F4 thin_attach (plan §2.4 intent; notes2/f4mask.md §7)
    def _thin_run_read(self, gap):
        """F4: feed one finger reading, with the robot's step counter and grip-site height, to the thin-hold run."""
        run = getattr(self, "_thin_run", None)
        if run is None:
            run = self._thin_run = thin_attach.HoldRun()
        closed = self.gripper_command == "close"
        rm, rb = self.h.rm, self.rb
        z = float(rb.eef_pose()[1][2]) if closed and thin_attach.off_stop(gap, rm) else 0.0
        run.read(getattr(rb, "steps", None), z, gap, rm, closed=closed)
        return run

    def _thin_hold(self):
        """F4: is the current thin-class close a certified hold? Takes the transit-start reading and logs the check."""
        opening = self.rb.finger_opening()
        if opening > config.P_THIN_ATTACH.thin_gap_m:
            return False
        run = self._thin_run_read(opening)
        self.h.log("v9_f4_thin_check", gap_mm=round(1e3 * opening, 4), **run.record())
        return run.certified

    def _thin_unmodelled(self, name, sam_points, pad_points):
        """F4: a certified hold that v8's attach cannot model (too few payload points) stays an empty hand, as in v8."""
        self.h.log("v9_f4_thin_unmodelled", object=name, sam_points=int(sam_points), pad_points=int(pad_points))
        return self.gap_floor is None and self.rb.finger_opening() <= 0.002

    def _set_payload_flag(self, attached):
        """F4: only a certified thin attach lets the robot sample static load at gaps <= 4 mm (droid_sim.py L282)."""
        set_flag = getattr(self.rb, "set_payload_attached", None)
        if set_flag is not None:
            set_flag(bool(attached))

    def _detach(self):
        if wrist := getattr(self, "_wrist_load", None):
            wrist.invalidate("detach", new_grasp=True)
        h = self.h
        if h.held is not None:
            pw = self._payload_world()
            if pw is not None:
                h._forget_free(pw)
            obj = h.objects.pop(h.held, None)
            if obj is not None:
                h.id_map.pop(obj.name, None)
                h.log("v3_detached", object=obj.name)
        h.held = h.held_width = h.checker.attached = self.gap_floor = None
        self._held_radius = HELD_MAX_RADIUS
        self._held_span_ref = 0.0
        if config.on("thin_attach"):
            if getattr(self, "_thin_run", None) is not None:
                self._thin_run.clear()  # a new hold needs a new run (and lift)
            if getattr(self, "_thin_attached", False):
                # The robot goes back to zeroing the load estimate at gaps <= 4 mm.
                self._thin_attached, self._thin_low = False, 0
                self._set_payload_flag(False)

    def _transit_grip(self, robot):
        if reason := self._gap_event(robot.finger_opening()):
            raise StageFailure(reason, measured_gap_mm=round(1000.0 * robot.finger_opening(), 2))
        return False

    def _gap_event(self, gap):
        self.gaps.append(gap)
        if config.on("thin_attach") and self.h.held is None:
            self._thin_run_read(gap)
        if self.gap_floor is not None:
            if config.on("thin_attach") and getattr(self, "_thin_attached", False):
                lost = self._thin_release_read(gap)
            else:
                lost = gap <= 0.002
                if lost and config.on("thin_attach") and thin_attach.off_stop(gap, self.h.rm):
                    self._grip_handover(gap)
                    return None
            if lost or gap >= self.gap_floor + 0.006:
                self._detach()
                if lost and config.on("limit_escape_v2"):
                    self._forget_payload_cache()
                return "grip_lost" if lost else "gap_rise"
            self.gap_floor = min(self.gap_floor, gap)
        return None

    def _thin_release_read(self, gap, **log_extra):
        """v9 F4 release rule: a thin grip sits at or below 2 mm; it is lost once the finger is back at its closed stop
        on release_readings consecutive readings. One finger reading in, True when the hold is lost."""
        self._thin_low = self._thin_low + 1 if thin_attach.at_stop(gap, self.h.rm) else 0
        lost = self._thin_low >= config.P_THIN_ATTACH.release_readings
        if lost:
            self.h.log("v9_f4_thin_release", gap_mm=round(1e3 * gap, 4), readings=self._thin_low, **log_extra)
        return lost

    def _grip_handover(self, gap):
        """v9 F4 grip handover (spec Rev 6.6 section F; M1R finding 1). A hold armed by v8's rule (gap_floor set by a
        close that settled above 2 mm) whose gap then falls to <= 2 mm with the finger still off its closed stop has
        something squeezed between the pads (M1: StackWhiteMugs 241, 14.3 -> 1.65 mm; PutTwoMugs 1226, 17.2 -> 1.62 mm;
        the mug stayed held both times). v8 reported grip_lost; F4's thin rule takes the hold over instead: no detach,
        and from here F4's release rule (release_readings readings at the stop) and v8's gap_rise test govern. The
        payload model, if v8's attach already built one, stays; otherwise the next transit's _attach models it once
        F4 certifies the hold (as for any thin close)."""
        h = self.h
        obj = getattr(h, "objects", {}).get(h.held) if h.held is not None else None
        if wrist := getattr(self, "_wrist_load", None):
            wrist.invalidate("grip_handover")
        h.log("v9_f4_grip_handover", gap_mm=round(1e3 * gap, 4),
              deficit_mrad=round(1e3 * thin_attach.deficit(gap, h.rm), 4),
              object=obj.name if obj is not None else self.grasp_name,
              previous_gap_floor_mm=round(1e3 * self.gap_floor, 2), attached=h.held is not None)
        self._thin_attached, self._thin_low = True, 0
        self._set_payload_flag(True)
        self.gap_floor = min(self.gap_floor, gap)

    def _self_collision(self):
        return self.self_guard.check(self.rb.q())

    def _contact_checker(self):
        h = self.h
        checker = copy(h.checker)
        checker.free_near = None
        if h.held is None and self.gripper_command == "close" and self.rb.finger_opening() > 0.002 and self.frames:
            q = self.frames[0].q
            R, p = h.rm.site_pose(q[None])
            pad_offset = h.gripper_geom["pad_inner_open"] - 0.04
            pts = self._pad_component(R[0], p[0], q[7] - q[8] + 2.0 * pad_offset)
            if len(pts):
                checker.free_near = [(pts, 0.008, True)]
        return checker

    def _contact_clearances(self, checker, exclude, q, finger):
        rm, scene = self._contact_model, self.h.scene
        W = rm.points_world(rm.full_q(q, finger), groups=(0, 1))[0]
        groups = rm.points.group[rm.points.group < 2]
        distances = Checker.point_clearance(checker, W, exclude, unknown=False)
        outside = ~scene.inside(scene.index(W))
        if outside.any():
            distances[outside] = checker.near.distance(W[outside], exclude, free_near=checker.free_near, unknown=False)
        rows = {}
        for group, name in enumerate(("arm", "palm")):
            idx = np.flatnonzero(groups == group)
            k = idx[distances[idx].argmin()]
            rows[name] = (distances[k], W[k], (0.005, 0.003)[group])
            if scene.table_z is not None:
                clearance = scene.plane_distance(W[idx])
                j = int(clearance.argmin())
                rows["plane_" + name] = (clearance[j], W[idx[j]], (0.008, 0.005)[group])
        return rows

    def _contact_obstacle(self, checker, exclude, measured, initial, previous, p):
        for body, (clearance, point, threshold) in measured.items():
            if clearance >= threshold or clearance >= min(initial[body][0], previous[body][0]) - 0.0005:
                continue
            if body.startswith("plane_"):
                witness = support_witness(point, self.h.scene.table_z, self.h.scene.table_xy)
            else:
                cloud, cubes, centers, res, _ = checker.near._structs(exclude, None, checker.free_near, False)
                choices = []
                if cloud is not None:
                    d, i = cloud.query(point)
                    choices.append((d - checker.near.SAMPLING, cloud.data[i]))
                if cubes is not None:
                    _, idx = cubes.query(point, k=min(6, len(centers)))
                    c = centers[np.atleast_1d(idx)]
                    closest = np.clip(point, c - res / 2, c + res / 2)
                    ds = np.linalg.norm(closest - point, axis=1)
                    i = ds.argmin()
                    choices.append((ds[i], closest[i]))
                if not choices:
                    continue
                witness = min(choices, key=lambda choice: choice[0])[1]
            sep = point - witness
            sep_norm = float(np.linalg.norm(sep))
            escape = sep / sep_norm if sep_norm > 1e-9 else np.array([0.0, 0.0, 1.0])
            return {
                "body": body,
                "clearance_m": round(float(clearance), 4),
                "body_point_xyz_m": np.round(point, 4).tolist(),
                "obstacle_xyz_m": np.round(witness, 4).tolist(),
                "actual_xyz_m": np.round(p, 4).tolist(),
                "escape_unit_xyz": np.round(escape, 3).tolist(),
            }
        return None

    @staticmethod
    def _coast_baseline(predicted, coast, previous):
        return {
            body: (
                min(previous[body], coast[body], key=lambda row: row[0])
                if sample[0] > coast[body][0] + 0.0001
                else previous[body]
            )
            for body, sample in predicted.items()
        }

    def _recovery_step(
        self,
        displacement,
        body,
        predict,
        q_zero,
        finger,
        checker,
        exclude,
        limits,
        prev_gap,
        zero_gap,
        initial,
        previous,
        at,
    ):
        scale = np.array([0.005] * 3 + [0.025] * 3)

        def bound(x):
            return np.r_[x[:3] / max(1.0, np.linalg.norm(x[:3])), x[3:] / max(1.0, np.linalg.norm(x[3:]))]

        def sample(x):
            q = predict(scale * x)
            return q, self._contact_clearances(checker, exclude, q, finger)

        target = displacement / scale
        nominal = bound(target)
        coast = self._contact_clearances(checker, exclude, q_zero, finger)
        gradient = np.array([
            (sample(nominal + d)[1][body][0] - sample(nominal - d)[1][body][0]) / 0.06
            for d in 0.03 * np.eye(6)
        ])
        direction = gradient / max(np.linalg.norm(gradient), 1e-12)
        fallback = None
        for length in (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
            x = bound(nominal + length * direction)
            if x @ target <= 0:
                continue
            q, sensed = sample(x)
            gap = np.minimum(q - limits[:, 0], limits[:, 1] - q)
            baseline = np.where(gap > zero_gap + 1e-5, np.minimum(prev_gap, zero_gap), prev_gap)
            if gap.min() <= 0.0 or ((gap < 0.010) & (gap < baseline - 1e-5)).any():
                continue
            reference = self._coast_baseline(sensed, coast, previous)
            if self._contact_obstacle(checker, exclude, sensed, initial, reference, at):
                continue
            if sensed[body][0] >= min(coast[body][0] + 0.00035, sensed[body][2]):
                return scale * x, q
            if fallback is None:
                fallback = scale * x, q
        return fallback

    def _contact_predictor(self, q, posture, bias=None):
        cm = self.h.cm
        q7 = np.asarray(q, float)[:7]
        qd7 = self.rb.joint_vel()[:7]
        R0, p0 = self.rb.eef_pose()
        cached = getattr(self, "_coupling_cache", None)
        _, J = cached[1] if (cached is not None and np.array_equal(cached[0], q)) else cm.coupling(q)
        Jp = J.T @ np.linalg.inv(J @ J.T + (cm.lam ** 2) * np.eye(6))
        null = np.eye(7) - Jp @ J
        tau_load = self.rb.payload_torque

        def target(displacement):
            disp = np.asarray(displacement, dtype=float)
            Rg = rotvec_to_mat(disp[3:]) @ R0
            pg = p0 + disp[:3]
            q_cmd = dls_joint_target(cm.rm, q7, Rg, pg, posture, lam=cm.lam, null_gain=cm.null_gain)
            if bias is not None:
                q_cmd = q_cmd + bias  # F5 escape bias, before the actuator clip as in DroidSimRobot.step(q_bias=)
            return q_cmd

        def applied(displacement):
            return self.rb.actuator_target(target(displacement), tau_load)

        def predict(displacement):
            q_next, _ = cm.predict_joint_step(q7, qd7, applied(displacement), tau_load)
            return q_next

        if config.wrist_mode():
            def clipped(displacement):
                raw = target(displacement)
                lo, hi = cm.rm.limits[:7].T
                u = self.rb.actuator_target(raw, tau_load)
                return (raw <= lo) | (raw >= hi) | (u <= lo) | (u >= hi)

            predict.applied, predict.clipped = applied, clipped
        predict.posture_gain = np.diag(1.0 - cm._phi_ee) @ (cm.null_gain * null)
        return predict

    def _brake_posture(self, q, limits, base, brake, predict, q_zero, moving=False):
        lo, hi = limits.T
        side = np.where(q - lo <= hi - q, 1.0, -1.0)
        gap = np.minimum(q - lo, hi - q)
        step = np.where(brake, np.where(side > 0, hi - 0.15, lo + 0.15), base)
        gain = predict.posture_gain
        coast = q_zero + gain @ (step - base)
        inward = np.minimum(side * self.rb.joint_vel()[:7], 0.0)
        dt = self.h.cm.dt
        acceleration = inward ** 2 / (2.0 * np.maximum(gap - 0.001, 1e-6))
        target = np.maximum(np.minimum(gap, 0.010), gap + dt * inward + 0.5 * dt ** 2 * acceleration)
        if moving and gap.min() >= 0.010 and (gap < 0.022).any():
            target = np.maximum(target, np.where(gap < 0.022, np.minimum(gap + 0.002, 0.022), 0.010))
        if config.on("limit_escape"):
            target = limit_escape.brake_target(gap, target)  # F5: a pinned joint asks 2 mrad inward, not a hold
        if config.on("limit_escape_v2"):
            target = limit_escape.brake_target_v2(gap, target)  # F6: so does any joint within 15 mrad, up to 20 mrad
        need = np.where(brake, target - np.minimum(coast - lo, hi - coast), 0.0)
        j = int(np.argmax(need))
        if need[j] <= 0:
            return step
        g = side[j] * gain[j]
        g = np.where(brake, 0.0, g)
        delta = np.zeros_like(step)
        for _ in range(len(step)):
            free = ((g > 0) & (step + delta < hi - 0.15)) | ((g < 0) & (step + delta > lo + 0.15))
            grad = np.where(free, g, 0.0)
            norm2 = grad @ grad
            left = need[j] - g @ delta
            if left <= 1e-9 or norm2 <= 1e-20:
                break
            delta = np.clip(delta + left / norm2 * grad, lo + 0.15 - step, hi - 0.15 - step)
        change = gain @ delta
        room = np.where(change < 0, coast - lo, hi - coast) - np.minimum(gap, 0.010)
        ratio = np.divide(np.maximum(room, 0.0), np.abs(change), out=np.ones(7), where=np.abs(change) > 1e-12)
        ratio[j] = 1.0
        return step + min(1.0, ratio.min()) * delta

    def _contact(self, candidate, Rg, pg, name):
        """One contact segment (_contact_run). v9 F0 (Rev 6.3.1, scope defect): a gated close that ends unresolved,
        i.e. the gate had retreated but had neither allowed the exit (object stop or empty) nor failed when a guard or
        another exit ended the segment, leaves the same scope memory as an F0 failure. The agent's re-close is then
        gated as after_f0_fail instead of taking v8's close->close path, which returns stable_gap with unmoved fingers
        (post-freeze smoke Rev 6.3: TakeMugs J4 stop mid-probe at step 802, re-close 825-837)."""
        self._f0_gate = None
        self._f6_release = None
        seg = None
        if config.on("self_collision_escape") or config.on("limit_pin_escape"):
            # v9 R7 (PLAN 1.5): every contact run (internal callers included) gets its chassis segment record, also
            # when _contact_run raises (EpisodeStopped, StageFailure pass through unchanged)
            self._f7_segment = None
            self._f9_pin = None
            seg = (str(candidate.get("skill")), int(self.rb.steps))
        wrist = None
        if mode := config.wrist_mode():
            from .wrist_control import WristRecovery
            wrist = getattr(self, "_wrist_load", None)
            if wrist is None:
                wrist = self._wrist_load = WristRecovery(self, mode)
            wrist.begin(candidate["skill"], vars(self).pop("_wrist_candidate", None))
        try:
            result = self._contact_run(candidate, Rg, pg, name)
        except BaseException as exc:
            if wrist is not None:
                switch_safe(self.h, wrist.invalidate, "raised")
                switch_safe(self.h, wrist.close, "raised", self._f9_pin)
            if seg is not None:
                # v9 R7 (PLAN 1.7, step 5.2 (k)): through switch_safe, so not even a failing record helper can replace
                # the EpisodeStopped / StageFailure that propagates here
                switch_safe(self.h, self._chassis_segment_log, seg, None, exc)
            raise
        if wrist is not None:
            pin = self._f9_pin
            if pin is not None and pin.retry_worsened and result[1] not in (
                    "joint_limit", "robot_self_collision", "obstacle_clearance", "wrist_force_jump",
                    "grip_lost", "gap_rise"):
                # A caller ending the segment before the next command cannot turn
                # the provisional response into an arrival or lose the joint stop.
                result = False, "joint_limit", pin._stop("worsened", self.rb.q())
            wrist.close(result[1], pin)
        if self._f6_release is not None:
            # F6: the segment's hand orientation was released near a joint limit (move_relative, null quaternion)
            ok, why, detail = result
            drift = float(np.linalg.norm(rot_err(self.rb.eef_pose()[0], self._f6_release["R_entry"])))
            result = ok, why, dict(detail, orientation_released_rad=_round(drift, 3))
            self.h.log("v9_f6_orientation_release", steps=self._f6_release["steps"],
                       joints=sorted(self._f6_release["joints"]), drift_rad=round(drift, 4), ok=ok, reason=why)
        self._f6_release = None
        pin = getattr(self, "_f9_pin", None) if seg is not None else None
        if pin is not None and pin.engaged:
            # v9 F9 (PLAN 1.5 R7, F9_DESIGN 2.7): the pin fields on every return of a segment where F9 engaged
            ok, why, detail = result
            result = ok, why, dict(detail, **pin.fields())
        if seg is not None:
            switch_safe(self.h, self._chassis_segment_log, seg, result, None)   # v9 R7: never replaces the result
        gate, self._f0_gate = self._f0_gate, None
        if gate is not None and gate.retreating and gate.exit_kind is None and not gate.failed:
            gap = self.rb.finger_opening()
            self._f0_failed_gap = gap
            self.h.log("v9_f0_cut", reason=result[1], gap_mm=round(1e3 * gap, 2),
                       entry_gap_mm=round(1e3 * gate.entry_gap, 2), **gate.describe())
        if gate is not None and gate.retreating and config.on("protocol_feedback"):
            # P1 close_check (spec B4, M1R finding 4): what the gated close established; feedback only, the control
            # flow and the reason are F0's (a fail is still segment_stall).
            ok, why, detail = result
            result = ok, why, dict(detail, close_check=_close_check(gate),
                                   hand_backed_off_mm=_round(1e3 * gate.measured_rise(self.rb.eef_pose()[1]), 1))
        return result

    def _contact_run(self, candidate, Rg, pg, name):
        rb, skill = self.rb, candidate["skill"]
        wrist = getattr(self, "_wrist_load", None) if config.wrist_mode() else None
        close_gate = f0_event = f0_scope = None
        # v9 F7 (R9): the finger command before this segment (sweep test only; read only when F7 is on, v8 may not have
        # set it yet)
        grip_before = getattr(self, "gripper_command", None) if config.on("self_collision_escape") else None
        if skill == "set_gripper":
            if config.on("close_gate"):
                # v9 F0 (plan §2.0, close_gate.py): a close that starts from an open gripper must see the fingers close
                # before stable_gap; after a pin retreat, only an object stop confirmed by the probe rise or an empty
                # close may return it (Rev 6.3). The scope adds the re-close of a still-open gripper to v8's
                # open->close command test (round-2 loophole fix).
                if candidate["gripper"] == "close":
                    f0_tip, f0_gap0 = TipAdvance.of(getattr(self.h, "rm", None)), rb.finger_opening()
                    f0_scope = gate_scope(self.gripper_command, f0_gap0, f0_tip, getattr(self, "_f0_failed_gap", None))
                else:
                    self._f0_failed_gap = None
            if wrist and candidate["gripper"] == "close" and self.gripper_command != "close":
                wrist.invalidate("new_close", new_grasp=True)
            self.gripper_command = candidate["gripper"]
            self.gaps.clear()
            if self.gripper_command == "open":
                self._detach()
                self.grasp_name = self.close_pose = None
                if config.on("limit_escape_v2"):
                    self._forget_payload_cache()
            elif self.gap_floor is None:
                self.grasp_name, self.close_pose = name, rb.eef_pose()
        grip = 1.0 if self.gripper_command == "close" else -1.0
        start, errors, stable = rb.steps, deque(maxlen=22), 0
        still_steps = 0
        entry_R, entry_p = rb.eef_pose()
        if f0_scope is not None:
            close_gate = CloseMotionGate(f0_gap0, entry_p, entry_R[:, 2], f0_tip, scope=f0_scope)
            self._f0_gate = close_gate
            if f0_scope != "open_command":
                self.h.log("v9_f0_gate", scope=f0_scope, entry_gap_mm=round(1e3 * f0_gap0, 2))
        chord = pg - entry_p
        chord_len = float(np.linalg.norm(chord))
        direction = chord / max(chord_len, 1e-12)
        p_set = entry_p.copy()
        reversing = False
        contact_steps = 0
        band_steps = 0  # F2: v8's force band (1.5-18 N) on f_corr; marks the hand constrained, never sets the command
        force, _ = rb.wrench()
        force0 = force.copy()
        limits = self.h.rm.limits[:7]
        moving = skill not in ("wait", "set_gripper")
        # F6: a move_relative whose orientation the agent left null may turn the hand to keep a joint off its limit
        orient_free = (moving and skill == "move_relative" and candidate.get("quaternion_wxyz") is None
                       and config.on("limit_escape_v2"))
        R_entry_goal = Rg
        last_stop, self._obstacle_stop = self._obstacle_stop, None
        emergency_braking = False
        nearing_pinned = 0
        pin = None  # v9 F9 (PLAN 1.5 S1): the segment's ContactPin; F7's preview reads pin.biased (R2)
        if config.on("limit_pin_escape"):
            applied0 = getattr(rb, "last_q_applied", None)
            pin = self._f9_pin = limit_pin.ContactPin(
                config.P_LIMIT_PIN_ESCAPE, limits, skill, moving, self._f9_log, self._pin_detail,
                jac_fn=self._pin_jacobian,
                offset0=None if applied0 is None else np.asarray(applied0, float)[:7] - np.asarray(rb.q(), float)[:7])
        # v9 F2 (plan §2.2): two-phase leash for moving contact segments of the empty hand. None keeps the v8 law, and
        # so does a hand that holds an object (an attached payload, or fingers closed but stopped above v8's 2 mm
        # shut gap): the payload's static sag |C F| (5.8 mm for 0.5 kg at pose A) is outside the one-step prediction
        # (droid_sim learns payloads on certified transit steps only), larger than half of F2's 5-6 mm lead (the
        # progress test would read it as a touch) and than the 2 mm free arrival tolerance (M0 Isaac: post-grasp
        # moves stall without v8's force band).
        f2 = None
        if moving and config.on("contact_leash"):
            if self.h.held is not None or (self.gripper_command == "close" and rb.finger_opening() > 0.002):
                if hasattr(self.h, "log"):
                    self.h.log("v9_f2_off_holding", skill=skill, gap_mm=round(1e3 * rb.finger_opening(), 2),
                               attached=self.h.held is not None)
            else:
                f2 = contact_leash.F2Contact(self.h.cm, entry_p, chord_len)
        self._f2_segment = f2
        if wrist:
            from .wrist_control import CHECKS as wrist_checks
        if wrist and (not moving or f2 is not None or wrist.obs is None):
            # Non-moving commands are never additional recovery opportunities.
            # Their actual steps will expire evidence via the observer clock.
            wrist = None

        def joint_preview(predict, q_zero, zero_gap):
            scale = nominal_fraction
            q_pred = predict(scale * displacement)
            pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
            nearing = (prev_gap >= 0.010) & (pred_gap < 0.008)
            pinned_joint = None
            if nearing.any():
                dq = q_pred - q_zero
                bound = np.where(dq < 0, limits[:, 0] + 0.010, limits[:, 1] - 0.010)
                ratio = np.divide(bound - q_zero, dq, out=np.zeros(7), where=np.abs(dq) > 1e-12)
                scale *= np.clip(ratio[nearing].min(), 0.0, 1.0)
                q_pred = predict(scale * displacement)
                pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
                if moving and scale * (ep + 0.05 * er) < 0.0002:
                    pinned_joint = int(np.flatnonzero(nearing)[np.argmin(ratio[nearing])])
            joint_baseline = np.where(pred_gap > zero_gap + 1e-5, np.minimum(prev_gap, zero_gap), prev_gap)
            blocked = (pred_gap < 0.010) & (pred_gap < joint_baseline - 1e-5)
            return scale, q_pred, pred_gap, blocked, pinned_joint

        def joint_stop(j, pred_gap):
            detail = {
                "joint": j + 1,
                "q": round(float(q_before[j]), 4),
                "margin_rad": round(float(prev_gap[j]), 4),
                "predicted_margin_rad": round(float(pred_gap[j]), 4),
            }
            if config.on("protocol_feedback"):
                detail.update(self._limit_direction(q_full, j))  # P1 (spec B6): which limit, which hand motion
            return False, "joint_limit", detail

        if moving:
            def remaining(R, p):
                return np.r_[(pg - p) / 0.005, rot_err(Rg, R) / 0.1]

            reversing = last_stop is not None and last_stop[0] == start and remaining(entry_R, entry_p) @ last_stop[1] < 0
            checker = self._contact_checker()
            exclude = (self.h.held,) if self.h.held is not None else ()
            q = rb.q()
            finger = float(np.clip((q[7] - q[8]) / 2.0, -0.005, 0.04))
            initial = previous = self._contact_clearances(checker, exclude, q[:7], finger)

            def check_obstacle(at, q_pred, q_zero, q_measured=None, baseline=None):
                nonlocal checker, initial, previous
                while True:
                    if baseline is None:
                        predicted = self._contact_clearances(checker, exclude, q_pred, finger)
                        coast = self._contact_clearances(checker, exclude, q_zero, finger)
                        baseline = self._coast_baseline(predicted, coast, previous)
                    observed = (
                        predicted
                        if q_measured is None
                        else self._contact_clearances(checker, exclude, q_measured, finger)
                    )
                    detail = self._contact_obstacle(checker, exclude, observed, initial, baseline, at)
                    if not detail or (self.frames and self.frames[0].step == rb.steps):
                        return detail, observed, baseline
                    self._refresh()
                    checker = self._contact_checker()
                    previous = self._contact_clearances(checker, exclude, q_before, finger)
                    initial = {body: min(initial[body], row, key=lambda r: r[0]) for body, row in previous.items()}
                    baseline = None

        f7 = None
        if config.on("self_collision_escape"):
            # v9 F7 (PLAN 1.5 S2/S3, F7_DESIGN 2.3 (a), R9, R10): replaces v8's pre-check. A moving skill is never
            # refused here (its steps are judged by the preview); a set_gripper that changes the finger command is
            # refused only when its finger sweep enters the band from outside the zone or worsens an in-zone clearance.
            f7 = self._f7_segment = self._f7_guard(skill)
            if kind := f7.start(rb.q(), self._f7_finger_target(candidate, grip_before)):
                return False, "robot_self_collision", self._f7_feedback(f7, rb.q(), self_escape.self_stop_name(kind))
        elif why := self._self_collision():
            return False, why, {}
        f7_ratchet_logged = False
        while True:
            R, p = rb.eef_pose()
            if close_gate is not None:
                gap_now = rb.finger_opening()
                f0_events = close_gate.update(rb.steps - start, gap_now, p)
                if close_gate.retreating:
                    # Pinned: keep closing while the hold target retreats along -approach so that the fingertips stay
                    # a clearance above the support; in probe mode the hand keeps rising until the gap shows an object
                    # stop (orientation unchanged).
                    pg = close_gate.target()
                for f0_event in f0_events:
                    self._f0_log(f0_event, close_gate, rb.steps - start, gap_now, pg)
                f0_event = "fail" if "fail" in f0_events else None
                if f0_event == "fail":
                    self._f0_failed_gap = gap_now
            dp, dr = pg - p, rot_err(Rg, R)
            ep, er = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            q_full = rb.q()
            pose_singular = False
            coupling_sv, jac_sv = 1.0, 1.0
            vr_norm, g_p = 0.0, 0.0
            er_par, er_perp = float(er), float(er)
            J_cur = None
            if moving and hasattr(self.h.cm, "coupling"):
                A_cur, J_cur = self.h.cm.coupling(q_full)
                self._coupling_cache = (q_full.copy(), (A_cur, J_cur))
                M_pos = np.eye(3) - A_cur[:3, 3:] @ A_cur[3:, :3]
                _, s_m, vt_m = np.linalg.svd(M_pos)
                coupling_sv, w_p = float(s_m[-1]), vt_m[-1]
                pos_sv = float(np.linalg.svd(J_cur[:3], compute_uv=False)[-1])
                jac_sv = float(np.linalg.svd(J_cur, compute_uv=False)[-1])
                pose_singular = (not reversing) and coupling_sv < 0.05 and pos_sv > 0.05
                if pose_singular:
                    v_r = A_cur[3:, :3] @ w_p
                    vr_norm = float(np.linalg.norm(v_r))
                    g_p = float(w_p @ (A_cur[:3, 3:] @ v_r))
                    if vr_norm > 1e-6:
                        v_r_hat = v_r / vr_norm
                        er_par = abs(float(dr @ v_r_hat))
                        er_perp = float(np.linalg.norm(dr - (dr @ v_r_hat) * v_r_hat))
            if pin is not None:
                # v9 F9 (PLAN 1.5 L1, O4): no F9 bias until this step's pre-step stages one; after freeing, force0
                # takes only the freed joint's own drive-torque wrench change (narrow rebase)
                pin.begin_step()
                if pin.rebase:
                    force0 = pin.rebased_force0(force0, q_full, getattr(rb, "last_q_applied", None))
            df = force - force0
            f_ext = float(np.linalg.norm(df))
            if pin is not None and pin.armed():
                pass  # v9 F9 (PLAN 1.5 L2): contact-band freeze while armed (the drive torque reads as a hand wrench)
            elif f2 is not None:
                # F2 touch = blocked: the hand made <= half of the controller-predicted progress; count consecutive
                # touch steps. v8's force band (1.5-18 N on 2 steps, chord >= 10 mm) still marks the hand constrained
                # (v8's arrival tolerance and stall test: an empty hand pushing or dragging something may end deflected
                # sideways) but never sets the command: no v8 contact law, no 5 -> 9 mm growth (M0 Isaac: a free
                # reversal ran 29 steps of that leash at 3.1 cm/s). It reads the velocity-compensated f_corr: the raw
                # reading carries the observer's free-motion term (~40 N per m/s, 1.0-1.5 N at F2's free speed).
                J_f2 = J_cur if hasattr(self.h.cm, "coupling") else None
                contact_steps = f2.sense(q_full, rb.joint_vel(), J_f2, df)
                band_steps = band_steps + 1 if chord_len >= 0.010 and 1.5 <= f2.f_corr <= 18.0 else 0
                f2.band(band_steps >= 2)
            elif moving and chord_len >= 0.010 and 1.5 <= f_ext <= 18.0:
                contact_steps += 1
            else:
                contact_steps = 0
            e_along = float(dp @ direction)
            e_lat = float(np.linalg.norm(dp - e_along * direction))
            constrained = contact_steps >= (2 if f2 is None else config.P_CONTACT_LEASH.constrained_steps) or band_steps >= 2
            free_arrived = ep <= 0.002 and er <= 0.04
            singular_free_arrived = (
                pose_singular and vr_norm > 1e-6 and ep <= 0.002 and er_perp <= 0.04 and er_par <= 0.65
            )
            constrained_arrived = (
                constrained
                and abs(e_along) <= 0.002
                and e_lat <= min(0.020, 0.35 * chord_len)
                and (er <= 0.08 or (pose_singular and vr_norm > 1e-6 and er_perp <= 0.08 and er_par <= 0.75))
            )
            n = rb.steps - start
            stable = stable + 1 if free_arrived or singular_free_arrived or constrained_arrived else 0
            if skill == "wait" and n >= candidate["max_steps"]:
                return True, "wait_elapsed", {}
            if skill == "set_gripper":
                still_steps = still_steps + 1 if np.abs(rb.joint_vel()[:7]).max() < 0.06 else 0
            if f0_event == "fail":
                # F0: the retreat did not free the fingers (unmoved n_relief steps in), or the probe found no object
                # stop (target clamped at rise_cap, or no rise, for n_relief steps). Same reason and fields as a v8
                # set_gripper stall, so execute() and the queue handle it the same way.
                return False, "segment_stall", {"position_error_m": ep, "orientation_error_rad": er}
            # F0: no stable_gap exit (nor v8 stall count) while a gated close has not seen the fingers move.
            if skill == "set_gripper" and n >= (12 if grip > 0 else 8) and (close_gate is None or close_gate.moved):
                gap_stable = len(self.gaps) == 5 and np.ptp(self.gaps) <= 0.0008
                compliant_rest = still_steps >= 2 and ep <= 0.015 and er <= 0.10
                if gap_stable and (stable >= 2 or compliant_rest):
                    f0_hold = False
                    if close_gate is not None:
                        # F0: after a retreat, stable_gap only once the probe confirmed an object stop or the fingers
                        # closed empty; a close whose tips are still at their entry height starts the retreat here.
                        f0_hold, f0_event = close_gate.exit_blocked(n, gap_now, p)
                        if f0_event is not None:
                            pg = close_gate.target()
                            dp = pg - p
                            ep = float(np.linalg.norm(dp))
                            self._f0_log(f0_event, close_gate, n, gap_now, pg, at="stable_gap")
                    if not f0_hold:
                        if grip > 0 and min(self.gaps) > 0.002:
                            self.gap_floor = min(self.gaps)
                        if close_gate is not None:
                            self._f0_failed_gap = None
                            if close_gate.retreating:
                                # The grasp happened at the retreated pose: vacated-volume origin for _attach.
                                self.close_pose = (R, p)
                                self._f0_log("released", close_gate, n, gap_now, pg)
                        return True, "stable_gap", {}
                if gap_stable and stable == 0:
                    errors.append(ep + 0.05 * er)
                    if len(errors) == errors.maxlen and errors[0] - min(errors) < 0.0008:
                        return False, "segment_stall", {"position_error_m": ep, "orientation_error_rad": er}
                else:
                    errors.clear()
            if moving:
                info = {"position_error_m": float(ep), "orientation_error_rad": float(er)}
                if stable >= 2:
                    if constrained_arrived and not (free_arrived or singular_free_arrived):
                        info["lateral_deflection_m"] = round(e_lat, 4)
                    if er > (0.08 if constrained else 0.04):
                        info["singularity_relaxed_rad"] = round(er_par, 4)
                    return True, "arrived", info
                er_stall = er_perp if (pose_singular and vr_norm > 1e-6) else er
                errors.append((max(0.0, e_along) + 0.25 * e_lat if constrained else ep) + 0.05 * er_stall)
                if len(errors) == errors.maxlen and errors[0] - min(errors) < 0.0008:
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    reason = "segment_stall"
                    if coupling_sv < 0.02 or jac_sv < 0.015:
                        reason = "kinematic_reach_limit"
                        info.update(jacobian_sigma_min=round(jac_sv, 5), coupling_min_sv=round(coupling_sv, 5))
                    return False, reason, dict(
                        info,
                        entry_xyz_m=entry_p.tolist(),
                        target_xyz_m=pg.tolist(),
                        actual_xyz_m=p.tolist(),
                        progress_along_target_m=float((p - entry_p) @ direction),
                        force_change_world_N=df.tolist(),
                    )
            q_before = q_full[:7]
            prev_gap = np.minimum(q_before - limits[:, 0], limits[:, 1] - q_before)
            posture_base = np.clip(rb.posture, limits[:, 0] + 0.15, limits[:, 1] - 0.15)
            posture_home = posture_base
            relief = f7_home = None  # f7_home: q_zero_home when the step carries relief (L12a), else q_zero is it
            relief_applied = 0.0
            if f7 is not None and moving and f7.P.relief_rad > 0.0:
                # v9 F7 (PLAN 1.5 L4, R5, R8): inside the zone, the null-space relief posture becomes the step's
                # posture base (moving skills only, ReliefRatchet active); the brake composes on it, L11a gates it.
                # DECISIONS D1 revised: built, off by default (relief_rad 0.0 never reaches this block)
                relief = f7.relief(q_full, J_cur if J_cur is not None else self.h.cm.coupling(q_full)[1],
                                   self.h.cm.lam)
                if relief is not None:
                    posture_base = relief
                    emergency_home = emergency_braking
                elif f7.relief_skip == "ratchet" and not f7_ratchet_logged:
                    f7_ratchet_logged = True
                    switch_safe(self.h, self._f7_ratchet_log, f7, q_full)
            posture_step = posture_base
            predict = self._contact_predictor(q_full, posture_base)
            q_zero = predict(np.zeros(6))
            # v9 F7 (DECISIONS D27.1): F7's coast reference is the plain prediction, zero hand displacement on
            # posture_home with no brake, relief or F5 / F6 / F9 bias: this q_zero when no relief is carried (a
            # relieved step takes the relief gate's home one below). v8's checks keep their own coast.
            f7_coast = q_zero if (f7 is not None and relief is None) else None
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            brake = (prev_gap < 0.04) | (zero_gap < 0.015)
            if pin is not None and pin.active():
                # v9 F9 (PLAN 1.5 L6, hygiene m1): v8's segment-sticky flag from the full mask first, then the F9
                # joint leaves the brake (no J1/J3 null-space swing while F9 drives it)
                flag, brake = pin.l6(brake, prev_gap, zero_gap)
                emergency_braking |= flag
            if brake.any():
                emergency_braking |= bool(((prev_gap < 0.010) & (zero_gap < 0.0)).any())
                base_predict, base_zero = predict, q_zero
                posture_step = self._brake_posture(
                    q_before, limits, posture_base, brake, base_predict, base_zero, moving=moving
                )
                predict = self._contact_predictor(q_full, posture_step)
                q_zero = predict(np.zeros(6))
                zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            rot_cap = 0.025 if prev_gap.min() < 0.04 else 0.1
            # F2 switches to the contact law on the touch step itself; v8 waits for two contact steps.
            contact_law = constrained if f2 is None else f2.touch
            if contact_law:
                dp_rem = pg - p_set
                step_scale = min(1.0, 0.005 / max(np.linalg.norm(dp_rem), 1e-10))
                p_set = p_set + step_scale * dp_rem
                lead = p_set - p
                lead_along = (lead @ direction) * direction
                lead_perp = lead - lead_along
                lateral_cap = 0.004 if f2 is None else config.P_CONTACT_LEASH.lateral_cap_m
                lead = lead_along + lead_perp * min(1.0, lateral_cap / max(np.linalg.norm(lead_perp), 1e-10))
                min_obs = min(previous["arm"][0], previous["palm"][0])
                if f2 is not None:
                    # F2 blocked hand: L_contact = min(5 mm, 22 N / K), no 5 -> 9 mm growth. v8's 5 mm near
                    # obstacles or joint limits stays as an upper bound.
                    pos_leash = f2.contact_leash(lead, direction)
                    if min_obs < 0.012 or prev_gap.min() < 0.030:
                        pos_leash = min(pos_leash, 0.005)
                else:
                    pos_leash = (
                        0.005
                        if (min_obs < 0.012 or prev_gap.min() < 0.030)
                        else min(0.009, 0.005 + 0.001 * (contact_steps - 1))
                    )
                disp_p = lead * min(1.0, pos_leash / max(np.linalg.norm(lead), 1e-10))
                p_set = p + disp_p
                rot_lim = 0.04 if f_ext >= 3.0 else rot_cap
                rot_scale = min(1.0, 0.005 / max(ep, 1e-10), rot_lim / max(er, 1e-10))
                disp_r = rot_scale * dr
                displacement = np.r_[disp_p, disp_r]
                fraction = 1.0
            else:
                # F2 replaces v8's 5 mm lead by the free-phase lead (L_contact for chords < 10 mm).
                lead_m = 0.005 if f2 is None else f2.free_lead(p, pg, dp, ep, direction)
                if close_gate is not None and close_gate.retreating:
                    # F0: the retreat runs on its own per-step lead (v8's set_gripper hold lead), with or without F2.
                    lead_m = config.P_CLOSE_GATE.retreat_lead_m
                fraction = min(1.0, lead_m / max(ep, 1e-10), rot_cap / max(er, 1e-10))
                displacement = np.r_[dp, dr]
                p_set = p.copy()
            if pose_singular and g_p > 0.2:
                cmd_0 = fraction * displacement
                cmd_p, cmd_r = cmd_0[:3], cmd_0[3:]
                opposing = float(w_p @ (A_cur[:3, 3:] @ cmd_r))
                if ep <= 0.003 or (w_p @ cmd_p) * opposing < 0:
                    alpha = np.clip(1.0 - coupling_sv / 0.05, 0.0, 1.0)
                    cmd_r = cmd_r - alpha * (opposing / g_p) * v_r
                    displacement = np.r_[cmd_p, cmd_r]
                    fraction = 1.0
            nominal_fraction = fraction
            fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
            if orient_free and J_cur is not None and (toward := limit_escape.release_joints(prev_gap, pred_gap)).any():
                # F6 (orientation release): the nominal step drives a joint within 15 mrad closer to its limit. Drop the
                # orientation tracking toward the entry orientation and turn the hand so that joint moves inward; the
                # goal orientation follows the turn (no pull back), within 0.30 rad of the entry orientation.
                command0 = fraction * displacement
                turn = limit_escape.relief_rotation(J_cur, config.P_CONTACT_LEASH.lam, q_before, limits, command0,
                                                    toward, rot_cap)
                if turn is not None:
                    R_turned = rotvec_to_mat(turn) @ R
                    if np.linalg.norm(rot_err(R_turned, R_entry_goal)) <= config.P_LIMIT_ESCAPE_V2.release_rot_max_rad:
                        kept = displacement, nominal_fraction
                        displacement, nominal_fraction = np.r_[command0[:3], turn], 1.0
                        trial = joint_preview(predict, q_zero, zero_gap)
                        if trial[3].any():
                            displacement, nominal_fraction = kept
                        else:
                            fraction, q_pred, pred_gap, blocked, pinned = trial
                            Rg = R_turned
                            if self._f6_release is None:
                                self._f6_release = {"R_entry": R_entry_goal, "steps": 0, "joints": set()}
                            self._f6_release["steps"] += 1
                            self._f6_release["joints"].update(int(j) + 1 for j in np.flatnonzero(toward))
            # F5: a joint pinned at its limit gets an inward command bias when the nominal step would not free it; the
            # preview is redone with it, so the checks below see the command the robot will get.
            q_bias = limit_escape.escape_bias(q_before, limits, prev_gap, pred_gap) if config.on("limit_escape") else None
            if q_bias is not None:
                nominal_gap = pred_gap
                predict = self._contact_predictor(q_full, posture_step, q_bias)
                q_zero = predict(np.zeros(6))
                zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
                fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
                if hasattr(self.h, "log"):
                    self.h.log("v9_f5_escape_bias", skill=skill, joints=(np.flatnonzero(q_bias) + 1).tolist(),
                               bias_rad=q_bias.round(4).tolist(), margin_rad=prev_gap.round(5).tolist(),
                               nominal_predicted_margin_rad=nominal_gap.round(5).tolist(),
                               predicted_margin_rad=pred_gap.round(5).tolist())
            if relief is not None:
                # v9 F7 relief gate (PLAN 1.5 L11a/L12a, R8): the relief is a command, judged against the unrelieved
                # step of the same hand command (cap, scene and joint clauses); q_zero_home is that step's coast
                gate = self._f7_relief_gate(
                    f7, q_full, limits, prev_gap, posture_home, q_bias, moving, displacement, joint_preview, checker,
                    exclude, (relief, posture_step, predict, q_zero, zero_gap, brake, fraction, q_pred, pred_gap,
                              blocked, pinned))
                emergency_braking = emergency_home or gate["home"]["emergency"]  # v8's flag, from v8's coast
                (posture_base, posture_step, predict, q_zero, zero_gap, brake, fraction, q_pred, pred_gap, blocked,
                 pinned) = gate["state"]
                relief_applied = gate["applied"]
                f7_coast = gate["home"]["base_zero"]  # D27.1: posture_home, before the brake and the bias
                if relief_applied > 0.0:
                    f7_home = gate["home"]["q_zero"]
                if gate["base"] is not None:  # the legacy brake retry composes on the posture that is sent
                    base_predict, base_zero = gate["base"]
                switch_log(self.h, "v9_f7_relieved", **gate["log"])
            f9_home = None  # v9 F9 (PLAN 1.5 L12a, R8): q_zero_home of an F9-biased step (else q_zero is it)
            f9_predict0 = None  # v9 F9 (DECISIONS D47): the step's predictor without F9's bias (F5's bias kept)
            if wrist and (pin.retry_worsened or (n == 0 and blocked.sum() == 1)):
                # A new contact's first force difference is zero, and the empty-hand F2
                # branch is excluded above. Rebuild only L6/L7/L11 if the original
                # preview actually stopped. Keep the ordinary preview for attribution.
                retry = pin.retry_worsened
                j = pin.j if retry else int(np.flatnonzero(blocked)[0])
                kind = "worsened" if retry else "start"
                eligible = j + 1 in pin.P.wrist_joints
                clear = (eligible and not pose_singular and not constrained and not contact_law
                         and not orient_free and relief is None and J_cur is not None
                         and coupling_sv >= wrist_checks.min_coupling and jac_sv >= wrist_checks.min_jacobian
                         and not np.delete(blocked, j).any() and wrist.scene_clear(checker, exclude, q_full))
                ordinary = dict(scale=float(fraction), nominal=float(nominal_fraction),
                                displacement=displacement.tolist(), posture=posture_step.tolist(),
                                current=q_before.tolist(), qd=rb.joint_vel()[:7].tolist(),
                                q_full=q_full.tolist(), brake=brake.tolist(), base=posture_base.tolist(),
                                tau=np.asarray(rb.payload_torque).tolist() if hasattr(rb, "payload_torque") else None,
                                predicted=q_pred.tolist(), coast=q_zero.tolist(), margin=prev_gap.tolist(),
                                blocked=blocked.tolist(), bias=None if q_bias is None else q_bias.tolist())
                levels = wrist.propose(kind, j, q_full, J_cur, displacement, fraction, nominal_fraction,
                                       np.r_[dp, dr], clear, ordinary) if eligible else []
                if levels and not retry:
                    # No mutable F2, F7 or grip state advances in this alternative.
                    alt_brake = brake.copy()
                    alt_brake[j] = False
                    alt_step = posture_base
                    if alt_brake.any():
                        alt_step = self._brake_posture(q_before, limits, posture_base, alt_brake,
                                                       base_predict, base_zero, moving=True)
                    alt = self._contact_predictor(q_full, alt_step)
                    az = alt(np.zeros(6))
                    ag = limit_pin.margins(az, limits)
                    trial = joint_preview(alt, az, ag)
                    ab = (limit_escape.escape_bias(q_before, limits, prev_gap, trial[2])
                          if config.on("limit_escape") else None)
                    if not np.array_equal(ab, q_bias):
                        # Do not silently change another escape command in a second preview.
                        wrist.log("refuse", joint=j + 1, reason="f5_changed")
                        levels = []
                    else:
                        if ab is not None:
                            alt = self._contact_predictor(q_full, alt_step, ab)
                            az = alt(np.zeros(6))
                            ag = limit_pin.margins(az, limits)
                            trial = joint_preview(alt, az, ag)
                        posture_step, brake = alt_step, alt_brake
                        predict, q_zero, zero_gap = alt, az, ag
                        fraction, q_pred, pred_gap, blocked, pinned = trial
                if levels:
                    pin.arm_recovery(q_before, j, pin.P.levels_rad.index(levels[0]))
                    wrist.tentative = True
                elif retry:
                    return False, "joint_limit", pin._stop("worsened", q_before)
            if pin is not None and pin.active() and moving:
                # v9 F9 (PLAN 1.5 L12, F9_DESIGN 2.5 item 4, O2/O5/O8): intent, bias, the predictor and joint_preview
                # redone with the total bias (F5 + F9), the G1/G2 gates; G0 is check_obstacle at L15 against
                # q_zero_home. Armed: a decline or a refusal is v8's stop (no step); hold: a refused bias is dropped.
                j9 = pin.j
                v_j = self._pin_joint_rate(J_cur, q_full, j9, pin.s, fraction * displacement)
                act, b9 = pin.next_bias(v_j)
                if act == "decline":
                    return pin.deferred("declined", v_j=v_j)
                if act == "release":
                    pin.release(b9, prev_gap[j9])
                else:
                    f9 = np.zeros(7)
                    f9[j9] = pin.s * b9
                    total = f9 if q_bias is None else q_bias + f9
                    saved = (predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked, pinned)
                    predict = self._contact_predictor(q_full, posture_step, total)
                    q_zero = predict(np.zeros(6))
                    zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
                    fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
                    numbers = {}
                    if blocked.any():
                        refused = pin.refuse("joint_preview", "one_step", None, None, None, bias=b9)
                    else:
                        finger9 = float(np.clip((q_full[7] - q_full[8]) / 2.0, -0.005, 0.04))
                        refused, numbers = self._pin_gates(pin, checker, exclude, finger9, q_full, q_pred, saved[4],
                                                           fraction * displacement, R, p, posture_step, total, q_bias,
                                                           b9)
                    if wrist and wrist.tentative:
                        if not refused:
                            ok_load, why_load = wrist.check(pin, q_full, J_cur, np.r_[dp, dr],
                                                              fraction * displacement, predict, q_pred, b9)
                            if not ok_load:
                                refused = why_load
                        if refused:
                            wrist.log("refuse", joint=j9 + 1, reason=refused)
                            wrist.obs.refuse(j9, refused)
                    if refused is not None and pin.armed():
                        return pin.deferred("refused", refused_by=refused, v_j=v_j)
                    if refused is not None:  # hold: drop the bias, v8's command this step
                        (predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked, pinned) = saved
                        pin.release("gate:" + refused, prev_gap[j9])
                    else:
                        pin.stage(b9, dict(numbers, nominal_pred_margin_rad=float(saved[5][j9]),
                                           pred_margin_rad=float(pred_gap[j9])))
                        f9_home = f7_home if f7_home is not None else self._f7_compose(
                            q_full, limits, prev_gap, posture_home, q_bias, moving)["q_zero"]
                        f9_predict0 = saved[0]
                        q_bias = total
            escape_args, escape_kw = ((), {}) if q_bias is None else ((q_bias,), {"q_bias": q_bias})
            if moving and blocked.any():
                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                return joint_stop(j, pred_gap)
            command = fraction * displacement
            if moving:
                finger = float(np.clip((q_full[7] - q_full[8]) / 2.0, -0.005, 0.04))
                q_home = f9_home if f9_home is not None else f7_home
                detail, _, baseline = check_obstacle(p, q_pred, q_zero if q_home is None else q_home)
                if detail and pin is not None and pin.biased:
                    # v9 F9 (F9_DESIGN 2.5 item 5, O7, O8): G0 refused the biased step against q_zero_home; never the
                    # legacy brake retry or _recovery_step (F9's gates did not preview their alternatives)
                    refused = pin.refuse("obstacle_preview", "one_step", detail.get("clearance_m"), None, None,
                                         refused_by="obstacle")
                    if pin.armed():
                        return pin.deferred("refused", refused_by=refused)
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    return False, "obstacle_clearance", dict(detail, **pin.fields())
                if detail and f7_home is not None:
                    # v9 F7 (R8; NOTES step 1 part B, deviation): a relieved step that fails the obstacle check
                    # against the home coast is never sent; the relief is dropped and the unrelieved step is judged
                    # exactly as v8 judges it (legacy brake retry, recovery and stops below see no relief)
                    home = gate["home"]
                    posture_base, posture_step, predict, q_zero, zero_gap, brake = (
                        posture_home, home["step"], home["predict"], home["q_zero"], home["zero_gap"], home["brake"])
                    base_predict, base_zero = home["base_predict"], home["base_zero"]
                    fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
                    relief_applied, f7_home = 0.0, None
                    switch_log(self.h, "v9_f7_relieved", **dict(gate["log"], decision="info", relief_scale=0.0,
                                                                dropped_by="obstacle"))
                    if blocked.any():
                        j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                        return joint_stop(j, pred_gap)
                    command = fraction * displacement
                    detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                if detail and brake.any():
                    legacy_step = self._brake_posture(q_before, limits, posture_base, brake, base_predict, base_zero)
                    if not np.array_equal(posture_step, legacy_step):
                        legacy_predict = self._contact_predictor(q_full, legacy_step, *escape_args)
                        legacy_zero = legacy_predict(np.zeros(6))
                        legacy_gap = np.minimum(legacy_zero - limits[:, 0], limits[:, 1] - legacy_zero)
                        scale, q_trial, trial_gap, blocked, trial_pin = joint_preview(
                            legacy_predict, legacy_zero, legacy_gap
                        )
                        if not blocked.any() and trial_gap.min() > 0.0:
                            trial_hit, _, trial_baseline = check_obstacle(p, q_trial, legacy_zero)
                            if not trial_hit:
                                posture_step, predict, q_zero, zero_gap = (
                                    legacy_step,
                                    legacy_predict,
                                    legacy_zero,
                                    legacy_gap,
                                )
                                fraction, q_pred, pred_gap, pinned = scale, q_trial, trial_gap, trial_pin
                                command, detail, baseline = fraction * displacement, trial_hit, trial_baseline
                if detail and (reversing or (emergency_braking and brake.any())) and fraction > 0:
                    alternative = self._recovery_step(
                        command,
                        detail["body"],
                        predict,
                        q_zero,
                        finger,
                        checker,
                        exclude,
                        limits,
                        prev_gap,
                        zero_gap,
                        initial,
                        previous,
                        p,
                    )
                    if alternative is not None:
                        command, q_pred = alternative
                        detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                        pinned = None
                if detail:
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    return False, "obstacle_clearance", detail
                if f7 is not None:
                    f7_nearing = nearing_pinned  # v9 F7 (D32): the count before this step; a brake-scaled step recounts
                nearing_pinned = nearing_pinned + 1 if pinned is not None else 0
                if nearing_pinned >= 4:
                    return joint_stop(pinned, pred_gap)
                if f7 is not None:
                    # v9 F7 (PLAN 1.5 L16, F7_DESIGN 2.3 (c), R1-R3, R9, R10; DECISIONS D27): the last gate before
                    # rb.step judges the final composed command against the plain coast f7_coast. enter_zone is
                    # scaled with the composed predictor (never an F9-biased step, R2), with the joint rule and the
                    # obstacle check (v8's coast) re-run on the scaled step (R3); every other stop refuses the step.
                    coast = q_zero if f7_home is None else f7_home
                    f9_biased = bool(pin is not None and pin.biased)
                    verdict = f7.preview(q_full, q_pred, f7_coast, relief_rad=relief_applied)
                    f7_judged = None
                    if (verdict in self_escape.F7_STOPS and not f9_biased and f7_home is None
                            and not np.array_equal(posture_step, posture_base)
                            and np.array_equal(command, fraction * displacement)):
                        # v9 F7 (DECISIONS D32): v8's brake composition is active and F7 would scale or refuse the
                        # composed step. First the largest brake fraction alpha (posture_base + alpha (posture_step -
                        # posture_base), bisection to 1/16, alpha 0 included) at which F7 allows the full hand command;
                        # else, on enter_zone, F7's hand-scale search on the unbraked step (alpha 0); else the stop
                        # below, judged and logged on the composed step. v8's joint rule (joint_preview), check_obstacle
                        # and the post-step checks run on whatever step is sent: a step they refuse ends as v8 decides.
                        # Not for a relieved step, nor for a command v8's _recovery_step chose (on the braked
                        # predictor); never for an F9-biased step (R2).
                        f7_judged = f7.keep()
                        info = dict(trigger=verdict, d_full=f7.d_pred, d_plain=f7.d_plain, gaps_before=prev_gap,
                                    gaps_full=pred_gap, brake_joints=brake)
                        alpha, tried = self._f7_brake_search(
                            f7, q_full, f7_coast, relief_applied,
                            lambda a: self._f7_brake_alpha(q_full, posture_base, posture_step, a, escape_args,
                                                           joint_preview, limits))
                        hand = None
                        if alpha is not None or tried[0.0][1] == "enter_zone":
                            a = 0.0 if alpha is None else alpha
                            (posture_a, predict_a, q_zero_a, zero_gap_a, fraction_a, q_pred_a, pred_gap_a, blocked_a,
                             pinned_a) = tried[a][0]
                            f7.adopt(q_full, q_pred_a, f7_coast, relief_rad=relief_applied)
                            d_alpha_full = f7.d_pred
                            command_a = fraction_a * displacement
                            if alpha is None:
                                # D32.3: F7's hand-scale search (enter_zone) on the unbraked step; R3's joint rule
                                hand = f7.scale(lambda s: predict_a(s * command_a))
                                if hand >= f7.P.min_scale:
                                    command_a = hand * command_a
                                    q_pred_a = predict_a(command_a)
                                    pred_gap_a = np.minimum(q_pred_a - limits[:, 0], limits[:, 1] - q_pred_a)
                                    joint_baseline = np.where(pred_gap_a > zero_gap_a + 1e-5,
                                                              np.minimum(prev_gap, zero_gap_a), prev_gap)
                                    blocked_a = (pred_gap_a < 0.010) & (pred_gap_a < joint_baseline - 1e-5)
                            if alpha is not None or hand >= f7.P.min_scale:
                                (posture_step, predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked,
                                 pinned, command) = (posture_a, predict_a, q_zero_a, zero_gap_a, fraction_a, q_pred_a,
                                                     pred_gap_a, blocked_a, pinned_a, command_a)
                                f7_stop = None
                                if blocked.any():
                                    j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                                    f7_stop = joint_stop(j, pred_gap)
                                else:
                                    detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                                    if detail:
                                        self._obstacle_stop = rb.steps, remaining(R, p)
                                        f7_stop = False, "obstacle_clearance", detail
                                    else:
                                        nearing_pinned = f7_nearing + 1 if pinned is not None else 0
                                        if nearing_pinned >= 4:
                                            f7_stop = joint_stop(pinned, pred_gap)
                                f7.brake_scaled(a, hand_scale=hand, d_alpha_full=d_alpha_full, gaps_sent=pred_gap,
                                                joint_blocked=f7_stop is not None and f7_stop[1] == "joint_limit",
                                                obstacle_stop=f7_stop is not None and f7_stop[1] == "obstacle_clearance",
                                                **info)
                                if f7_stop is not None:
                                    return f7_stop
                                verdict = "brake_scaled"
                        if verdict != "brake_scaled":
                            f7.put(f7_judged)
                            f7.last.update(brake_search=True, **({} if hand is None else {"scale": hand}))
                    if verdict == "enter_zone" and not f9_biased and f7_judged is None:
                        scale = f7.scale(lambda s: predict(s * command))
                        if scale >= f7.P.min_scale:
                            command = scale * command
                            q_pred = predict(command)
                            pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
                            joint_baseline = np.where(pred_gap > zero_gap + 1e-5, np.minimum(prev_gap, zero_gap),
                                                      prev_gap)
                            blocked = (pred_gap < 0.010) & (pred_gap < joint_baseline - 1e-5)
                            if blocked.any():
                                f7.scaled(scale, joint_blocked=True)
                                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                                return joint_stop(j, pred_gap)
                            detail, _, baseline = check_obstacle(p, q_pred, coast)
                            f7.scaled(scale, obstacle_stop=bool(detail))
                            if detail:
                                self._obstacle_stop = rb.steps, remaining(R, p)
                                return False, "obstacle_clearance", detail
                            verdict = "scaled"
                    if verdict in self_escape.F7_STOPS:
                        stop = f7.stop(verdict, f9_biased=f9_biased)
                        if f9_biased:  # v9 F9 (R2, O7): F7 refused the biased step; no v9_f9_bias
                            pin.refuse("f7_preview", "one_step", f7.d_pred, None, None, refused_by="f7")
                        return False, "robot_self_collision", self._f7_feedback(f7, q_full, stop, d_pred=f7.d_pred)
                if contact_law:
                    p_set = p + command[:3]
                if f2 is not None:
                    f2.commanded(p, command[:3], contact_law)
            if f7 is not None and not moving:
                # v9 F7 (PLAN 1.5 L16, hold site; hygiene m4; DECISIONS D27.4): wait / set_gripper, the composed hold
                # judged against the plain hold f7_coast; no scaling (the hold target is fixed), so enter_zone stops too
                f9_biased = bool(pin is not None and pin.biased)
                verdict = f7.preview(q_full, q_pred, f7_coast)
                if (verdict in self_escape.F7_STOPS and not f9_biased
                        and not np.array_equal(posture_step, posture_base)):
                    # v9 F7 (DECISIONS D32.5): a brake-driven hold drift: the largest brake fraction alpha at which F7
                    # allows the hold (alpha 0 = the plain hold); none: the stop below, on the composed hold. v8 has no
                    # pre-step joint check for holds; its post-step hold rule runs on the sent step (its zero_gap).
                    f7_judged = f7.keep()
                    info = dict(trigger=verdict, d_full=f7.d_pred, d_plain=f7.d_plain, gaps_before=prev_gap,
                                gaps_full=pred_gap, brake_joints=brake)
                    alpha, tried = self._f7_brake_search(
                        f7, q_full, f7_coast, 0.0,
                        lambda a: self._f7_brake_alpha(q_full, posture_base, posture_step, a, escape_args,
                                                       joint_preview, limits))
                    if alpha is not None:
                        (posture_step, predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked,
                         pinned) = tried[alpha][0]
                        command = fraction * displacement
                        f7.adopt(q_full, q_pred, f7_coast)
                        f7.brake_scaled(alpha, d_alpha_full=f7.d_pred, gaps_sent=pred_gap, **info)
                        verdict = "brake_scaled"
                    else:
                        f7.put(f7_judged)
                        f7.last["brake_search"] = True
                if verdict in self_escape.F7_STOPS:
                    stop = f7.stop(verdict, f9_biased=f9_biased)
                    return False, "robot_self_collision", self._f7_feedback(f7, q_full, stop, d_pred=f7.d_pred)
            if pin is not None and pin.biased:
                # v9 F9 (PLAN 1.5 L18, O7): every gate passed, the bias is sent. D47: with the residual hold law, the
                # same command's one-step prediction without F9's bias, for the residual measured after the step
                pin.sent(prev_gap[pin.j], q_pred0=f9_predict0(command)
                         if pin.P.hold_residual and f9_predict0 is not None else None)
            if wrist:
                wrist.stage(pin, q_full, command, predict, f9_predict0,
                            free=not (constrained or contact_law or pose_singular or contact_steps or band_steps))
                pin.retry_worsened = False
            try:
                rb.step(rotvec_to_mat(command[3:]) @ R, p + command[:3], grip=grip, posture=posture_step, **escape_kw)
            finally:
                if brake.any() or posture_base is not posture_home:  # F7 (R5): the relief never outlives its step
                    rb.posture = posture_home
                    if hasattr(rb, "ctrl"):
                        rb.ctrl.update_initial_joints(posture_home)
            if f2 is not None:
                # Prediction for the lag test and the applied target for the observer-bias model (harness's own command).
                f2.after_step(q_before, q_pred, getattr(rb, "last_q_applied", None), getattr(rb, "last_tau_load", None))
            if f7 is None:
                if why := self._self_collision():
                    return self._guard_stop(False, why, {})
            else:
                # v9 F7 (PLAN 1.5 L21/L22, R10, F7_DESIGN 2.3 (d)): the wrist residual learns the sent step's one-step
                # error while the hand holds (reset otherwise); then the measured check replaces v8's self check
                self._f7_resid.update(rb.q()[:7], q_pred, holding=self.h.held is not None or (
                    self.gripper_command == "close" and rb.finger_opening() > 0.002))
                if kind := f7.measured(rb.q()):
                    return self._guard_stop(False, "robot_self_collision",
                                            self._f7_feedback(f7, rb.q(), self_escape.self_stop_name(kind)))
            q_after = rb.q()[:7]
            gap = np.minimum(q_after - limits[:, 0], limits[:, 1] - q_after)
            if moving:
                blocked = (gap <= 0.001) | ((gap < 0.01) & (gap < prev_gap - 1e-5))
            else:
                blocked = (gap < 0.0) | ((gap < 0.01) & (gap < np.minimum(prev_gap, zero_gap) - 1e-5))
            if config.on("limit_escape") and (freed := blocked & limit_escape.released(prev_gap, gap)).any():
                blocked = blocked & ~freed  # F5: a joint at its limit that this step moved away from it may go on
                if hasattr(self.h, "log"):
                    self.h.log("v9_f5_release", skill=skill, joints=(np.flatnonzero(freed) + 1).tolist(),
                               margin_rad=gap[freed].round(6).tolist(),
                               previous_margin_rad=prev_gap[freed].round(6).tolist(), stopped=bool(blocked.any()))
            if pin is not None:
                # v9 F9 (PLAN 1.5 L24): detection, escalation, hold and waiver checks after v8's rule and F5's release
                retry_kw = {}
                if wrist:
                    retry_kw = wrist.commit(pin, rb.q(), checker, exclude, force, blocked)
                blocked, pin_stop = pin.post_step(q_after, gap, prev_gap, blocked, getattr(rb, "last_q_applied", None),
                                                  onset=lambda: rb.wrench()[0] - force, **retry_kw)
                if pin_stop is not None:
                    return self._guard_stop(False, "joint_limit", pin_stop)
            if blocked.any():
                j = int(np.argmin(np.where(blocked, gap, np.inf)))
                detail = {
                    "joint": j + 1,
                    "q": round(float(q_after[j]), 4),
                    "margin_rad": round(float(gap[j]), 4),
                }
                if config.on("protocol_feedback"):
                    detail.update(self._limit_direction(q_after, j))  # P1 (spec B6)
                if pin is not None:
                    detail.update(pin.fields())  # v9 F9 (PLAN 1.5 L25): empty when F9 never engaged
                return self._guard_stop(False, "joint_limit", detail)
            if moving:
                q_home = f9_home if f9_home is not None else f7_home
                detail, measured, _ = check_obstacle(rb.eef_pose()[1], q_pred, q_zero if q_home is None else q_home,
                                                     q_after, baseline)
                if detail:
                    self._obstacle_stop = rb.steps, remaining(*rb.eef_pose())
                    return self._guard_stop(False, "obstacle_clearance", detail)
                previous = measured
            new_force, _ = rb.wrench()
            jump = float(np.linalg.norm(new_force - force))
            if jump > 25.0:
                return self._guard_stop(False, "wrist_force_jump", {"delta_force_N": float(jump)})
            force = new_force
            if why := self._gap_event(rb.finger_opening()):
                return False, why, {}

    def _guard_stop(self, ok, why, detail):
        """A post-step guard (self-collision, joint_limit, obstacle_clearance, wrist_force_jump) ends the contact
        segment after its step ran, before _gap_event. v9 F4 (Rev 6.3): that step's finger reading still feeds the
        thin-hold run, as _gap_event would have, so the next segment's first reading continues the run (no step-counter
        gap) and its rise is kept. Only the run is read: v8's gap history and grip-loss tests are untouched."""
        if config.on("thin_attach") and self.h.held is None:
            self._thin_run_read(self.rb.finger_opening())
        return ok, why, detail

    # ------------------------------------------------- v9 P1 execution feedback (spec Rev 6.6 section B)
    def _limit_direction(self, q, j):
        """P1 (spec B6, M1R finding 5): for a joint_limit stop of arm joint j at configuration q, the limit it is at
        (the nearer one at q[j]) and the hand motion that drives it further in. Row j of the damped pseudo-inverse
        J^T (J J^T + lam^2 I)^-1 of the grip-site Jacobian (world frame, linear rows first; harness's robot model, joint
        encoders only) is joint j's rate per unit hand twist; signed toward the limit, each 3-block is normalised."""
        rm = self.h.rm
        q = np.asarray(q, dtype=float)
        lo, hi = rm.limits[j]
        upper = hi - q[j] < q[j] - lo
        J = rm.jacobian(q[None])[0]
        lam = config.P_CONTACT_LEASH.lam
        row = (1.0 if upper else -1.0) * (J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6)))[j]
        return {"limit": "upper" if upper else "lower",
                "hand_motion_toward_limit": {"translation_dir": _unit(row[:3]), "rotation_axis": _unit(row[3:])}}

    # ------------------------------------------------- v9 F9 limit_pin_escape (PLAN rev 2 step 3)
    def _f9_log(self, name, **fields):
        switch_log(self.h, name, **fields)

    def _f9_segment_log(self, pin, result, exc):
        """v9_f9_segment (PLAN R7): joint, outcome, reason ("raised:<reason or type>" when _contact_run raised),
        max_bias_rad, biased_steps, episodes."""
        reason = ("raised:" + str(getattr(exc, "reason", None) or type(exc).__name__)) if exc is not None \
            else str(result[1])
        switch_log(self.h, "v9_f9_segment", decision="info", reason=reason, **pin.segment_fields())

    def _pin_detail(self, q, j):
        """F9: v8's post-step joint_limit stop fields of joint j at q (joint, q, margin_rad; P1's limit direction when
        on), exactly as the v8 stop builds them."""
        q = np.asarray(q, float)[:7]
        limits = self.h.rm.limits[:7]
        detail = {"joint": j + 1, "q": round(float(q[j]), 4),
                  "margin_rad": round(float(min(q[j] - limits[j, 0], limits[j, 1] - q[j])), 4)}
        if config.on("protocol_feedback"):
            detail.update(self._limit_direction(q, j))
        return detail

    def _pin_jacobian(self, q):
        """F9 (O3, O4): the grip-site Jacobian (6, 7) at q (robot model)."""
        return self.h.rm.jacobian(np.asarray(q, float)[None])[0]

    def _pin_joint_rate(self, J, q_full, j, s, command):
        """F9 intent v_j (F9_DESIGN 1.3): the commanded inward rate of joint j (rad/step) for the step command, row j of
        J^T (J J^T + lam^2 I)^-1 with the controller model's lam (P1's _limit_direction row)."""
        if J is None:
            J = self.h.cm.coupling(q_full)[1]
        return limit_pin.joint_rate(J, self.h.cm.lam, j, s, command)

    def _pin_clearances(self, checker, exclude, Q, finger, unknown):
        """F9 G1/G2 scene values of configurations Q: checker.clearance(..., exact=True, unknown=unknown), group ->
        (len(Q),): observed geometry only (unknown False, F9_DESIGN Q14) or unknown space counted (O2)."""
        if checker is None:
            return {}
        return checker.clearance(np.asarray(Q, float), exclude, finger=finger, exact=True, unknown=unknown)

    def _pin_self_distance(self, q7, q_full):
        """F9 self band value of an arm configuration with the measured fingers: d12 capped at self_cap_m
        (self_escape.preview_clearance(...).d, F7's pure utility; used with F7 off too)."""
        P = config.P_LIMIT_PIN_ESCAPE
        return float(self_escape.preview_clearance(self.self_guard, q7, float(q_full[7]), cap=P.self_cap_m).d)

    def _pin_payload_self(self, checker, Q, q_full):
        """F9 O5 (physics m5): per configuration, the distance (m) from the held payload's points (attached.pts_site
        at the grip-site pose) to the 12 mm samples of panda_link0-5; None without an attached payload."""
        att = getattr(checker, "attached", None)
        if att is None or len(getattr(att, "pts_site", ())) == 0:
            return None
        rm, sg = self.h.rm, self.self_guard
        Qf = rm.full_q(np.asarray(Q, float)[:, :7], float(q_full[7]))
        R, Pp = rm.fk(Qf)
        Rs, ps = rm.site_pose(Qf, R, Pp)
        links = [b for b in (rm.body_names.index(f"panda_link{k}") for k in range(6)) if b in sg.samples]
        out = []
        for i in range(len(Qf)):
            pay = ps[i] + np.asarray(att.pts_site, float) @ Rs[i].T
            pts = np.concatenate([Pp[i, b] + sg.samples[b] @ R[i, b].T for b in links])
            out.append(float(cKDTree(pts).query(pay, k=1)[0].min()))
        return np.asarray(out)

    def _pin_settle(self, q_full, Rc, pc, posture, bias, P):
        """F9 G2 (F9_DESIGN 2.5): the harness's own command loop held at the commanded pose, q <- predict_joint_step(q,
        qd, actuator_target(dls_joint_target(q, Rc, pc, posture) + bias, tau_load), tau_load) for settle_steps steps
        from the measured state (the controller model's lam / null_gain, the model's own load estimate), i.e. the
        "excess load vanishes" asymptote. Returns q at settle_samples."""
        cm, rb = self.h.cm, self.rb
        q = np.asarray(q_full, float)[:7].copy()
        qd = np.asarray(rb.joint_vel(), float)[:7].copy()
        tau = rb.payload_torque
        out = []
        for k in range(1, int(P.settle_steps) + 1):
            q_cmd = dls_joint_target(cm.rm, q, Rc, pc, posture, lam=cm.lam, null_gain=cm.null_gain)
            if bias is not None:
                q_cmd = q_cmd + bias
            q, qd = cm.predict_joint_step(q, qd, rb.actuator_target(q_cmd, tau), tau)
            if k in P.settle_samples:
                out.append(np.asarray(q, float).copy())
        return out

    def _pin_hand_shift(self, q_a, q_b):
        """F9 (v9_f9_bias.hand_shift_settle_m): grip-site distance between two arm configurations; None without a
        site model."""
        rm = self.h.rm
        if not hasattr(rm, "site_pose") or not hasattr(rm, "full_q"):
            return None
        _, pa = rm.site_pose(rm.full_q(np.asarray(q_a, float)[None, :7], 0.04))
        _, pb = rm.site_pose(rm.full_q(np.asarray(q_b, float)[None, :7], 0.04))
        return float(np.linalg.norm(pa[0] - pb[0]))

    def _pin_gates(self, pin, checker, exclude, finger, q_full, q_pred, q_pred0, command, R, p, posture, bias, bias0,
                   b):
        """F9 G1 + G2 (F9_DESIGN 2.5; PLAN O2, O5) on a biased step: the now / one-step / settle (with and without F9's
        bias) values of every observed scene group and plane row (G1 not for arm / palm: G0 is check_obstacle), the self
        band, the payload / finger / palm groups with unknown space counted (O2: refused below need and below the
        unbiased command's value - scene_tol_m) and the held payload against links 0-5 (O5). Returns (refused_by or
        None, the numbers of v9_f9_bias)."""
        P = pin.P
        q_full = np.asarray(q_full, float)
        Rc, pc = rotvec_to_mat(command[3:]) @ R, p + command[:3]
        S_b = self._pin_settle(q_full, Rc, pc, posture, bias, P)
        S_0 = self._pin_settle(q_full, Rc, pc, posture, bias0, P)
        ns = len(S_b)
        Q = np.vstack([q_full[:7], q_pred, *S_b, *S_0, q_pred0])

        def split(c):
            c = np.asarray(c, float)
            return float(c[0]), float(c[1]), c[2:2 + ns], c[2 + ns:2 + 2 * ns], float(c[-1])

        C = self._pin_clearances(checker, exclude, Q, finger, False)
        D = np.array([self._pin_self_distance(q, q_full) for q in Q])
        num = {"clear_now_m": {}, "clear_one_step_m": {}, "clear_settle_m": {}, "clear_settle_nobias_m": {}}
        for g, c in C.items():
            now, one, sb, s0, _ = split(c)
            num["clear_now_m"][g], num["clear_one_step_m"][g] = limit_pin.m5(now), limit_pin.m5(one)
            num["clear_settle_m"][g], num["clear_settle_nobias_m"][g] = limit_pin.m5(sb.min()), limit_pin.m5(s0.min())
        d_now, d_one, d_sb, d_s0, _ = split(D)
        num.update(self_now_m=limit_pin.m5(d_now), self_one_step_m=limit_pin.m5(d_one),
                   self_settle_m=limit_pin.m5(d_sb.min()),
                   hand_shift_settle_m=limit_pin.m5(self._pin_hand_shift(S_b[-1], S_0[-1])) if ns else None)
        for g, need in tuple(P.scene_needs_m) + (("self", P.self_band_m),):
            c = D if g == "self" else C.get(g)
            if c is None:
                continue
            tol = P.self_tol_m if g == "self" else P.scene_tol_m
            now, one, sb, s0, _ = split(c)
            if g not in ("arm", "palm") and one < need and one < now - tol:             # G1
                return pin.refuse(g, "one_step", one, need, now, bias=b), num
            ref = min(now, float(s0.min()))
            if sb.min() < need and sb.min() < ref - tol:                                 # G2 (load vanishes)
                return pin.refuse(g, "settle", float(sb.min()), need, ref, bias=b), num
        needs = dict(P.scene_needs_m)
        U = self._pin_clearances(checker, exclude, Q, finger, True)                     # O2: unknown counted
        for g in ("payload", "finger", "palm"):
            c = U.get(g)
            if c is None:
                continue
            now, one, sb, s0, one0 = split(c)
            if one < needs[g] and one < one0 - P.scene_tol_m:
                return pin.refuse(g, "one_step", one, needs[g], one0, refused_by="unknown_" + g, bias=b), num
            if sb.min() < needs[g] and sb.min() < float(s0.min()) - P.scene_tol_m:
                return pin.refuse(g, "settle", float(sb.min()), needs[g], float(s0.min()),
                                  refused_by="unknown_" + g, bias=b), num
        PS = self._pin_payload_self(checker, Q, q_full)                                 # O5: payload vs links 0-5
        if PS is not None:
            now, one, sb, s0, _ = split(PS)
            need = P.payload_self_need_m
            if one < need and one < now - P.self_tol_m:
                return pin.refuse("payload_self", "one_step", one, need, now, refused_by="payload_self", bias=b), num
            ref = min(now, float(s0.min()))
            if sb.min() < need and sb.min() < ref - P.self_tol_m:
                return pin.refuse("payload_self", "settle", float(sb.min()), need, ref, refused_by="payload_self",
                                  bias=b), num
        return None, num

    # ------------------------------------------------- v9 F7 self_collision_escape (PLAN rev 2 step 1, part B)
    def _chassis_segment_log(self, seg, result=None, exc=None):
        """v9 R7 (PLAN 1.5): the chassis switches' record of one contact run, on the normal path (result) and when
        _contact_run raised (exc). Never raises (switch_safe); a no-op when the switches are off (seg is None).
        F9: v9_f9_segment when the segment's ContactPin engaged; F7: v9_f7_segment."""
        if seg is None:
            return
        pin = getattr(self, "_f9_pin", None)
        if pin is not None and pin.engaged:
            switch_safe(self.h, self._f9_segment_log, pin, result, exc)
        if config.on("self_collision_escape"):
            switch_safe(self.h, self._f7_segment_log, seg, result, exc)

    def _f7_segment_log(self, seg, result, exc):
        """v9_f7_segment (PLAN step 1 events): skill, the run's step range seg_first_step .. seg_last_step (empty when
        it took no action; G3/G9's contact steps), actions, ok and reason ("raised:<reason or type>" when it raised)."""
        skill, start = seg
        steps = int(self.rb.steps)
        if exc is not None:
            ok, reason = False, "raised:" + str(getattr(exc, "reason", None) or type(exc).__name__)
        else:
            ok, reason = bool(result[0]), str(result[1])
        switch_log(self.h, "v9_f7_segment", decision="info", skill=skill, seg_first_step=start + 1,
                   seg_last_step=steps, actions=steps - start, ok=ok, reason=reason)

    def _f7_log(self, name, **fields):
        switch_log(self.h, name, **fields)

    def _f7_guard(self, skill):
        """v9 F7 (S2/S3): the segment's SegmentGuard with a fresh ReliefRatchet (R8) and the motion's WristResidual
        (R10, reset here when the grip state, i.e. the held label or the finger command, changed)."""
        P = config.P_SELF_COLLISION_ESCAPE
        resid = getattr(self, "_f7_resid", None)
        if resid is None:
            resid = self._f7_resid = self_escape.WristResidual(P)
        resid.on_segment((self.h.held, self.gripper_command))
        sg = getattr(self, "self_guard", None) or self_escape.guard_of(self.h)
        return self_escape.SegmentGuard(sg, self.h.rm, P, skill, log=self._f7_log, resid=resid,
                                        ratchet=self_escape.ReliefRatchet(P))

    def _f7_finger_target(self, candidate, grip_before):
        """v9 F7 (R9): the reachable commanded opening (f_eff) of a set_gripper that changes the finger command, the
        end of its segment-start sweep; None (no sweep) for moving skills, wait and an unchanged command. The target is
        the measured opening when the fingers cannot move toward it: a close while the hand holds (h.held), or fingers
        stalled while already commanded toward it (moved < 0.1 mm in the last step). Encoders and robot model only."""
        if candidate.get("skill") != "set_gripper":
            return None
        cmd = self.gripper_command
        if cmd not in ("open", "close") or cmd == grip_before:
            return None
        rm, rb = self.h.rm, self.rb
        target = self_escape.finger_target(rm, cmd)
        f_now = float(rb.q()[7])
        if cmd == "close" and self.h.held is not None:
            return f_now
        if grip_before in ("open", "close"):
            before = self_escape.finger_target(rm, grip_before)
            toward = (before - f_now) * (target - f_now) > 0.0 and abs(before - f_now) > 1e-4
            if toward and abs(float(rb.joint_vel()[7])) * self.h.cm.dt < 1e-4:
                return f_now
        return target

    def _f7_compose(self, q_full, limits, prev_gap, base, q_bias, moving):
        """v9 F7 (R8): the step's predictor on posture base `base`, composed exactly as the contact step composes it:
        coast and zero-gap brake mask (L5-L6), _brake_posture (L7), F5's bias (L11). `emergency` is v8's segment-flag
        term on this coast; base_predict / base_zero are the pre-brake ones (the legacy brake retry)."""
        q_before = q_full[:7]
        predict = self._contact_predictor(q_full, base)
        q_zero = predict(np.zeros(6))
        zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        brake = (prev_gap < 0.04) | (zero_gap < 0.015)
        out = {"step": base, "brake": brake, "emergency": False, "base_predict": predict, "base_zero": q_zero}
        if brake.any():
            out["emergency"] = bool(((prev_gap < 0.010) & (zero_gap < 0.0)).any())
            out["step"] = self._brake_posture(q_before, limits, base, brake, predict, q_zero, moving=moving)
            predict = self._contact_predictor(q_full, out["step"])
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        if q_bias is not None:
            predict = self._contact_predictor(q_full, out["step"], q_bias)
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        out.update(predict=predict, q_zero=q_zero, zero_gap=zero_gap)
        return out

    def _f7_brake_alpha(self, q_full, posture_base, posture_step, alpha, escape_args, joint_preview, limits):
        """v9 F7 (DECISIONS D32.2): the step with v8's brake posture delta scaled by alpha, posture(alpha) =
        posture_base + alpha (posture_step - posture_base), the step's own bias composed as usual (escape_args: F5's
        q_bias, the one the sent step carries), and v8's joint_preview (fraction, nearing, blocked, pinned) on it: the
        step that would be sent at alpha with the full hand command. Returns (posture, predict, q_zero, zero_gap,
        fraction, q_pred, pred_gap, blocked, pinned)."""
        posture = posture_base + alpha * (posture_step - posture_base)
        predict = self._contact_predictor(q_full, posture, *escape_args)
        q_zero = predict(np.zeros(6))
        zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        return (posture, predict, q_zero, zero_gap, *joint_preview(predict, q_zero, zero_gap))

    @staticmethod
    def _f7_brake_search(f7, q_full, f7_coast, relief_rad, compose):
        """v9 F7 (DECISIONS D32.2): the largest alpha (self_escape.brake_alpha: alpha 0 first, bisection to 1/16) for
        which F7 allows the full hand command of compose(alpha) (_f7_brake_alpha), judged silently (SegmentGuard.judge)
        against the plain coast. Returns (alpha or None, {alpha: (step tuple, verdict)} of every alpha judged)."""
        tried = {}

        def allowed(alpha):
            st = compose(alpha)
            verdict = f7.judge(q_full, st[5], f7_coast, relief_rad=relief_rad)
            tried[alpha] = (st, verdict)
            return verdict in self_escape.F7_ALLOWS

        return self_escape.brake_alpha(allowed), tried

    def _f7_relief_gate(self, f7, q_full, limits, prev_gap, posture_home, q_bias, moving, displacement,
                        joint_preview, checker, exclude, relieved):
        """v9 F7 relief gate (PLAN 1.5 L11a/L12a, R8) on a step that carries the null-space relief. `relieved` is the
        step composed on the relief posture: (relief, posture_step, predict, q_zero, zero_gap, brake, fraction, q_pred,
        pred_gap, blocked, pinned). It is compared with the unrelieved prediction q_pred_nr of the same hand command
        (posture_home with v8's brake composition, the same q_bias and fraction):
        1. cap: the relief-induced motion of the arm samples (links 2-7) is at most relief_cap_m; a larger relief is
           scaled linearly, posture_home + s (relief - posture_home), with one rebuild;
        2. scene: dropped if a _contact_clearances row of the relieved prediction is below min(its threshold, the
           unrelieved row) - relief_scene_tol_m;
        3. joint: dropped if it lowers by more than 1e-4 rad the margin of a joint (predicted step or coast) that is
           then inside the relief_joint_band_rad zero-gap brake band;
        4. self (part-B addition, NOTES deviation): dropped if F7's own preview would refuse the relieved step.
        Returns {"state": the step tuple to continue with (posture_base first; posture_home itself when dropped),
        "applied": relief rad sent (0 when dropped), "home": the unrelieved composition (its q_zero is q_zero_home,
        v8's coast; its base_zero is F7's plain coast, D27.1),
        "base": (base_predict, base_zero) of the posture continued with when it was rebuilt (cap or drop; the legacy
        brake retry's pre-brake predictor), else None, "log": the v9_f7_relieved fields}."""
        P = f7.P
        f_eff = float(q_full[7])
        home = self._f7_compose(q_full, limits, prev_gap, posture_home, q_bias, moving)
        relief = relieved[0]
        state, base = relieved, None
        fraction = state[6]
        q_pred_nr = home["predict"](fraction * displacement)

        def motion(q_r, q_nr):
            return self_escape.arm_sample_motion(f7.sg, self_escape.full_q(q_r, f_eff), self_escape.full_q(q_nr, f_eff))

        moved = motion(state[7], q_pred_nr)
        cap_scale = 1.0
        if moved > P.relief_cap_m:
            cap_scale = P.relief_cap_m / moved
            post = posture_home + cap_scale * (relief - posture_home)
            comp = self._f7_compose(q_full, limits, prev_gap, post, q_bias, moving)
            state = (post, comp["step"], comp["predict"], comp["q_zero"], comp["zero_gap"], comp["brake"],
                     *joint_preview(comp["predict"], comp["q_zero"], comp["zero_gap"]))
            base = comp["base_predict"], comp["base_zero"]
            if state[6] != fraction:
                fraction = state[6]
                q_pred_nr = home["predict"](fraction * displacement)
            moved = motion(state[7], q_pred_nr)
        finger = float(np.clip((q_full[7] - q_full[8]) / 2.0, -0.005, 0.04))
        rows_r = self._contact_clearances(checker, exclude, state[7], finger)
        rows_nr = self._contact_clearances(checker, exclude, q_pred_nr, finger)
        scene = any(row[0] < min(row[2], rows_nr[g][0]) - P.relief_scene_tol_m
                    for g, row in rows_r.items() if g in rows_nr)
        band = P.relief_joint_band_rad
        gap_r, zg_r = state[8], state[4]
        gap_nr = np.minimum(q_pred_nr - limits[:, 0], limits[:, 1] - q_pred_nr)
        joint = bool((((gap_r < band) & (gap_r < gap_nr - 1e-4))
                      | ((zg_r < band) & (zg_r < home["zero_gap"] - 1e-4))).any())
        dropped = "scene" if scene else ("joint" if joint else None)
        if dropped is None and f7.judge(q_full, state[7], home["base_zero"],
                                        cap_scale * float(P.relief_rad)) in self_escape.F7_STOPS:
            # NOTES step 1 part B, deviation: the relief never turns a step into an F7 refusal; the unrelieved step
            # is judged instead (judged against the plain coast, home["base_zero"], DECISIONS D27.1)
            dropped = "self"
        if dropped is None:
            applied = cap_scale * float(P.relief_rad)
        else:
            applied = 0.0
            state = (posture_home, home["step"], home["predict"], home["q_zero"], home["zero_gap"], home["brake"],
                     *joint_preview(home["predict"], home["q_zero"], home["zero_gap"]))
            base = home["base_predict"], home["base_zero"]
        info = f7.relief_info or {}
        log = dict(
            decision="relieved" if dropped is None else "info",
            seg_step=f7.actions,
            skill=f7.skill,
            kind="null_space",
            relief_rad=round(float(P.relief_rad), 6),
            relief_scale=round(cap_scale if dropped is None else 0.0, 6),
            cap_scale=round(cap_scale, 6),
            dropped_by=dropped,
            arm_motion=_m5(moved),
            null_norm=None if info.get("null_norm") is None else round(float(info["null_norm"]), 6),
            f_now=_m5(info.get("f_now")),
            fine_best=_m5(info.get("fine_best")),
            expected_gain=_m5(info.get("expected_gain")),
            pair=info.get("pair"),
            clear_relieved=_f7_rows(rows_r),
            clear_unrelieved=_f7_rows(rows_nr),
            v8_would_stop=bool(f7.d12_at(q_full).d < P.band_m),
        )
        return {"state": state, "applied": applied, "home": home, "base": base, "log": log}

    def _f7_ratchet_log(self, f7, q_full):
        """v9_f7_relieved (info, dropped_by "ratchet"), once per segment: the ReliefRatchet ended the relief."""
        P = f7.P
        c = f7.clearance_at(q_full)
        switch_log(self.h, "v9_f7_relieved", decision="info", seg_step=f7.actions, skill=f7.skill, kind="null_space",
                   relief_rad=round(float(P.relief_rad), 6), relief_scale=0.0, cap_scale=None, dropped_by="ratchet",
                   arm_motion=None, null_norm=None, f_now=_m5(c.fine.d), fine_best=_m5(f7.ratchet.best),
                   expected_gain=None, pair=f7.sg.pair_name(c.fine.pair), clear_relieved=None, clear_unrelieved=None,
                   v8_would_stop=bool(c.d12.d < P.band_m))

    def _f7_feedback(self, f7, q9, self_stop, d_pred=None):
        """v9 F7 agent feedback of a robot_self_collision result (PLAN step 1 'Agent feedback', F7_DESIGN 2.6, as
        amended by DECISIONS D26; the reason stays robot_self_collision, no prompt change). Flat fields, so P1's
        _stop_details keeps them: self_stop, self_pair (fine witness pair), self_clearance_m (d12 now),
        self_predicted_clearance_m (d12 of the refused step; preview stops only) and the grip-site escape measured by
        self_escape.escape_line_search (D26): hand_escape_translation_dir / hand_escape_rotation_axis (world frame of
        xyz_m, P1's _unit; null when no candidate stays non-decreasing in fine clearance for 5 mm / 0.04 rad),
        hand_escape_valid_mm / hand_escape_valid_rad (their valid length), hand_escape_gain_mm /
        hand_escape_rot_gain_mm (the measured fine gain at that length), hand_escape_mm_per_cm /
        hand_escape_mm_per_0p1_rad (the measured gain, only when the valid length is the full 10 mm / 0.1 rad).
        Inputs: joint encoders (q9 = rb.q()), the harness's robot model and its own command preview."""
        q9 = np.asarray(q9, dtype=float).reshape(-1)
        c = f7.clearance_at(q9)
        wit = c.fine if c.fine.pair is not None else c.d12
        twist = self_escape.escape_twist(self.h.rm, q9, self_escape.witness_gradient(self.h.rm, q9, wit),
                                         self.h.cm.lam)
        out = {"self_stop": self_stop, "self_pair": f7.sg.pair_name(wit.pair), "self_clearance_m": _round(c.d12.d, 5)}
        if d_pred is not None:
            out["self_predicted_clearance_m"] = _round(d_pred, 5)
        # D26: the reported direction / axis are measured by a line search on the robot model (fine metric), never
        # only predicted; null when no candidate stays non-decreasing for 5 mm / 0.04 rad. The per-cm / per-0.1-rad
        # gains are the measured gains, reported only when the valid length is the full 10 mm / 0.1 rad.
        P = f7.P
        ls = self_escape.escape_line_search(
            self.h.rm, lambda q: f7.sg.fine_distance(q, slack=P.fine_slack_m, spacing=P.fine_spacing_m,
                                                     cap=self_escape.FINE_CAP).d, q9, twist, self.h.cm.lam,
            fine_of_fk=lambda R0, P0: f7.sg.fine_distance_fk(R0, P0, slack=P.fine_slack_m, spacing=P.fine_spacing_m,
                                                             cap=self_escape.FINE_CAP).d)   # D34: one FK per state
        t_ok, r_ok = ls["translation_dir"] is not None, ls["rotation_axis"] is not None
        full_t = t_ok and ls["valid_m"] >= self_escape.ESCAPE_STEPS * self_escape.ESCAPE_STEP_M - 1e-12
        full_r = r_ok and ls["valid_rad"] >= self_escape.ESCAPE_ROT_STEPS * self_escape.ESCAPE_ROT_STEP_RAD - 1e-12
        out.update(hand_escape_translation_dir=_unit(ls["translation_dir"]) if t_ok else None,
                   hand_escape_rotation_axis=_unit(ls["rotation_axis"]) if r_ok else None,
                   hand_escape_valid_mm=_round(1e3 * ls["valid_m"], 3) if t_ok else None,
                   hand_escape_gain_mm=_round(1e3 * ls["gain_m"], 3) if t_ok else None,
                   hand_escape_valid_rad=_round(ls["valid_rad"], 3) if r_ok else None,
                   hand_escape_rot_gain_mm=_round(1e3 * ls["rot_gain_m"], 3) if r_ok else None,
                   hand_escape_mm_per_cm=_round(1e3 * ls["gain_m"], 2) if full_t else None,
                   hand_escape_mm_per_0p1_rad=_round(1e3 * ls["rot_gain_m"], 2) if full_r else None)
        return out

    def _f7_escalation(self, kept, after, left, candidate, profile, ok, why, detail, start):
        """v9 F7 candidate loop (PLAN step 1; DECISIONS D36), after one alternative ran (a contact candidate, or a
        transit group): list it when it ran after the kept self refusal ({candidate, reason, self_stop}; self_stop None
        unless it was a self refusal too), keep the first 0-action robot_self_collision, and log v9_f7_escalated when
        the loop goes on after a 0-action self refusal (`left` alternatives still to run). Returns (kept, after)."""
        if kept is not None:
            stop = detail.get("self_stop") if why == "robot_self_collision" and isinstance(detail, dict) else None
            after = after + [{"candidate": candidate, "reason": why, "self_stop": stop}]
        refused = not ok and self.rb.steps == start and why == "robot_self_collision"
        if refused and kept is None:
            kept = (why, detail)
        if refused and left > 0:
            switch_log(self.h, "v9_f7_escalated", decision="escalated", candidate=candidate, profile=profile,
                       remaining=left, self_stop=detail.get("self_stop") if isinstance(detail, dict) else None)
        return kept, after

    def held_heights(self):
        """P1 finish_settle_review (spec B3): grip-site height and the lowest point of the measured RGB-D cluster between
        the pads (_pad_component on the current frames, at the current pose and opening) above the harness's visual
        table estimate. Run-time signals only."""
        R, p = self.rb.eef_pose()
        table_z = float(self.h.visual_table_z)
        pts = self._pad_component(R, p, self.rb.finger_opening()) if self.frames else np.empty((0, 3))
        return {"grip_site": _round(p[2] - table_z, 3),
                "lowest_point_between_pads": _round(pts[:, 2].min() - table_z, 3) if len(pts) else None}

    # ------------------------------------------------- v9 P2 finish_review
    def held_object_lowest(self):
        """P2: the lowest measured point of the whole held object above the visual table estimate: the attached payload
        model at the current pose together with the RGB-D cluster connected to the pads, grown with P2's wider link
        and seed margin (a part the fingers hide from one camera, or a body below a handle, stays connected). Only
        run-time signals (encoders, calibrated RGB-D, the harness's own robot mask). None when neither has points.
        The underside of a hanging object is mostly hidden from the cameras, so the true lowest point can be lower."""
        P = config.P_FINISH_REVIEW
        R, p = self.rb.eef_pose()
        lows = []
        att = self.h.checker.attached
        if att is not None and len(att.pts_site):
            lows.append(float((p + att.pts_site @ R.T)[:, 2].min()))
        if self.frames:
            pts = self._pad_component(R, p, self.rb.finger_opening(), link=P.cluster_link_m,
                                      seed_margin=P.cluster_seed_margin_m)
            if len(pts):
                lows.append(float(pts[:, 2].min()))
        return _round(min(lows) - float(self.h.visual_table_z), 3) if lows else None

    def holds_object(self):
        """P2: a closed hand that holds something: an attached payload, a certified thin hold (F4), or fingers stopped
        above v8's shut gap (not back at the closed stop, as after grip_lost or an empty close)."""
        if self.h.held is not None or self.rb.finger_opening() > config.P_FINISH_REVIEW.closed_empty_gap_m:
            return True
        run = getattr(self, "_thin_run", None)
        return bool(getattr(self, "_thin_attached", False)) or (run is not None and bool(run.certified))

    def settle_hold(self, steps):
        """P2 (Stage-1b verification P2-3): the finish settle hold, one latched step at a time (rb.step_hold(1) n times
        drives the same latched target as rb.step_hold(n)), with each finger reading, the last being the post-hold
        reading, fed to F4's thin release rule as _gap_event feeds contact steps. A certified thin hold that slips during
        the hold is released (detached) before the settled review, so held_object_lowest cannot report a lost object
        at the hand. Encoder readings only. Returns (steps held, None or the release: measured gap and hold step)."""
        rb, held, lost = self.rb, 0, None
        for _ in range(max(0, int(steps))):
            if not rb.step_hold(1):
                break
            held += 1
            if (lost is None and config.on("thin_attach") and self.gap_floor is not None
                    and getattr(self, "_thin_attached", False)):
                gap = rb.finger_opening()
                if self._thin_release_read(gap, during="finish_settle_hold"):
                    self._detach()
                    if config.on("limit_escape_v2"):
                        self._forget_payload_cache()
                    lost = {"measured_gap_mm": round(1e3 * gap, 2), "hold_step": held}
        return held, lost

    def _pad_slab_points(self, R, p, opening):
        """P2 (Stage-1 verification B3): observed surface inside the slab between the open pads: the space between
        the pads' inner faces (inset by slab_face_inset_m) over the pads' extent across and along the hand, widened by
        slab_margin_m. Calibrated RGB-D without the harness's robot mask, the table plane and broad support planes (the
        filters of _pad_component). Rising with the hand open would drag an object wedged there."""
        P = config.P_FINISH_REVIEW
        if not self.frames:
            return np.empty((0, 3))
        geom = self.h.gripper_geom
        pts = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in self.frames]), 0.004)
        if len(pts) == 0:
            return np.empty((0, 3))
        txy, vtz = self.h.table_xy, self.h.visual_table_z
        not_table = ~((pts[:, 0] >= txy[0] - 0.02) & (pts[:, 0] <= txy[1] + 0.02) & (pts[:, 1] >= txy[2] - 0.02)
                      & (pts[:, 1] <= txy[3] + 0.02) & (pts[:, 2] <= vtz + 0.006))
        keep = not_table & ~self._support_planes(pts, not_table, p) & (self.h.scene.plane_distance(pts) > 0.005)
        local = (pts - p) @ R
        inside = (keep
                  & (np.abs(local[:, 0]) <= 0.5 * opening - P.slab_face_inset_m)
                  & (np.abs(local[:, 1]) <= geom["pad_y"] + P.slab_margin_m)
                  & (local[:, 2] >= geom["pad_z"][0] - P.slab_margin_m)
                  & (local[:, 2] <= geom["pad_z"][1] + P.slab_margin_m))
        return pts[inside]

    def _hand_scene_distance(self, R, p):
        """P2: distance from the grip site and the fingertips to the nearest observed surface that is not the robot
        (harness robot mask) and not the table plane, in the current views; inf when there is none."""
        if not self.frames:
            return float("inf")
        pts = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in self.frames]), 0.004)
        if len(pts):
            pts = pts[self.h.scene.plane_distance(pts) > 0.005]
        if not len(pts):
            return float("inf")
        geom, opening = self.h.gripper_geom, self.rb.finger_opening()
        tip = float(geom["pad_z"][1])
        refs = np.array([p, p + tip * R[:, 2], p + tip * R[:, 2] + 0.5 * opening * R[:, 0],
                         p + tip * R[:, 2] - 0.5 * opening * R[:, 0]])
        return float(cKDTree(pts).query(refs)[0].min())

    def clear_view_retract(self, steps_left, release_settled=True):
        """P2: on a tentative finish with the gripper open and empty, raise the hand straight up by retract_m when it is
        low (grip site below retract_low_m above the table) or near observed surfaces (retract_near_m), so the settle
        review sees the scene clear of the hand and the hand clear of what it released. One contact move_relative with
        the current orientation given (so F6's orientation release cannot turn the open hand): the contact guards bound
        it (joint limits, reach, arm/palm obstacles, self-collision, force jump). None when the hand is not open and
        empty or is already high and clear; {"skipped": why} when it stays because rising could drag a released object
        (the release did not settle, the fingers are not fully open, observed surface lies between the open pads) or
        the step budget is short; else rise_m, steps and the contact result. Every decision is logged."""
        P = config.P_FINISH_REVIEW
        if self.gripper_command != "open" or self.h.held is not None:
            self.h.log("v9_p2_clear_view_retract", skipped="not_open_empty", gripper=self.gripper_command,
                       holding=self.h.held is not None)
            return None
        R, p = self.rb.eef_pose()
        height = float(p[2] - self.h.visual_table_z)
        distance = self._hand_scene_distance(R, p)
        if height >= P.retract_low_m and distance >= P.retract_near_m:
            self.h.log("v9_p2_clear_view_retract", skipped="high_clear", height_m=round(height, 4),
                       surface_distance_m=round(distance, 4))
            return None
        opening = self.rb.finger_opening()
        slab = None
        if release_settled and opening >= P.retract_open_min_m:
            slab = len(self._pad_slab_points(R, p, opening))
        why = ("release_unsettled" if not release_settled
               else "fingers_not_open" if opening < P.retract_open_min_m
               else "object_between_pads" if slab >= P.slab_min_points
               else "step_budget" if steps_left < FINISH_SETTLE_STEPS + P.retract_steps_left else None)
        if why is not None:
            self.h.log("v9_p2_clear_view_retract", skipped=why, height_m=round(height, 4),
                       surface_distance_m=round(distance, 4), slab_points=slab)
            return {"skipped": why}
        start = self.rb.steps
        self.h.log("v9_p2_retract_start", height_m=round(height, 4), surface_distance_m=round(distance, 4),
                   requested_m=P.retract_m, slab_points=slab)
        hand_q = mat_to_quat_wxyz(R @ self.bridge.hand_to_site.T)    # the bridge's site_rotation, inverted
        candidate = {"skill": "move_relative", "profile": "contact", "gripper": "keep",
                     "xyz_m": [0.0, 0.0, P.retract_m], "quaternion_wxyz": [float(x) for x in hand_q]}
        ok, reason, _ = self._contact(candidate, R, p + np.array([0.0, 0.0, P.retract_m]), None)
        if config.on("standoff_relay"):
            self._standoff_relay = None  # the hand left any certified standoff
        rise = float(self.rb.eef_pose()[1][2] - p[2])
        out = {"rise_m": _round(rise, 3), "steps": int(self.rb.steps - start), "result": reason}
        self.h.log("v9_p2_clear_view_retract", **out, ok=bool(ok), height_m=round(height, 4),
                   surface_distance_m=round(distance, 4))
        return out

    def _thin_check(self):
        """P1 + F4 (spec B5, M1R finding 3): at a close of <= thin_gap_m the gap cannot tell empty from a thin object;
        report whether the finger is off its closed stop and whether a thin hold is attached or certified: a hold under
        F4's thin rule (a certified thin attach, or a section-F grip handover, which the next transit's _attach models
        at once: Rev 6.6), or a HoldRun that has certified."""
        opening = self.rb.finger_opening()
        if self.gripper_command != "close" or opening > config.P_THIN_ATTACH.thin_gap_m:
            return None
        run = getattr(self, "_thin_run", None)
        attached = bool(getattr(self, "_thin_attached", False))
        certified = attached or (run is not None and run.certified)
        return {"fingers_off_closed_stop": bool(thin_attach.off_stop(opening, self.h.rm)), "certified_hold": certified}

    def _f0_log(self, event, gate, n, gap, pg, **extra):
        self.h.log("v9_f0_" + event, n=n, gap_mm=round(1e3 * gap, 2), entry_gap_mm=round(1e3 * gate.entry_gap, 2),
                   target_xyz_m=np.asarray(pg, float).tolist(), **gate.describe(), **extra)

    def _transit(self, goals, name):
        self._obstacle_stop = None
        if self.gripper_command == "close" and self.h.held is None and self.rb.finger_opening() > 0.002:
            R, p = self.rb.eef_pose()
            for _ in range(4):
                if len(self.gaps) == 5 and min(self.gaps) > 0.002 and np.ptp(self.gaps) <= 0.0008:
                    break
                ok, reason, detail = self._contact({"skill": "wait", "max_steps": 5}, R, p, self.grasp_name)
                if not ok:
                    return ok, reason, detail
            else:
                if min(self.gaps) > 0.002 and np.ptp(self.gaps) > 0.0008:
                    return False, "gripper_unsettled", {"range_mm": 1000.0 * np.ptp(self.gaps)}
        self._refresh()
        h, q = self.h, self.rb.q()
        if not self._attach(name):
            return False, "payload_not_visible", {}
        finger = float(np.clip((q[7] - q[8]) / 2.0, -0.005, 0.04))
        entity = None
        if name and h.held is None:
            pts = self._object_points(name, np.asarray([g[2] for g in goals]))
            if len(pts):
                obj = ObjectModel(2, name, name, "target", float(pts[:, 2].min()), voxel_labels=True)
                obj.set_points(pts)
                h.objects[2], h.id_map[name], entity = obj, 2, name
        ends = []
        # v9 F5.2 (Rev 6.3): flipped-wrist ends go after every upright end of every candidate (TRACE takes the first
        # reachable end), so a flip is offered only as a fallback. v8 interleaves them per candidate.
        flipped_ends = []
        lim = h.rm.limits[:7]
        flips = []  # v9 F5: this transit's flipped-wrist offers, logged once with their IK margins and outcome
        try:
            if entity is not None:
                scene = h.scene
                prev_lab, prev_shd = scene.label.copy(), scene.shadow.copy()
                scene.propagate_label(obj, radius_vox=1)
                solid = (scene.state == OCC) | scene.inferred
                within = np.zeros(scene.shape, bool)
                within[solid] = obj.inside(scene.centers[solid.ravel()], tol=0.01)
                scene.label[within] = obj.oid
                below = np.zeros(scene.shape[:2], bool)
                for k in reversed(range(scene.shape[2])):
                    unknown = scene.state[:, :, k] == UNKNOWN
                    below = within[:, :, k] | (below & unknown)
                    scene.shadow[:, :, k][below & unknown] = obj.oid
                scene.label[scene.inferred & (scene.shadow == obj.oid)] = obj.oid
                scene._touch()
            for index, R, p in goals:
                orientations = [R] if h.held is not None else [R, R @ np.diag([-1.0, -1.0, 1.0])]
                safe_ik = False
                ik_margin = None  # best joint margin over the IK solutions of the orientation last tried (F5 log)
                for orient in orientations:
                    flip_offer = None
                    if orient is not R and config.on("limit_escape"):
                        # F5.2: the q7 +- pi wrist only as a fallback (empty open hand, no safe IK as requested)
                        if not limit_escape.flip_fallback(h.held, self.gripper_command, safe_ik):
                            break
                        flip_offer = {"candidate": index, "original_ik_margin_rad": ik_margin, "R": orient}
                        flips.append(flip_offer)
                    seeds = []
                    ik_margin, orient_safe = None, False
                    for n in (12, 32):
                        sols = h.rm.solve_ik(orient, p, q[:7], n_random=n, finger=finger)
                        if not len(sols):
                            continue
                        m = np.minimum(sols - lim[:, 0], lim[:, 1] - sols).min(1)
                        ik_margin = float(m.max())
                        safe = sols[m >= JOINT_SLACK]
                        if len(safe):
                            safe_ik = orient_safe = True
                            seeds = [safe[0]]
                            if len(safe) > 1:
                                seeds.append(safe[np.argmax(np.linalg.norm(safe - safe[0], axis=1))])
                            break
                        if n == 32:
                            seeds = [sols[int(np.argmax(m))]]
                    if flip_offer is not None:
                        flip_offer.update(flipped_ik_margin_rad=ik_margin, flipped_safe_ik=orient_safe,
                                          flipped_ik=bool(seeds))
                    for seed in seeds or [None]:
                        for slide in (0.0, (0.0, 0.03)):
                            end = EndCandidate(orient, p, q=seed, approach=orient[:, 2], standoff=slide, entity=entity)
                            end.v3_index = index
                            (ends if flip_offer is None else flipped_ends).append(end)
            for offer in flips:
                offer["upright_ends_before"] = len(ends)  # F5 log: upright ends TRACE is offered ahead of the flip
            ends += flipped_ends
            result = h.tm.move(
                ends,
                "v3_transit",
                grip=self.rb.grip_cmd,
                finger=finger,
                entity=entity,
                approach=ends[0].approach,
                goal_near=bool(name),
                keep_ends=len(ends),
            )
            self._log_flips(flips, "arrived" if result is not None else "no_path")
            if result is None:
                return False, "no_path", {"detail": h.last_move}
            end = h.tm.last_end
            if config.on("standoff_relay"):
                # F3: a transit that stopped on its certified standoff leaves a relay for the next segment that moves
                # the hand (execute() passes it through set_gripper / wait segments that leave the hand there)
                self._standoff_relay = StandoffRelay.after_transit(end, getattr(h.tm, "last_standoff", None))
            return True, "arrived", {
                "candidate": end.v3_index,
                "target_xyz_m": end.p.tolist(),
                "position_error_m": float(np.linalg.norm(self.rb.eef_pose()[1] - end.p)),
            }
        except StageFailure as exc:
            self._log_flips(flips, exc.reason)
            if config.on("limit_pin_escape"):
                # v9 F9 (PLAN 1.6): the pin fields of the run_timed detail at the top level (a copy; exc.info as is
                # if the helper fails)
                return False, exc.reason, switch_safe(self.h, _promote_pin_fields, exc.info, fallback=exc.info)
            return False, exc.reason, exc.info
        except EpisodeStopped:
            try:  # F5 logging only (flips is empty otherwise); it must never replace the episode end
                self._log_flips(flips, "episode_end")
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            if entity is not None:
                del h.objects[2], h.id_map[entity]
                scene.label[:] = prev_lab
                scene.shadow[:] = prev_shd
                scene._touch()

    def _log_flips(self, flips, transit_result):
        """v9 F5 logging (events.jsonl only): each flipped-wrist offer of one transit with the best IK joint margin of
        the requested and of the flipped orientation, and whether TRACE certified a flipped end of that candidate
        (h.tm.last_end, set just before its execution, so certified == executed), and whether it arrived."""
        h = self.h
        end = getattr(getattr(h, "tm", None), "last_end", None)
        while flips:
            offer = flips.pop(0)
            R_flip = offer.pop("R")
            chosen = bool(end is not None and getattr(end, "v3_index", None) == offer["candidate"]
                          and np.allclose(np.asarray(end.R, float), R_flip))
            if hasattr(h, "log"):
                h.log("v9_f5_flip_fallback", **offer, certified=chosen, executed=chosen,
                      arrived=chosen and transit_result == "arrived", transit_result=transit_result)

    def execute(self, segment):
        start = self.rb.steps
        R0, p0 = self.rb.eef_pose()
        relay, relayed = None, []
        if config.on("standoff_relay"):
            # F3: the standoff relay left by the transit is used up by this segment, unless this segment does not move
            # the hand and leaves it on the certified standoff (Rev 6.3, _carry_relay below)
            relay, self._standoff_relay = getattr(self, "_standoff_relay", None), None
        valid, verdicts = [], []
        targets = {} if config.on("protocol_feedback") else None  # P1 (spec B2): each candidate's world grip-site target
        for index, c in enumerate(segment["candidates"]):
            p = p0 if c["xyz_m"] is None else np.asarray(c["xyz_m"], float)
            if c["skill"] in ("move_relative", "approach"):
                p = p0 + p
            if targets is not None and c["skill"] not in ("set_gripper", "wait"):
                targets[index] = [_round(x, config.P_PROTOCOL_FEEDBACK.anchor_decimals) for x in p]
            R = R0 if c["quaternion_wxyz"] is None else self.bridge.site_rotation(c["quaternion_wxyz"])
            limits = (1.0, 3.15) if c["profile"] == "transit" else (0.08, 0.5)
            if np.linalg.norm(p - p0) <= limits[0] + 1e-9 and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9:
                valid.append((index, c, R, p))
            elif (relay is not None and c["profile"] == "contact" and c["skill"] == "move_to_pose"
                  and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9 and relay.accepts(p, p0)):
                valid.append((index, c, R, p))  # F3: the certified standoff counts in the span (rotation as v8)
                relayed.append(index)
            if relay is not None:
                verdicts.append(_relay_verdict(relay, index, c, R, R0, p, p0, limits, relayed))
        if relay is not None and hasattr(self.h, "log"):
            self.h.log("v9_f3_relay", relayed=relayed, **relay.describe(p0), carried_segments=relay.carried,
                       next_skills=[f'{c["profile"]}:{c["skill"]}' for c in segment["candidates"]],
                       candidates=verdicts)
        ok, why, detail = False, "target_exceeds_profile_envelope", {}
        saved_stop = self._obstacle_stop
        first_stop = None
        # v9 F7 (PLAN step 1 'Candidate loop', hygiene M2, DECISIONS D36): a 0-action robot_self_collision no longer ends
        # the loop; the first one is kept and returned if every later alternative also fails in place (for any reason).
        f7_on = config.on("self_collision_escape")
        f7_kept, f7_after, f7_left = None, [], 0
        if f7_on:
            f7_left = sum(1 if prof == "transit" else len(list(rows))
                          for prof, rows in groupby(valid, key=lambda row: row[1]["profile"]))
        for profile, alternatives in groupby(valid, key=lambda row: row[1]["profile"]):
            group = list(alternatives)
            if profile == "transit":
                last_end = getattr(getattr(self.h, "tm", None), "last_end", None)
                try:
                    ok, why, detail = self._transit([(i, R, p) for i, c, R, p in group], segment["object"])
                except EpisodeStopped:
                    if config.version() == "v9":
                        end = getattr(getattr(self.h, "tm", None), "last_end", None)
                        self._episode_end_cut(group[0][0] if end is None or end is last_end
                                              else getattr(end, "v3_index", group[0][0]))
                    raise
                if f7_on:
                    f7_left -= 1
                    f7_kept, f7_after = self._f7_escalation(f7_kept, f7_after, f7_left, group[0][0], profile, ok,
                                                            why, detail, start)
            else:
                for i, c, R, p in group:
                    self._obstacle_stop = saved_stop
                    if config.wrist_mode():
                        self._wrist_candidate = i
                    try:
                        ok, why, detail = self._contact(c, R, p, segment["object"])
                    except EpisodeStopped:
                        if config.version() == "v9":
                            self._episode_end_cut(i, c)
                        raise
                    if config.on("contact_leash") and getattr(self, "_f2_segment", None) is not None and hasattr(self.h, "log"):
                        # F2 diagnostics go to events.jsonl only; the agent-visible result is unchanged (M1).
                        self.h.log("v9_f2_contact", skill=c["skill"], candidate=i, ok=ok, reason=why,
                                   **self._f2_segment.summary())
                    detail["candidate"] = i
                    if not ok and self.rb.steps == start and self._obstacle_stop is not None and first_stop is None:
                        first_stop = self._obstacle_stop
                    if f7_on:
                        f7_left -= 1
                        f7_kept, f7_after = self._f7_escalation(f7_kept, f7_after, f7_left, i, profile, ok, why,
                                                                detail, start)
                    if ok or self.rb.steps != start or (why == "robot_self_collision" and not f7_on):
                        break
            if ok or self.rb.steps != start or (why == "robot_self_collision" and not f7_on):
                break
        if not ok and self.rb.steps == start and self._obstacle_stop is None and first_stop is not None:
            self._obstacle_stop = first_stop
        if f7_on and not ok and self.rb.steps == start and f7_kept is not None and f7_after:
            # v9 F7 (DECISIONS D36): every alternative after the kept self refusal failed in place, for another reason
            # or for self collision too; the agent gets the FIRST self refusal (with its escape fields), the last
            # alternative's reason and every alternative tried with its self_stop
            why, detail = f7_kept[0], dict(f7_kept[1], self_escalated_reason=why, self_escalated_candidates=f7_after)
        result = dict(ok=ok, reason=why, actions=self.rb.steps - start, **detail)
        if f7_on and why == "robot_self_collision":
            switch_log(self.h, "v9_f7_feedback", decision="info", candidate=result.get("candidate"),
                       **{k: result[k] for k in F7_FEEDBACK_KEYS if k in result})
        if targets is not None:
            if config.on("thin_attach") and (thin := self._thin_check()) is not None:
                result["thin_check"] = thin
            # Private: run_reham pops it into segment_history (the candidate the history entry names)
            result[P1_TARGET_KEY] = targets.get(result.get("candidate", 0))
        if relay is not None and all(c["skill"] in ("set_gripper", "wait") for c in segment["candidates"]):
            self._carry_relay(relay, segment)
        return result

    def _carry_relay(self, relay, segment):
        """v9 F3 (Rev 6.3): after a segment that does not move the hand (set_gripper, wait), the relay goes on to the
        next segment when the measured hand is still within v8's arrival tolerance (2 mm, 0.04 rad) of the certified
        standoff pose; otherwise (e.g. an F0 retreat moved it) it is dropped. Logged as v9_f3_relay_carry."""
        R1, p1 = self.rb.eef_pose()
        kept, position_error, rotation_error = relay.stays(R1, p1)
        if kept:
            self._standoff_relay = relay.carried_on()
        if hasattr(self.h, "log"):
            self.h.log("v9_f3_relay_carry", kept=bool(kept), carried_segments=relay.carried + int(kept),
                       position_error_m=round(position_error, 5),
                       rotation_error_rad=None if rotation_error is None else round(rotation_error, 4),
                       skills=[f'{c["profile"]}:{c["skill"]}' for c in segment["candidates"]])

    def _episode_end_cut(self, index, candidate=None):
        """v9 logging: the episode ended (EpisodeStopped from a robot step) inside candidate `index` of this segment.
        Keeps the index for run_reham's closing v3_segment_end and logs F2's partial summary of a contact move. The
        environment executed the action in flight, so the step counts it. Never raises: the episode end propagates."""
        self._cut_candidate = index
        try:
            f2 = getattr(self, "_f2_segment", None)
            if candidate is not None and config.on("contact_leash") and f2 is not None and hasattr(self.h, "log"):
                self.h.log("v9_f2_contact", step=self.rb.steps + 1, skill=candidate["skill"], candidate=index,
                           ok=False, reason="episode_end", **f2.summary())
        except Exception:  # noqa: BLE001 -- logging only
            pass


def _relay_verdict(relay, index, c, R, R0, p, p0, limits, relayed):
    """v9 F3 logging: one candidate of the segment that consumes a standoff relay; v8's envelope verdict and, for a
    contact move_to_pose outside it, the relay's span / axial / lateral / rotation checks (StandoffRelay.verdict)."""
    rotation = float(np.linalg.norm(rot_err(R, R0)))
    out = {"candidate": index, "skill": c["skill"], "profile": c["profile"],
           "span_m": round(float(np.linalg.norm(p - p0)), 5), "rotation_rad": round(rotation, 4),
           "v8_envelope": bool(np.linalg.norm(p - p0) <= limits[0] + 1e-9 and rotation <= limits[1] + 1e-9)}
    if c["profile"] == "contact" and c["skill"] == "move_to_pose" and not out["v8_envelope"]:
        out.update(relay.verdict(p, p0), rotation_ok=bool(rotation <= limits[1] + 1e-9))
    out["relayed"] = index in relayed
    return out


def _round(x, decimals):
    """round(float) without a negative zero (P1 feedback numbers)."""
    return round(float(x), decimals) + 0.0


def _unit(v):
    """P1 (spec B6): unit vector rounded to direction_decimals, or None for a (near) zero vector."""
    norm = float(np.linalg.norm(v))
    if norm < 1e-9:
        return None
    return [_round(x, config.P_PROTOCOL_FEEDBACK.direction_decimals) for x in np.asarray(v, float) / norm]


def _close_check(gate):
    """P1 close_check (spec B4) of a gated close whose F0 gate retreated, in the spec's order: the exit the gate allowed,
    else the cause of its fail (the segment then ended in segment_stall), else unresolved (a guard or another exit ended
    the close before the gate resolved it). An exit and a fail coexist only for an 'empty' close that started within
    dg_move of 2 mm and failed 'unmoved'; the gap is then <= 2 mm, which closed_to_thin_range states."""
    if gate.exit_kind in ("object_stop", "empty"):
        return {"object_stop": "object_stop_confirmed", "empty": "closed_to_thin_range"}[gate.exit_kind]
    return {"unmoved": "fingers_unmoved_unverified", "pinned": "no_object_stop",
            "no_rise": "probe_blocked"}.get(gate.fail_cause, "unresolved")


# target_xyz_m is the entry's own field; request and entry_xyz_m repeat what the agent asked (token budget, Rev 6.6)
_STOP_SKIP = frozenset({"ok", "reason", "actions", "candidate", "target_xyz_m", "request", "entry_xyz_m"})


def _stop_details(result):
    """P1 segment_history "stop" (spec B2): the interrupted result's scalar detail fields (numbers rounded to 4 decimals,
    lists of <= 3 numbers kept), without ok/reason/actions/candidate; nested dicts, longer lists and None are left out
    (the latest segment's full result stays in feedback.evidence)."""
    def scalar(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return _round(v, 4)
        if isinstance(v, str):
            return v
        return None

    out = {}
    for key, value in result.items():
        if key in _STOP_SKIP or key.startswith("_"):
            continue
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) <= 3 and all(isinstance(x, (int, float, np.integer, np.floating))
                                       and not isinstance(x, (bool, np.bool_)) for x in value):
                out[key] = [_round(x, 4) for x in value]
            continue
        item = scalar(value)
        if item is not None:
            out[key] = item
    return out


def _settle_review_p1(motion, last_open):
    """P1 finish_settle_review additions (spec B3), computed on the settled views the agent is sent."""
    out = {}
    if motion.gripper_command == "close":
        out["held_heights_above_table_m"] = motion.held_heights()
    if last_open is not None and not last_open["ok"]:
        out["last_release"] = {"reason": last_open["reason"],
                               "note": "the release did not settle; moving away may drag the released object"}
    return out


def _settle_review_p2(motion):
    """P2 finish_settle_review addition, computed on the settled views the agent is sent: only for a closed hand that
    holds something (Stage-1 verification: after grip_lost the pad cluster could report a nearby object)."""
    if motion.gripper_command == "close" and motion.holds_object():
        return {"held_object_lowest_z_above_table_m": motion.held_object_lowest()}
    return {}


# P2: the structured checklist of every finish_settle_review (general physical relations; no task knowledge). The lift
# clearance applies only to objects the task leaves lifted or held (Stage-1 verification B2); the inventory counts the
# objects seen earlier in the episode too.
FINISH_CHECKLIST = (
    "inventory: no object the task names or matches remains outside its goal, or, when the task gives a number, "
    "that many are in it; count one seen earlier in the episode that no view shows now (an object out of view is "
    "unverified)",
    "full seating: each placed object rests fully in or on its goal support, not on a rim or wall, not overhanging a "
    "plate or edge, and not stacked on an unrelated object",
    "clearance and release: an object the task leaves lifted or held has its whole lowest point >= "
    f"{config.P_FINISH_REVIEW.lift_clear_m:.2f} m above the support it left; a placed object is released with the "
    "open gripper retracted clear of it",
)


def _close_cut_segment(h, motion, protocol, meta, start):
    """v9 logging: close the segment the episode end cut (EpisodeStopped from a robot step) with v3_segment_end, reason
    episode_end. The environment executed the action in flight before it stopped, so the step and the action count
    include it (rb.steps grows only on acknowledgement). Logging only, never raises: the episode end propagates."""
    try:
        step = h.rb.steps + 1
        result = {"ok": False, "reason": "episode_end", "actions": step - start,
                  "candidate": getattr(motion, "_cut_candidate", None) or 0}
        try:
            gap, pose = round(1000.0 * h.rb.finger_opening(), 2), protocol.measured_pose()
        except Exception:  # noqa: BLE001
            gap = pose = None
        h.log("v3_segment_end", step=step, **meta, result=result, gap_mm=gap, gripper_command=motion.gripper_command,
              robot_pose_wxyz=pose)
    except Exception:  # noqa: BLE001 -- logging only
        pass


def run_reham(h: ReHAMHarness, left_fr=None, right_fr=None, wrist_fr=None) -> str:
    """Execute one Astra V3 batch at a time on DROID. Only Astra can resume a suspended queue."""
    if left_fr is None or right_fr is None or wrist_fr is None:
        left_fr, right_fr, wrist_fr = h.capture_triplet()
    if getattr(h, "scene", None) is None:
        h.build_scene((left_fr, right_fr))

    protocol = ReHAMProtocol(h)
    motion = ReHAMMotion(h, protocol)
    obstacles = TransitObstacleMap()
    history, tools = deque(maxlen=6), deque(maxlen=2)
    pending = []
    feedback = {"kind": "initial", "reason": "initial_observation"}
    prior_error = last_grasp = last_release = None
    finish_review_pending = False
    # v9 P1 (spec B1-B3): the latest ok point measurements, the latest set_gripper(open) result, and a settle review
    # whose P1 fields are computed on the next (settled) views
    p1 = config.on("protocol_feedback")
    anchors = deque(maxlen=config.P_PROTOCOL_FEEDBACK.anchors_max)
    last_open = None
    settle_p1 = False
    # v9 P2: clear-view retract and checklist on a tentative finish; whole-object height on the settled views
    p2 = config.on("finish_review")
    release_settled = True

    while h.max_wall_s is None or h.elapsed() < h.max_wall_s:
        if h.astra.calls:
            left_fr, right_fr, wrist_fr = h.capture_triplet()
        captured = monotonic()
        if h.log_images:
            h.save_img(LEFT_CAMERA, left_fr.rgb)
            h.save_img(RIGHT_CAMERA, right_fr.rgb)
            h.save_img(WRIST_CAMERA, wrist_fr.rgb)
        motion.observe(left_fr, right_fr, wrist_fr)
        if settle_p1:
            settle_p1 = False
            extra = _settle_review_p1(motion, last_open) if p1 else {}
            if p2:
                extra.update(_settle_review_p2(motion))
            if extra:
                feedback = {**feedback, **extra}
                h.log("v9_p1_settle_review", **extra)
        for item in tools:
            item["age_at_model_request_s"] = captured - item["captured_at_s"]
            if config.on("protocol_feedback"):
                item["age_at_model_request_s"] = round(item["age_at_model_request_s"], 3)
        context = dict(
            feedback=feedback,
            current_segment=None,
            queue_remaining=pending,
            segment_history=list(history),
            gripper_command=motion.gripper_command,
            obstacle_map=obstacles.snapshot(),
            tool_results=list(tools),
            timing={
                **protocol.execution_timing(left_fr.step),
                "wall_s": round(h.elapsed(), 3),
                "model_s": round(h.timing.get("model", 0.0), 3),
                "tool_s": round(h.timing.get("measure", 0.0), 3),
            },
        )
        if p1:
            context["measured_anchors"] = list(anchors)
        started = monotonic()
        try:
            answer = protocol.request(left_fr, right_fr, wrist_fr, context)
        except ProtocolRepairError as exc:
            feedback = {"kind": "protocol_error", "reason": str(exc), "repair": exc.evidence}
            h.log("v3_protocol_repair", feedback=feedback)
            if prior_error == str(exc):
                return "blocked"
            prior_error = str(exc)
            continue
        except AstraError as exc:
            h.model_error = exc
            h.log("v3_model_error", reason=str(exc), code=exc.code)
            return "call_budget" if exc.code == "budget" else "model_error"
        finally:
            h.timing["model"] = h.timing.get("model", 0.0) + monotonic() - started

        prior_error = None
        queue = len(h.astra.calls)
        status = answer["status"]
        h.program = answer
        h.log("v3_contract", queue=queue, answer=answer)
        if status == "blocked":
            h.finished = False
            return "blocked"
        if status == "finish":
            max_steps = getattr(h.rb, "max_steps", None)
            if (finish_review_pending or max_steps is None
                    or not hasattr(h.rb, "step_hold") or h.rb.steps >= max_steps):
                h.finished = True
                return "finished"
            retract = None
            if p2:
                # P2: rise clear of a released object before the settle hold, so the review views see the scene
                retract = motion.clear_view_retract(max_steps - h.rb.steps, release_settled)
                if h.rb.steps >= max_steps:
                    h.finished = True
                    return "finished"
            hold_lost = None
            if p2:
                # P2 (P2-3): the hold reads the fingers every step, so a thin hold that slips is released before review
                held, hold_lost = motion.settle_hold(min(FINISH_SETTLE_STEPS, max_steps - h.rb.steps))
            else:
                held = h.rb.step_hold(min(FINISH_SETTLE_STEPS, max_steps - h.rb.steps))
            if h.rb.steps >= max_steps:
                h.finished = True
                return "finished"
            finish_review_pending = True
            feedback = {
                "kind": "execution_feedback",
                "reason": "finish_settle_review",
                "held_steps": held,
                "held_s": round(held / CONTROL_HZ, 3),
                "note": (
                    "Held latched pose for physical settling after tentative finish. "
                    "Inspect the current settled 3-view RGB to verify all required task relations, "
                    "static stability, clearance and release; execute corrective actions if needed, "
                    "or return status=finish again to confirm completion."
                ),
            }
            if p2:
                if retract is not None:
                    feedback["clear_view_retract"] = retract
                if hold_lost is not None:
                    # the thin hold's fingers went back to their closed stop during the hold: the hand holds nothing
                    feedback["thin_grip_lost_during_hold"] = hold_lost
                feedback["checklist"] = list(FINISH_CHECKLIST)
            h.log("v3_finish_settle_review", queue=queue, feedback=feedback)
            settle_p1 = p1 or p2
            continue
        if status == "measure":
            # P1 (spec A5): the harness's visual table estimate and the grip-site position for a point's local_geometry
            p1_kw = {"table_z": h.visual_table_z, "grip_site_xyz": h.rb.eef_pose()[1]} if p1 else {}
            result = measure(
                (left_fr, right_fr, wrist_fr),
                answer["measurements"],
                left_fr.step,
                h.seg,
                captured_at_s=captured,
                **p1_kw,
            )
            tools.append(result)
            if p1:
                for item in result["results"]:
                    if item.get("kind") == "point" and item.get("status") == "ok" and "point_world_m" in item:
                        anchors.append({"id": item["id"],
                                        "xyz_m": [_round(x, config.P_PROTOCOL_FEEDBACK.anchor_decimals) for x in item["point_world_m"]],
                                        "frame_id": result["frame_id"]})
            h.timing["measure"] = h.timing.get("measure", 0.0) + result["elapsed_s"]
            feedback = {
                "kind": "measurement_result",
                "reason": "requested_measurements_returned",
                "frame_id": left_fr.step,
                "status": result["status"],
                "request_ids": [m["id"] for m in result["results"]],
            }
            h.log("v3_measure", queue=queue, result=result)
            continue

        finish_review_pending = False
        obstacles.update(answer["obstacle_map"], left_fr.step)
        motion.set_obstacles(obstacles.snapshot())
        pending = []
        for i, segment in enumerate(answer["segments"]):
            meta = {"queue": queue, "index": i, "segment": segment}
            h.log("v3_segment_start", **meta)
            seg_start = h.rb.steps
            try:
                result = motion.execute(segment)
            except EpisodeStopped:
                if config.version() == "v9":
                    _close_cut_segment(h, motion, protocol, meta, seg_start)
                raise
            target = result.pop(P1_TARGET_KEY, None) if p1 else None
            pose = protocol.measured_pose()
            gap = round(1000.0 * h.rb.finger_opening(), 2)
            h.log(
                "v3_segment_end",
                **meta,
                result=result,
                gap_mm=gap,
                gripper_command=motion.gripper_command,
                robot_pose_wxyz=pose,
            )
            action = segment["candidates"][result.get("candidate", 0)]
            if action["gripper"] == "close":
                last_grasp = segment["object"]
            if action["gripper"] == "open":
                last_release, last_grasp = last_grasp, None
            if p2 and action["skill"] == "set_gripper":
                release_settled = action["gripper"] != "open" or bool(result["ok"])
            evidence = dict(result, measured_pose_wxyz=pose, measured_gap_mm=gap)
            entry = {
                "step": h.rb.steps,
                "queue": queue,
                "segment_id": segment["id"],
                "object": segment["object"],
                "skill": action["skill"],
                "profile": action["profile"],
                "status": "succeeded" if result["ok"] else "interrupted",
                "reason": result["reason"],
                "actions": result["actions"],
                "measured_gap_mm": gap,
            }
            if p1:
                entry["target_xyz_m"] = target
                if not result["ok"] and (stop := _stop_details(result)):
                    entry["stop"] = stop
                if action["skill"] == "set_gripper" and action["gripper"] == "open":
                    last_open = {"ok": bool(result["ok"]), "reason": result["reason"]}
            history.append(entry)
            h.ledger.append(entry)
            checkpoint = segment["checkpoint"]
            if not result["ok"] or checkpoint != "none":
                reason = result["reason"] if not result["ok"] else "visual_checkpoint"
                if reason == "visual_checkpoint":
                    obj = last_release if checkpoint == "released" else last_grasp
                    evidence.update(
                        state=checkpoint,
                        object=segment["checkpoint_object"] or obj,
                        semantic_verdict="awaiting_Astra_RGB_review",
                    )
                pending = [
                    {
                        **{k: s[k] for k in ("id", "object", "checkpoint", "checkpoint_object")},
                        "candidates": [
                            {k: c[k] for k in ("skill", "xyz_m", "quaternion_wxyz", "profile", "gripper")}
                            for c in s["candidates"]
                        ],
                    }
                    for s in answer["segments"][i + 1:]
                ]
                break
        else:
            reason = "batch_complete"
        feedback = {
            "kind": "execution_feedback",
            "reason": reason,
            "segment_id": segment["id"],
            "evidence": evidence,
            "remaining_segment_ids": [s["id"] for s in pending],
        }
        h.log("v3_handoff", queue=queue, feedback=feedback)
    return "timeout"
