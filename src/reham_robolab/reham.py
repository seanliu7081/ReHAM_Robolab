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

from . import contact_leash, limit_escape, thin_attach, config
from .body import JOINT_SLACK
from .close_gate import CloseMotionGate, TipAdvance, gate_scope
from .droid_model import DroidControllerModel, DroidSelfCollisionCheck, dls_joint_target
from .droid_sim import CONTROL_HZ, LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA
from .exceptions import EpisodeStopped, StageFailure
from .geometry import rot_err, rotvec_to_mat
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
        result = super().execute(req, resp, snap, grip, finger)
        if result.status != "done":
            raise StageFailure(result.status, request=req.request_id, detail=result.info)
        return result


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

    def _pad_component(self, R, p, opening, max_radius=HELD_MAX_RADIUS):
        """Measured connected surface through the calibrated pads in the captured views, excluding flat support planes."""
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
            (np.abs(local[:, 0]) <= 0.5 * opening + 0.008)
            & (np.abs(local[:, 1]) < geom["pad_y"] + 0.008)
            & (local[:, 2] >= z_lo)
            & (local[:, 2] <= z_hi)
        )
        if seed.any():
            tree = cKDTree(candidates)
            _, labels = connected_components(tree.sparse_distance_matrix(tree, 0.008, output_type="coo_matrix"))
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
            return self._thin_unmodelled(name, len(pts_sam), len(pts_pad)) if thin else False
        name = name or "held object"
        local = (pts - p) @ R
        c_pad = np.array([0.0, 0.0, np.mean(h.gripper_geom["pad_z"])])
        radius = np.linalg.norm(local - c_pad, axis=1)
        keep = radius <= HELD_MAX_RADIUS
        if keep.sum() < 3:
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
                # v9 F4: a thin grip sits at or below 2 mm; it is lost once the finger is back at its closed stop.
                self._thin_low = self._thin_low + 1 if thin_attach.at_stop(gap, self.h.rm) else 0
                lost = self._thin_low >= config.P_THIN_ATTACH.release_readings
                if lost:
                    self.h.log("v9_f4_thin_release", gap_mm=round(1e3 * gap, 4), readings=self._thin_low)
            else:
                lost = gap <= 0.002
                if lost and config.on("thin_attach") and thin_attach.off_stop(gap, self.h.rm):
                    self._grip_handover(gap)
                    return None
            if lost or gap >= self.gap_floor + 0.006:
                self._detach()
                return "grip_lost" if lost else "gap_rise"
            self.gap_floor = min(self.gap_floor, gap)
        return None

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

        def predict(displacement):
            disp = np.asarray(displacement, dtype=float)
            Rg = rotvec_to_mat(disp[3:]) @ R0
            pg = p0 + disp[:3]
            q_cmd = dls_joint_target(cm.rm, q7, Rg, pg, posture, lam=cm.lam, null_gain=cm.null_gain)
            if bias is not None:
                q_cmd = q_cmd + bias  # F5 escape bias, before the actuator clip as in DroidSimRobot.step(q_bias=)
            q_act = self.rb.actuator_target(q_cmd, tau_load)
            q_next, _ = cm.predict_joint_step(q7, qd7, q_act, tau_load)
            return q_next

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
        result = self._contact_run(candidate, Rg, pg, name)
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
        close_gate = f0_event = f0_scope = None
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
            self.gripper_command = candidate["gripper"]
            self.gaps.clear()
            if self.gripper_command == "open":
                self._detach()
                self.grasp_name = self.close_pose = None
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
        last_stop, self._obstacle_stop = self._obstacle_stop, None
        emergency_braking = False
        nearing_pinned = 0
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

        if why := self._self_collision():
            return False, why, {}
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
            df = force - force0
            f_ext = float(np.linalg.norm(df))
            if f2 is not None:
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
            posture_step = posture_base
            predict = self._contact_predictor(q_full, posture_base)
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            brake = (prev_gap < 0.04) | (zero_gap < 0.015)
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
            escape_args, escape_kw = ((), {}) if q_bias is None else ((q_bias,), {"q_bias": q_bias})
            if moving and blocked.any():
                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                return joint_stop(j, pred_gap)
            command = fraction * displacement
            if moving:
                finger = float(np.clip((q_full[7] - q_full[8]) / 2.0, -0.005, 0.04))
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
                nearing_pinned = nearing_pinned + 1 if pinned is not None else 0
                if nearing_pinned >= 4:
                    return joint_stop(pinned, pred_gap)
                if contact_law:
                    p_set = p + command[:3]
                if f2 is not None:
                    f2.commanded(p, command[:3], contact_law)
            try:
                rb.step(rotvec_to_mat(command[3:]) @ R, p + command[:3], grip=grip, posture=posture_step, **escape_kw)
            finally:
                if brake.any():
                    rb.posture = posture_base
                    if hasattr(rb, "ctrl"):
                        rb.ctrl.update_initial_joints(posture_base)
            if f2 is not None:
                # Prediction for the lag test and the applied target for the observer-bias model (harness's own command).
                f2.after_step(q_before, q_pred, getattr(rb, "last_q_applied", None), getattr(rb, "last_tau_load", None))
            if why := self._self_collision():
                return self._guard_stop(False, why, {})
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
            if blocked.any():
                j = int(np.argmin(np.where(blocked, gap, np.inf)))
                detail = {
                    "joint": j + 1,
                    "q": round(float(q_after[j]), 4),
                    "margin_rad": round(float(gap[j]), 4),
                }
                if config.on("protocol_feedback"):
                    detail.update(self._limit_direction(q_after, j))  # P1 (spec B6)
                return self._guard_stop(False, "joint_limit", detail)
            if moving:
                detail, measured, _ = check_obstacle(rb.eef_pose()[1], q_pred, q_zero, q_after, baseline)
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

    def held_heights(self):
        """P1 finish_settle_review (spec B3): grip-site height and the lowest point of the measured RGB-D cluster between
        the pads (_pad_component on the current frames, at the current pose and opening) above the harness's visual
        table estimate. Run-time signals only."""
        R, p = self.rb.eef_pose()
        table_z = float(self.h.visual_table_z)
        pts = self._pad_component(R, p, self.rb.finger_opening()) if self.frames else np.empty((0, 3))
        return {"grip_site": _round(p[2] - table_z, 3),
                "lowest_point_between_pads": _round(pts[:, 2].min() - table_z, 3) if len(pts) else None}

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
            else:
                for i, c, R, p in group:
                    self._obstacle_stop = saved_stop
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
                    if ok or self.rb.steps != start or why == "robot_self_collision":
                        break
            if ok or self.rb.steps != start or why == "robot_self_collision":
                break
        if not ok and self.rb.steps == start and self._obstacle_stop is None and first_stop is not None:
            self._obstacle_stop = first_stop
        result = dict(ok=ok, reason=why, actions=self.rb.steps - start, **detail)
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
            if extra := _settle_review_p1(motion, last_open):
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
            h.log("v3_finish_settle_review", queue=queue, feedback=feedback)
            settle_p1 = p1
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
