"""S2 perception: multi-view RGB-D fusion into a voxel scene map + object models.

* SceneMap: 1 cm voxels with UNKNOWN / FREE / OCC state, object labels, shadow
  labels (unknown space hidden under an object's visible surface belongs to it),
  ESDF queries with per-object exclusions.
* ObjectModel: fused surface points + a 2.5D solid (per-cell top height above a
  support) for inside tests, extents, principal axes.
* Region growing on depth as a segmentation fallback.
* NearField: exact near-contact distances (observed surface points, unknown voxel cubes) for the
  places where the 1 cm voxel ESDF is too coarse (grasping, placing, operating parts).
"""
from __future__ import annotations

from traceplan.support import support_distance
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

from . import config
from .self_clearance import out_of_view_prior, seen_clear_index

UNKNOWN, FREE, OCC = -1, 0, 1


def voxel_down(pts, s):
    if len(pts) == 0:
        return pts
    k = np.floor(pts / s).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return pts[idx]


def depth_disproves_points(frame, points, margin, occlusion_mask=None):
    """Identify points that a current depth ray sees through, protecting foreground edges."""
    gone = np.zeros(len(points), bool)
    if not len(points):
        return gone
    uv, z = frame.project(points)
    u, v = np.floor(uv).T
    h, w = frame.depth.shape
    indices = np.flatnonzero((z > 0.03) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    ui, vi = u[indices].astype(int), v[indices].astype(int)
    d = frame.depth
    through = np.where(d >= 10.0, 100.0, np.where(d > 0.02, d, 0.0))
    # A far-clipped return sees through. A missing return or nearby foreground does not.
    dmin = ndimage.minimum_filter(through, size=3)[vi, ui]
    gone[indices] = (dmin > 0.03) & (z[indices] < dmin - margin)
    if occlusion_mask is not None:
        gone[indices] &= ~occlusion_mask[vi, ui]
    return gone


def hull_surface_samples(pts, spacing=0.006):
    """Points on the surface of the convex hull of `pts` (N,3), about `spacing` apart, plus the hull
    vertices. Returns an empty array when the points are degenerate (flat / collinear)."""
    pts = np.asarray(pts, float)
    if len(pts) < 8:
        return np.zeros((0, 3))
    try:
        hull = ConvexHull(pts)
    except Exception:
        return np.zeros((0, 3))
    out = [pts[hull.vertices]]
    for tri in hull.simplices:
        a, b, c = pts[tri]
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing))
        if n < 1:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        u, v = i[keep] / n, j[keep] / n
        out.append(a + u[:, None] * (b - a) + v[:, None] * (c - a))
    return voxel_down(np.concatenate(out), 0.5 * spacing)


def estimate_table_z(frame, base_xy, reach=1.2):
    pts, _ = frame.backproject(mask=~frame.robot_mask, stride=2)
    dx = pts[:, 0] - base_xy[0]
    sel = (dx > 0.05) & (dx < reach) & (np.abs(pts[:, 1] - base_xy[1]) < 0.8)
    z = pts[sel, 2]
    bins = np.arange(z.min(), z.max() + 0.004, 0.004)
    h, e = np.histogram(z, bins=bins)
    k = int(np.argmax(h))
    near = z[(z > e[k] - 0.004) & (z < e[k + 1] + 0.004)]
    return float(np.median(near))


def estimate_table_support(frames, base_xy, reach=1.15):
    """Estimate primary horizontal tabletop height and XY bounds from calibrated external RGB-D."""
    clouds = []
    for fr in frames:
        pts, _ = fr.backproject(mask=~fr.robot_mask, stride=2)
        if len(pts):
            clouds.append(pts)
    if not clouds:
        return 0.0, (0.15, 0.95, -0.35, 0.55)
    pts = np.concatenate(clouds, axis=0)
    dx = pts[:, 0] - base_xy[0]
    sel = (dx > 0.12) & (dx < reach) & (np.abs(pts[:, 1] - base_xy[1]) < 0.70) & (pts[:, 2] > -0.35) & (pts[:, 2] < 0.45)
    if sel.sum() < 50:
        return 0.0, (0.15, 0.95, -0.35, 0.55)
    sub = pts[sel]
    z = sub[:, 2]
    bins = np.arange(z.min(), z.max() + 0.006, 0.006)
    h, e = np.histogram(z, bins=bins)
    k = int(np.argmax(h))
    inliers = sub[(z > e[k] - 0.008) & (z < e[k + 1] + 0.008)]
    tz = float(np.median(inliers[:, 2]))
    x_lo, y_lo = np.percentile(inliers[:, :2], 2.0, axis=0)
    x_hi, y_hi = np.percentile(inliers[:, :2], 98.0, axis=0)
    return tz, (float(x_lo), float(x_hi), float(y_lo), float(y_hi))


@dataclass
class ObjectModel:
    oid: int
    name: str
    category: str
    role: str
    support_z: float
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    part_of: int | None = None
    cell: float = 0.005
    pixel_hint: tuple | None = None
    views: list = field(default_factory=list)
    held: bool = False
    prompts: list = field(default_factory=list)      # all of S1's segmenter prompts for it (category = the first)
    voxel_labels: bool = False                  # exact cloud and occupancy share temporary target labels

    def add_points(self, pts, max_points=40000):
        pts = np.asarray(pts, float)
        if len(pts) == 0:
            return
        pts = pts[pts[:, 2] > self.support_z + 0.003]
        self.points = voxel_down(np.concatenate([self.points, pts], 0), 0.003)
        if len(self.points) > max_points:
            self.points = self.points[np.random.default_rng(0).choice(len(self.points), max_points, replace=False)]
        self._finalize()

    def set_points(self, pts):
        self.points = voxel_down(np.asarray(pts, float), 0.003)
        self._finalize()

    def _finalize(self):
        p = self.points
        if len(p) == 0:
            self.hm = None
            return
        self.tree = cKDTree(p)
        self.lo_xy = p[:, :2].min(0) - 2 * self.cell
        n = np.ceil((p[:, :2].max(0) + 2 * self.cell - self.lo_xy) / self.cell).astype(int) + 1
        hm = np.full(n, -np.inf)
        ij = np.floor((p[:, :2] - self.lo_xy) / self.cell).astype(int)
        np.maximum.at(hm, (ij[:, 0], ij[:, 1]), p[:, 2])
        # close small holes (unseen cells inside the footprint)
        filled = ndimage.grey_closing(np.where(np.isfinite(hm), hm, -10.0), size=(3, 3))
        filled[filled < -5] = -np.inf
        self.hm = filled
        self.bottom_z = self.support_z if not self.held else float(p[:, 2].min())

    # ------------------------------------------------------------ geometry
    @property
    def centroid(self):
        return self.points.mean(0)

    @property
    def top_z(self):
        return float(np.percentile(self.points[:, 2], 99.5))

    @property
    def bbox(self):
        return self.points.min(0), self.points.max(0)

    def footprint_center(self):
        """Centre of the top-view footprint (mid-range of xy extents of the solid)."""
        if self.hm is None:
            return self.centroid[:2]
        ij = np.argwhere(np.isfinite(self.hm))
        xy = self.lo_xy + (ij + 0.5) * self.cell
        return 0.5 * (xy.min(0) + xy.max(0))

    def footprint_xy(self):
        ij = np.argwhere(np.isfinite(self.hm))
        return self.lo_xy + (ij + 0.5) * self.cell

    def principal_axes_xy(self, pts=None):
        p = (self.points if pts is None else pts)[:, :2]
        c = p.mean(0)
        w, v = np.linalg.eigh(np.cov((p - c).T) + 1e-9 * np.eye(2))
        return c, v[:, 1], v[:, 0], np.sqrt(np.maximum(w[::-1], 0))

    def inside(self, pts, tol=0.0):
        """Points (N,3) inside the 2.5D solid (cell occupied and bottom <= z <= top)."""
        pts = np.asarray(pts, float)
        if self.hm is None or len(pts) == 0:
            return np.zeros(len(pts), bool)
        ij = np.floor((pts[:, :2] - self.lo_xy) / self.cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.hm.shape[0]) & (ij[:, 1] < self.hm.shape[1])
        res = np.zeros(len(pts), bool)
        top = np.full(len(pts), -np.inf)
        top[ok] = self.hm[ij[ok, 0], ij[ok, 1]]
        res = ok & np.isfinite(top) & (pts[:, 2] <= top + tol) & (pts[:, 2] >= self.bottom_z - tol)
        return res

    def surface_distance(self, pts):
        if len(self.points) == 0:
            return np.full(len(pts), np.inf)
        d, _ = self.tree.query(np.asarray(pts, float), k=1)
        return d

    def signed_clearance(self, pts):
        """Distance to the object's surface, negative if the point is inside its solid."""
        d = self.surface_distance(pts)
        ins = self.inside(pts, tol=-0.002)
        return np.where(ins, -d, d)

    def summary(self):
        lo, hi = self.bbox
        return {"id": self.oid, "name": self.name, "category": self.category, "role": self.role,
                "centroid": np.round(self.centroid, 3).tolist(), "size": np.round(hi - lo, 3).tolist(),
                "top_z": round(self.top_z, 3), "n_points": int(len(self.points)), "held": self.held}


class SceneMap:
    def __init__(self, lo, hi, res=0.01, table_z=None, table_xy=None):
        self.lo = np.asarray(lo, float)
        self.res = float(res)
        self.shape = tuple(int(x) for x in np.ceil((np.asarray(hi, float) - self.lo) / res))
        self.hi = self.lo + np.array(self.shape) * res
        self.state = np.full(self.shape, UNKNOWN, np.int8)
        self.seen = np.zeros(self.shape, bool)          # ever inside a camera frustum, including occluded voxels
        self.seen_clear = np.zeros(self.shape, bool)    # v9 F1.1: ever in a frustum outside the robot's own silhouette
        self.prior_free = np.zeros(self.shape, bool)    # reversible FREE decisions without a ray or sweep
        self.out_of_view_free_z = None
        self.robot_zone = None
        self.inferred = np.zeros(self.shape, bool)
        self.label = np.zeros(self.shape, np.int16)
        self.shadow = np.zeros(self.shape, np.int16)
        self.skin = np.zeros(self.shape, bool)        # voxels straddling / just in front of an observed surface
        self.cloud = np.zeros((0, 3))                 # observed surface points (3 mm), free-space carved
        self._chunks = []
        self.cloud_version = 0
        self.table_z = table_z
        self.table_xy = table_xy
        g = [self.lo[i] + (np.arange(self.shape[i]) + 0.5) * res for i in range(3)]
        self.centers = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        self.version = 0
        self._cache = {}

    def plane_distance(self, points):
        return support_distance(points, self.table_z, self.table_xy)

    def _table_points(self, points):
        if self.table_z is None:
            return np.zeros(len(points), bool)
        on_top = np.abs(points[:, 2] - self.table_z) <= 0.008
        if self.table_xy is not None:
            xmin, xmax, ymin, ymax = self.table_xy
            on_top &= ((points[:, 0] >= xmin) & (points[:, 0] <= xmax)
                       & (points[:, 1] >= ymin) & (points[:, 1] <= ymax))
        return on_top

    # ------------------------------------------------------------ indexing
    def index(self, pts):
        return np.floor((np.asarray(pts, float) - self.lo) / self.res).astype(int)

    def inside(self, idx):
        return np.all((idx >= 0) & (idx < np.array(self.shape)), axis=-1)

    def layer(self, z):
        """Index of the voxel layer whose lower face is at height z, for heights that sit on a layer boundary by
        construction (table top, free-above rules). Snapped: (z - lo) / res is computed in floating point and an
        exact 6.0 can come out as 5.999..., which a bare floor turns into the layer below."""
        return int(np.floor((z - self.lo[2]) / self.res + 1e-6))

    def _touch(self):
        self.version += 1
        self._cache.clear()

    def _retract_free_priors(self):
        if self.prior_free.any():
            self.state[self.prior_free & (self.state == FREE)] = UNKNOWN
            self.prior_free.fill(False)

    def _apply_free_priors(self):
        """Mark the base and unseen headroom, keeping measured geometry and inferred solids."""
        if self.robot_zone is None and self.out_of_view_free_z is None:
            return
        unknown = (self.state == UNKNOWN) & ~self.inferred
        xyz = self.centers.reshape(*self.shape, 3)
        if self.robot_zone is not None:
            cx, cy, radius, z_min, z_max = self.robot_zone
            xy = xyz[:, :, 0, :2]
            base_xy = (xy[..., 0] - cx) ** 2 + (xy[..., 1] - cy) ** 2 <= radius ** 2
            z = xyz[0, 0, :, 2]
            self.prior_free |= unknown & base_xy[..., None] & ((z >= z_min) & (z <= z_max))
        if self.out_of_view_free_z is not None and self.table_z is not None and config.on("self_clearance"):
            # F1.1 + F1.2 (v9 plan §2.1): neither the arm's own occlusion nor the low mount plate near the base
            # keeps unseen headroom unknown
            base_axis = None if self.robot_zone is None else self.robot_zone[:2]     # rm.root_p[:2] (reham.py:179)
            self.prior_free |= out_of_view_prior(self.state, self.label, unknown, self.seen, self.seen_clear,
                                                 xyz[0, 0, :, 2], xyz[:, :, 0, :2], self.table_z, self.table_xy,
                                                 base_axis, self.out_of_view_free_z, self.res)
        elif self.out_of_view_free_z is not None and self.table_z is not None:
            z = xyz[0, 0, :, 2]
            high_columns = (self.state[:, :, z > self.table_z + 0.25] == OCC).any(axis=2)
            protected = high_columns
            if self.table_xy is not None:
                xmin, xmax, ymin, ymax = self.table_xy
                x, y = xyz[:, :, 0, 0], xyz[:, :, 0, 1]
                off_table = ((x < xmin - 0.03) | (x > xmax + 0.03)
                             | (y < ymin - 0.03) | (y > ymax + 0.03))
                # Even a low return outside the tabletop can belong to a taller structure.
                protected = high_columns | (off_table & (self.state == OCC).any(axis=2))
            far_from_obstacles = ~protected
            if protected.any():
                far_from_obstacles = ndimage.distance_transform_edt(~protected, sampling=self.res) > 0.10 + 1e-9
            self.prior_free |= unknown & ~self.seen & far_from_obstacles[..., None] & (z >= self.out_of_view_free_z)
        self.state[self.prior_free] = FREE

    # ------------------------------------------------------------ updates
    def integrate(self, frame, labels=None, extra_mask=None, held_box=None, held_points=None):
        """Fuse one RGB-D frame. labels: (H,W) int16 object ids (0 = unlabeled).

        Occluded space behind the arm or payload retains its previous state.
        held_box: optional (R, p, lo, hi): depth points inside this box (the held object's volume in the hand frame
        at capture) are the held object itself and never enter the map. held_points
        are current pad-connected world-space returns, even if the model update was rejected.
        """
        self._retract_free_priors()
        H, W = frame.depth.shape
        st = self.state.reshape(-1)
        lb = self.label.reshape(-1)
        uv, z = frame.project(self.centers)
        u = np.floor(uv[:, 0])
        v = np.floor(uv[:, 1])
        ok = (z > 0.03) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(ok)[0]
        self.seen.flat[idx] = True
        ui = u[idx].astype(int)
        vi = v[idx].astype(int)
        if config.on("self_clearance"):        # F1.1: space behind the robot's own silhouette is not seen through this frame
            self.seen_clear.flat[seen_clear_index(idx, ui, vi, frame.robot_mask)] = True
        d = frame.depth[vi, ui]
        zz = z[idx]
        carve = zz < d - 1.5 * self.res
        sel = idx[carve]
        # An occupied voxel's centre can see sky while a measured point in
        # its corner projects behind the robot. Test those cells' witnesses first.
        occupied = st[sel] == OCC
        occupied_to_check = sel[occupied]
        sel = sel[~occupied]
        st[sel] = FREE
        self.inferred.reshape(-1)[sel] = False
        lb[sel] = 0
        # skin: voxels the carving test leaves unknown only because an observed surface passes through or
        # right behind them; their obstacle content is that surface, which the point cloud represents exactly
        band = (zz >= d - 1.5 * self.res) & (zz < d + 0.5 * self.res)
        self.skin.reshape(-1)[idx[band]] = True
        mask = frame.robot_mask
        # With the attachment pose, use the measured 3D return below. A
        # foreground obstacle can overlap the projected payload silhouette.
        if extra_mask is not None and held_box is None:
            mask = mask | extra_mask
        mask = ndimage.binary_dilation(mask, iterations=2)
        pts, rc = frame.backproject(mask=~mask)
        if held_box is not None and len(pts):
            Rb, pb, blo, bhi = held_box
            L = (pts - pb) @ Rb
            keep = ~np.all((L >= blo) & (L <= bhi), axis=1)
            pts, rc = pts[keep], rc[keep]
        if held_points is not None and len(held_points) and len(pts):
            # query's upper bound is exclusive; retain the inclusive 12 mm surface band.
            distance, _ = cKDTree(held_points).query(pts, distance_upper_bound=np.nextafter(.012, np.inf))
            keep = ~np.isfinite(distance)
            pts, rc = pts[keep], rc[keep]
        # Rays still carve up to the raw depth. The tabletop itself is represented by its
        # analytic support, so neither the cloud nor the OCC grid gets a second copy.
        support = self._table_points(pts)
        hit = self.index(pts[support])
        hit = hit[self.inside(hit)]
        if len(hit):
            keys = tuple(hit.T)
            self.state[keys] = np.where(self.state[keys] == UNKNOWN, FREE, self.state[keys])
        pts, rc = pts[~support], rc[~support]
        self._update_cloud(frame, pts, occupied_to_check)
        vix = self.index(pts)
        ins = self.inside(vix)
        vix, rc = vix[ins], rc[ins]
        lin = np.ravel_multi_index(vix.T, self.shape)
        st[lin] = OCC
        if labels is not None:
            lab = labels[rc[:, 0], rc[:, 1]]
            has = lab != 0
            lb[lin[has]] = lab[has]
        self._touch()

    def _update_cloud(self, frame, pts, occupied_to_check):
        """Remove earlier cloud points this view sees through (they are gone), then add this view's points."""
        keep = np.all((pts >= self.lo) & (pts < self.hi), axis=1)
        observed = pts[keep]
        fresh = self._downsample_cloud(observed)
        old_pts = np.concatenate(self._chunks) if self._chunks else np.empty((0, 3))
        gone = depth_disproves_points(frame, old_pts, 0.006, occlusion_mask=frame.robot_mask)
        self._chunks = [old_pts[~gone], fresh]
        if gone.any():
            removed = np.ravel_multi_index(self.index(old_pts[gone]).T, self.shape)
            unlabelled = (self.state.flat[removed] == OCC) & (self.label.flat[removed] == 0)
            occupied_to_check = np.concatenate((occupied_to_check, removed[unlabelled]))
        if len(occupied_to_check):
            surviving = np.ravel_multi_index(self.index(np.concatenate(self._chunks)).T, self.shape)
            empty = np.setdiff1d(occupied_to_check, surviving)
            self.state.flat[empty] = FREE
            self.inferred.flat[empty] = False
            self.label.flat[empty] = 0
        self.cloud_version += 1

    def _downsample_cloud(self, pts):
        # A 3 mm sampling cell can straddle two occupancy cells. Retain a witness in each
        # measured occupancy cell so that a later observation can remove its stale occupancy.
        sampled = voxel_down(pts, 0.003)
        if len(sampled) == len(pts):
            return sampled
        cells = np.ravel_multi_index(self.index(pts).T, self.shape)
        occupied, first = np.unique(cells, return_index=True)
        sampled_cells = np.ravel_multi_index(self.index(sampled).T, self.shape)
        missing = ~np.isin(occupied, sampled_cells)
        return np.concatenate((sampled, pts[first[missing]]))

    def merge_cloud(self):
        if len(self._chunks) > 1 or (self._chunks and len(self.cloud) != len(self._chunks[0])):
            allp = np.concatenate(self._chunks, 0) if self._chunks else np.zeros((0, 3))
            self._chunks = [self._downsample_cloud(allp)]
        self.cloud = self._chunks[0] if self._chunks else np.zeros((0, 3))

    def carve_points(self, pts, radius):
        """Mark voxels within radius of points as FREE (robot body occupies them now)."""
        if len(pts) == 0:
            return
        r = int(np.ceil(radius / self.res))
        idx = self.index(pts)
        idx = idx[self.inside(idx)]
        if len(idx) == 0:
            return
        m = np.zeros(self.shape, bool)
        m[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        if r > 0:
            # full 26-neighbourhood: a diamond-shaped (6-connected) dilation leaves diagonal neighbours unknown
            m = ndimage.binary_dilation(m, structure=np.ones((3, 3, 3), bool), iterations=max(1, r - 1))
        clear = m & ((self.state == UNKNOWN) | self.prior_free)
        if clear.any():                  # a new version only when the geometry changed (TRACE certificates key on it)
            self.state[clear] = FREE
            self.prior_free[clear] = False
            self.inferred[clear] = False
            self._touch()

    def carve_hulls(self, hulls):
        """Mark non-occupied voxels inside posed convex hulls as FREE.
        hulls: list of (delaunay_in_body_frame, R (3,3), p (3,), corners_world (K,3))."""
        changed = False
        for tri, R, p, corners in hulls:
            lo = np.clip(self.index(corners.min(0)), 0, np.array(self.shape) - 1)
            hi = np.clip(self.index(corners.max(0)), 0, np.array(self.shape) - 1)
            if np.any(hi < lo):
                continue
            sub = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i] + 1) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
            ctr = self.lo + (sub + 0.5) * self.res
            ins = tri.find_simplex((ctr - p) @ R) >= 0
            sel = sub[ins]
            if len(sel):
                st = self.state[sel[:, 0], sel[:, 1], sel[:, 2]]
                keep = st != OCC
                ix = tuple(sel[keep].T)
                self.state[ix] = FREE
                self.prior_free[ix] = False
                self.inferred[ix] = False
                changed = True
        if changed:
            self._touch()

    def clear_disproved_near(self, frames, query, radius):
        """Retire unlabelled witnesses seen through in a current view before testing local clearance."""
        self.merge_cloud()
        points = self.cloud
        nearby = np.flatnonzero(np.all((points >= query.min(0) - radius) &
                                       (points <= query.max(0) + radius), axis=1))
        if not len(nearby):
            return
        cells = np.ravel_multi_index(self.index(points).T, self.shape)
        candidates = nearby[self.label.flat[cells[nearby]] == 0]
        if not len(candidates):
            return
        gone = np.logical_or.reduce([
            depth_disproves_points(fr, points[candidates], .006, occlusion_mask=fr.robot_mask) for fr in frames
        ])
        if gone.any():
            removed = candidates[gone]
            self._remove_cloud_samples(points, cells, removed, cells[removed])

    def clear_box(self, R, p, lo, hi, margin, observed_world):
        """Remove unlabelled target returns at acquisition and empty voxels inside its measured hull."""
        observed_world = np.asarray(observed_world, float)
        if not len(observed_world):
            return 0
        planes = None
        if len(observed_world) >= 12 and np.all(np.ptp(observed_world, axis=0) >= .020):
            try:
                planes = ConvexHull(observed_world).equations
            except QhullError:
                pass  # An oblique plane can span all three world axes without enclosing a volume.

        def in_box(xyz):
            local = (xyz - p) @ R
            return np.all((local >= lo - margin) & (local <= hi + margin), axis=1)

        def in_hull(xyz, tolerance):
            result = np.zeros(len(xyz), bool)
            if planes is not None:
                for start in range(0, len(xyz), 1024):
                    block = slice(start, start + 1024)
                    result[block] = np.max(xyz[block] @ planes[:, :3].T + planes[:, 3], axis=1) <= tolerance
            return result

        points = np.concatenate(self._chunks) if self._chunks else np.empty((0, 3))
        cells = np.ravel_multi_index(self.index(points).T, self.shape)
        candidates = np.flatnonzero(in_box(points) & (self.label.flat[cells] == 0) & ~self._table_points(points))
        distances = cKDTree(observed_world).query(points[candidates], k=1)[0]
        # One eroded pixel can place a real contour up to 11 mm beyond its segmented samples.
        removed = candidates[(distances <= .0115) | in_hull(points[candidates], .002)]
        to_clear = cells[removed]
        if planes is not None:
            active = np.flatnonzero(((self.state == OCC) | self.inferred) & (self.label == 0))
            centers = self.centers[active]
            nearby = active[in_box(centers) & ~self._table_points(centers)]
            interior = nearby[in_hull(self.centers[nearby], -.002)]
            to_clear = np.concatenate((to_clear, interior))
        self._remove_cloud_samples(points, cells, removed, to_clear)
        return len(removed)

    def _remove_cloud_samples(self, points, cells, removed, to_clear):
        """Keep a cell occupied while any independent surface sample in it survives."""
        keep = np.ones(len(points), bool)
        keep[removed] = False
        empty = np.setdiff1d(to_clear, cells[keep])
        if len(empty):
            self.state.flat[empty] = FREE
            self.prior_free.flat[empty] = False
            self.inferred.flat[empty] = False
        if len(removed):
            self._chunks = [points[keep]]
            self.cloud_version += 1
            self.merge_cloud()
        if len(empty) or len(removed):
            self._touch()

    def add_surface(self, pts):
        """Observed surface points from touch (a contact the cameras did not show): into the surface cloud and as
        occupied, unlabelled voxels."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        idx = self.index(pts)
        ok = self.inside(idx)
        if not ok.any():
            return
        self._chunks.append(self._downsample_cloud(pts[ok]))
        self.cloud_version += 1
        self.merge_cloud()
        ii = tuple(idx[ok].T)
        self.state[ii] = OCC
        self.prior_free[ii] = False
        self.skin[ii] = True
        self._touch()

    def clear_label(self, oid):
        sel = (self.label == oid) | (self.shadow == oid)
        self.state[sel] = FREE
        self.prior_free[sel] = False
        self.inferred[sel] = False
        self.label[sel] = 0
        self.shadow[sel] = 0
        self._touch()

    def insert_object(self, obj: ObjectModel, seen_free=None, force=False, hollow=False, shell=0.02):
        """Insert an object model's solid (surface points + 2.5D fill) with its label. The fill below the observed
        surface is an inference: it never overwrites space a camera saw free (now: FREE in this map; earlier:
        seen_free, the remembered free space), so a cavity under a roof that a camera has looked into stays free.
        force: the object has just been put there (released): its whole solid is occupied whatever was seen before.
        hollow: a container (something is put in it): the fill is only a wall's thickness (`shell`) below its
        observed surface; the unseen space its walls and roof enclose stays as it was (unknown until a camera looks
        in), not inferred solid."""
        pts = obj.points
        if len(pts) == 0:
            return
        idx = self.index(pts)
        idx = idx[self.inside(idx)]
        surface_cells = tuple(idx.T)
        self.state[surface_cells] = OCC
        self.prior_free[surface_cells] = False
        self.label[surface_cells] = obj.oid
        # fill the column below the surface down to the object's bottom
        lo, hi = obj.bbox
        a = self.index(np.array([lo[0], lo[1], obj.bottom_z]))
        b = self.index(np.array([hi[0], hi[1], hi[2]]))
        a = np.clip(a, 0, np.array(self.shape) - 1)
        b = np.clip(b, 0, np.array(self.shape) - 1)
        sub = self.centers.reshape(*self.shape, 3)[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1].reshape(-1, 3)
        ins = obj.inside(sub, tol=0.0)
        if ins.any():
            idx2 = self.index(sub[ins])
            idx2 = idx2[self.inside(idx2)]
            if hollow and not force and len(idx2):
                kt = np.full(self.shape[:2], -1, int)            # the observed surface's top voxel per column
                np.maximum.at(kt, (idx[:, 0], idx[:, 1]), idx[:, 2])
                depth = kt[idx2[:, 0], idx2[:, 1]] - idx2[:, 2]
                idx2 = idx2[(depth >= 0) & (depth <= max(1, int(round(shell / self.res))))]
            if not force:
                ii = (idx2[:, 0], idx2[:, 1], idx2[:, 2])
                keep = (self.state[ii] != FREE) | self.prior_free[ii]
                if seen_free is not None:
                    keep &= ~seen_free[ii]
                idx2 = idx2[keep]
            solid_cells = tuple(idx2.T)
            self.state[solid_cells] = OCC
            self.prior_free[solid_cells] = False
            self.label[solid_cells] = obj.oid
        self._touch()

    def propagate_label(self, obj, radius_vox=1):
        """Unlabelled occupied / unknown voxels touching an object's points belong to that object."""
        if len(obj.points) == 0:
            return
        idx = self.index(obj.points)
        idx = idx[self.inside(idx)]
        m = np.zeros(self.shape, bool)
        m[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        m = ndimage.binary_dilation(m, iterations=radius_vox)
        occ = m & (self.state == OCC) & (self.label == 0)
        self.label[occ] = obj.oid
        unk = m & (self.state == UNKNOWN) & (self.shadow == 0)
        self.shadow[unk] = obj.oid
        self._touch()

    def _infer_table_solids(self):
        """Fill occluded columns of compact measured surfaces above the support plane."""
        self.inferred.fill(False)
        if self.table_z is None:
            return
        tz = getattr(self, "visual_table_z", None)
        tz = self.table_z if tz is None else tz
        txy = getattr(self, "table_xy", None)
        k0 = int(np.clip(self.layer(tz), 0, self.shape[2] - 2))
        k_lo = min(k0 + 3, self.shape[2])
        k_hi = int(np.clip(self.layer(tz + .30), k_lo + 1, self.shape[2]))
        if k_lo >= k_hi:
            return
        band = self.state[:, :, k_lo:k_hi] == OCC
        tall = (self.state[:, :, k_hi:] == OCC).any(axis=2)
        neighbors = np.ones((3, 3), bool)
        components, _ = ndimage.label(band.any(axis=2), structure=neighbors)
        free = (self.state[:, :, k0 + 1:k_hi] == FREE).any(axis=2)
        for component, bounds in enumerate(ndimage.find_objects(components), 1):
            if any(axis.stop - axis.start > 20 for axis in bounds):
                continue
            if txy is not None:
                cx = self.lo[0] + 0.5 * (bounds[0].start + bounds[0].stop) * self.res
                cy = self.lo[1] + 0.5 * (bounds[1].start + bounds[1].stop) * self.res
                if not (txy[0] - 0.03 <= cx <= txy[1] + 0.03 and txy[2] - 0.03 <= cy <= txy[3] + 0.03):
                    continue
            # One-cell border lets closing bridge isolated sampling gaps at a curved edge.
            roi = tuple(slice(max(0, axis.start - 1), min(n, axis.stop + 1))
                        for axis, n in zip(bounds, self.shape[:2]))
            mask = components[roi] == component
            if mask.sum() > 220 or tall[roi][mask].any():
                continue
            top = np.where(mask, k_hi - 1 - band[roi][:, :, ::-1].argmax(axis=2), -1)
            envelope = ndimage.binary_dilation(mask, structure=neighbors)
            closed = ndimage.grey_closing(top, size=(3, 3), mode="constant", cval=-1)
            top = np.where(envelope & ~free[roi], np.maximum(top, closed), top)
            for i, j in np.argwhere(top > k0 + 1):
                x, y, k = i + roi[0].start, j + roi[1].start, top[i, j]
                if (self.state[x, y, k0 + 1:k - 1] == FREE).any():
                    continue
                column = (x, y, slice(k0 + 1, k))
                self.inferred[column] |= (self.state[column] == UNKNOWN) & ~self.skin[column]

    def finalize(self):
        """Rebuild occluded solids and reversible headroom after all views in a batch."""
        self._retract_free_priors()
        self.merge_cloud()
        self._infer_table_solids()
        self._apply_free_priors()
        st, lab = self.state, self.label
        shadow = np.zeros_like(lab)
        cur = np.zeros(self.shape[:2], np.int16)
        for k in range(self.shape[2] - 1, -1, -1):
            s = st[:, :, k]
            l = lab[:, :, k]
            cur = np.where((s == OCC) & (l > 0), l, cur)
            cur = np.where((s == FREE) | ((s == OCC) & (l == 0)), 0, cur)
            shadow[:, :, k] = np.where(s == UNKNOWN, cur, 0)
        self.shadow = shadow
        self.inferred[self.state != UNKNOWN] = False
        self._touch()

    # ------------------------------------------------------------ queries
    def obstacles(self, exclude=(), include_unknown=True):
        solid = (self.state == OCC) | self.inferred
        obs = solid.copy()
        if include_unknown:
            obs = obs | (self.state == UNKNOWN)
        if include_unknown and self.table_z is not None:
            # Unknown voxels inside the support are already handled by its analytic
            # constraint. Keep measured OCC, including lower shelves outside the footprint.
            k = int(np.clip(self.layer(self.table_z), 0, self.shape[2]))
            region = (slice(None), slice(None), slice(None, k))
            if self.table_xy is not None:
                xmin, xmax, ymin, ymax = self.table_xy
                ix = np.ceil((np.array([xmin, ymin]) - self.lo[:2]) / self.res).astype(int)
                end = np.floor((np.array([xmax, ymax]) - self.lo[:2]) / self.res).astype(int)
                region = (slice(max(0, ix[0]), max(0, end[0])), slice(max(0, ix[1]), max(0, end[1])), slice(None, k))
            obs[region] = solid[region]
        for oid in exclude:
            obs &= ~((self.label == oid) & solid)
            obs &= ~(self.shadow == oid)
        return obs

    def esdf(self, exclude=(), include_unknown=True):
        key = tuple(sorted(int(e) for e in exclude)) + (() if include_unknown else ("known_only",))
        if key not in self._cache:
            obs = self.obstacles(exclude, include_unknown)
            self._cache[key] = (ndimage.distance_transform_edt(~obs) * self.res).astype(np.float32)
        return self._cache[key]

    def esdf_from(self, obs):
        return (ndimage.distance_transform_edt(~obs) * self.res).astype(np.float32)

    def support_slab(self, xy_lo, xy_hi, z_top):
        """Boolean grid of voxels forming a support surface slab (z <= z_top) inside an xy box."""
        m = np.zeros(self.shape, bool)
        a = np.clip(self.index(np.array([xy_lo[0], xy_lo[1], self.lo[2]])), 0, np.array(self.shape) - 1)
        b = np.clip(self.index(np.array([xy_hi[0], xy_hi[1], z_top])), 0, np.array(self.shape) - 1)
        m[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] = True
        return m

    def clearance(self, pts, exclude=(), dist=None, include_unknown=True):
        """Conservative distance from points (...,3) to the nearest obstacle voxel surface (unobserved space counts
        unless include_unknown is False)."""
        dist = self.esdf(exclude, include_unknown) if dist is None else dist
        shp = pts.shape[:-1]
        p = pts.reshape(-1, 3)
        idx = self.index(p)
        ok = self.inside(idx)
        out = np.zeros(len(p), np.float32)
        out[ok] = dist[idx[ok, 0], idx[ok, 1], idx[ok, 2]] - self.res
        above = (~ok) & (p[:, 2] >= self.hi[2])
        out[above] = 1.0
        return out.reshape(shp)

    def occupied_labels_near(self, pts, radius=0.02):
        idx = self.index(pts)
        idx = idx[self.inside(idx)]
        return np.unique(self.label[idx[:, 0], idx[:, 1], idx[:, 2]])

    def heightmap(self, x_rng, y_rng, exclude=(), z_min=None):
        """Max occupied height per xy cell (voxel columns) within ranges; -inf if empty."""
        obs = self.state == OCC
        for oid in exclude:
            obs &= ~(self.label == oid)
        a = self.index(np.array([x_rng[0], y_rng[0], self.lo[2]]))
        b = self.index(np.array([x_rng[1], y_rng[1], self.lo[2]]))
        a = np.clip(a, 0, np.array(self.shape) - 1)
        b = np.clip(b, 0, np.array(self.shape) - 1)
        sub = obs[a[0]:b[0] + 1, a[1]:b[1] + 1, :]
        zs = self.lo[2] + (np.arange(self.shape[2]) + 1.0) * self.res
        h = np.where(sub, zs[None, None, :], -np.inf).max(axis=2)
        return h, (self.lo[0] + a[0] * self.res, self.lo[1] + a[1] * self.res)


def mask_points(frame, mask, erode=2):
    if erode > 0:
        mask = ndimage.binary_erosion(mask, iterations=erode)
    mask = mask & ~ndimage.binary_dilation(frame.robot_mask, iterations=2)
    pts, _ = frame.backproject(mask=mask)
    return pts


def grow_region(frame, seed_rc, table_z, radius=0.12, step=0.012, min_height=0.004):
    """Depth-continuous region growing from a seed pixel (segmentation fallback)."""
    H, W = frame.depth.shape
    pts, rc = frame.backproject()
    P = np.full((H, W, 3), np.nan)
    P[rc[:, 0], rc[:, 1]] = pts
    r0, c0 = int(np.clip(seed_rc[0], 0, H - 1)), int(np.clip(seed_rc[1], 0, W - 1))
    seed = P[r0, c0]
    if not np.all(np.isfinite(seed)):
        return np.zeros((H, W), bool)
    valid = np.isfinite(P[..., 2]) & (P[..., 2] > table_z + min_height) & ~frame.robot_mask
    valid &= np.linalg.norm(np.nan_to_num(P, nan=1e3) - seed, axis=2) < radius
    out = np.zeros((H, W), bool)
    if not valid[r0, c0]:
        # snap to nearest valid pixel
        cand = np.argwhere(valid)
        if len(cand) == 0:
            return out
        k = np.argmin(np.abs(cand - [r0, c0]).sum(1))
        r0, c0 = cand[k]
    stack = [(r0, c0)]
    out[r0, c0] = True
    while stack:
        r, c = stack.pop()
        p = P[r, c]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and not out[rr, cc] and valid[rr, cc]:
                if np.linalg.norm(P[rr, cc] - p) < step:
                    out[rr, cc] = True
                    stack.append((rr, cc))
    return out


def project_mask(frame, pts, radius_px=3):
    H, W = frame.depth.shape
    m = np.zeros((H, W), bool)
    if len(pts) == 0:
        return m
    uv, z = frame.project(pts)
    ok = (z > 0.03) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if not ok.any():
        return m
    u = uv[ok, 0].astype(int)
    v = uv[ok, 1].astype(int)
    # keep only points that are visible (not occluded) in this frame
    vis = z[ok] <= frame.depth[v, u] + 0.02
    m[v[vis], u[vis]] = True
    if radius_px > 0:
        m = ndimage.binary_dilation(m, iterations=radius_px)
        m = ndimage.binary_closing(m, iterations=2)
    return m


class NearField:
    """Exact near-contact distances (used where the 1 cm voxel ESDF is too coarse).

    Obstacles: the fused surface cloud (3 mm samples, carved by later views), labelled by proximity to
    object models; unknown voxels except the skin of observed surfaces, as exact cubes; occupied voxels
    without observed points (inferred solids). The table top stays an analytic plane (checked
    separately). Points of held objects are dropped (the object is in the hand, not where it was seen).
    """
    SAMPLING = 0.002           # half the spacing of the 3 mm surface samples

    def __init__(self, get_scene, objects):
        self._get_scene = get_scene
        self.objects = objects
        self._lab_key = None
        self._struct = {}
        self._struct_ver = None

    def _labels(self, scene):
        voxel_oids = tuple(oid for oid, obj in self.objects.items() if getattr(obj, "voxel_labels", False))
        key = (id(scene), scene.cloud_version, scene.version if voxel_oids else None, voxel_oids,
               tuple((oid, len(m.points), bool(m.held), float(m.points[:, 0].sum()) if len(m.points) else 0.0)
                     for oid, m in sorted(self.objects.items())))
        if key == self._lab_key:
            return
        cloud = scene.cloud
        lab = np.zeros(len(cloud), np.int32)
        best = np.full(len(cloud), 0.006)
        held = []
        for oid, m in self.objects.items():
            if len(m.points) == 0 or len(cloud) == 0 or getattr(m, "virtual", False):
                continue
            if oid in voxel_oids:
                continue
            d = m.surface_distance(cloud)
            sel = d < best
            lab[sel] = oid
            best[sel] = d[sel]
            if m.held:
                held.append(oid)
        if voxel_oids:
            idx = scene.index(cloud)
            valid = scene.inside(idx)
            grid_lab = np.zeros_like(lab)
            grid_lab[valid] = scene.label[tuple(idx[valid].T)]
            sync = np.isin(grid_lab, voxel_oids)
            lab[sync] = grid_lab[sync]
        self.held = tuple(held)
        self.cloud, self.lab = cloud, lab
        self._lab_key = key
        self._struct = {}

    def _structs(self, exclude, ignore_box, free_near=None, unknown=True):
        scene = self._get_scene()
        self._labels(scene)
        ver = (id(scene), scene.version)
        if ver != self._struct_ver:
            self._struct = {}
            self._struct_ver = ver
            idx = scene.index(self.cloud)
            ok = scene.inside(idx)
            has = np.zeros(scene.shape, bool)
            has[tuple(idx[ok].T)] = True
            self._cube_base = (((scene.state == UNKNOWN) | scene.inferred) & ~scene.skin) | ((scene.state == OCC) & ~has)
        ex = tuple(sorted(set(int(e) for e in exclude) | set(self.held)))
        fk = None if not free_near else tuple((len(q), round(float(r), 4), round(float(np.asarray(q).sum()), 3), t)
                                              for q, r, t in free_near)
        key = (ex, None if ignore_box is None else tuple(np.round(np.r_[ignore_box[0][:2], ignore_box[1][:2],
                                                                          ignore_box[2]], 4)), fk, unknown)
        if key in self._struct:
            return self._struct[key]
        keep = ~np.isin(self.lab, ex) if ex else np.ones(len(self.lab), bool)
        cubes = scene.obstacles(ex) & self._cube_base
        if not unknown:
            cubes &= (scene.state != UNKNOWN) | scene.inferred
        if ignore_box is not None:
            lo, hi, ztop = ignore_box
            c = self.cloud
            inb = (c[:, 0] >= lo[0]) & (c[:, 0] <= hi[0]) & (c[:, 1] >= lo[1]) & (c[:, 1] <= hi[1]) & (c[:, 2] <= ztop)
            keep &= ~inb
            cubes &= ~scene.support_slab(lo, hi, ztop)
        for q, r, pts_too in (free_near or ()):
            # observed but unsegmented surface hugging a part (e.g. the rest of a handle) belongs to it
            q = np.asarray(q, float)
            if not pts_too or len(q) == 0:
                continue
            c = self.cloud
            lo_, hi_ = q.min(0) - r, q.max(0) + r
            cand = np.nonzero(keep & np.all((c >= lo_) & (c <= hi_), axis=1))[0]
            if len(cand):
                dq, _ = cKDTree(q).query(c[cand], distance_upper_bound=r)
                keep[cand[np.isfinite(dq) & (self.lab[cand] == 0)]] = False
        pts = self.cloud[keep]
        ct = cKDTree(pts) if len(pts) else None
        if free_near:
            # ... and so does the space hugging them that no surface explains (occluded / unlabelled voxels): a point
            # in such a voxel is not inside an obstacle
            cubes = cubes.copy()
            for q, r, _ in free_near:
                q = np.asarray(q, float)
                if len(q) == 0:
                    continue
                a = np.clip(scene.index(q.min(0) - r), 0, np.array(scene.shape) - 1)
                b = np.clip(scene.index(q.max(0) + r), 0, np.array(scene.shape) - 1)
                sub = cubes[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1]
                cid = np.argwhere(sub)
                if len(cid):
                    cen = scene.lo + (cid + a + 0.5) * scene.res
                    dq, _ = cKDTree(q).query(cen, distance_upper_bound=r + 0.5 * scene.res)
                    hit = cid[np.isfinite(dq)]
                    sub[hit[:, 0], hit[:, 1], hit[:, 2]] = False
        full = cubes
        # only boundary cubes can be nearest to a point outside the unknown region (inside ones: distance 0)
        cubes = cubes & ~ndimage.binary_erosion(cubes, structure=np.ones((3, 3, 3), bool), border_value=1)
        cidx = np.argwhere(cubes)
        centers = scene.lo + (cidx + 0.5) * scene.res
        for q, r, _ in (free_near or ()):
            # unobserved space hugging these surfaces belongs to them (occluded gaps of a part / fixture)
            q = np.asarray(q, float)
            if len(q) == 0 or len(centers) == 0:
                continue
            lo_, hi_ = q.min(0) - r - scene.res, q.max(0) + r + scene.res
            cand = np.nonzero(np.all((centers >= lo_) & (centers <= hi_), axis=1))[0]
            if len(cand):
                dq, _ = cKDTree(q).query(centers[cand], distance_upper_bound=r + 0.5 * scene.res)
                centers = np.delete(centers, cand[np.isfinite(dq)], axis=0)
        ut = cKDTree(centers) if len(centers) else None
        self._struct[key] = (ct, ut, centers, scene.res, full)
        return self._struct[key]

    def distance(self, P, exclude=(), ignore_box=None, horizon=0.08, free_near=None, unknown=True):
        """Exact distance (m) from points (N,3) to the nearest obstacle (capped at `horizon`)."""
        ct, ut, centers, res, full = self._structs(exclude, ignore_box, free_near, unknown)
        P = np.asarray(P, float).reshape(-1, 3)
        d = np.full(len(P), horizon)
        if len(P) == 0:
            return d
        scene = self._get_scene()
        idx = scene.index(P)
        ins = scene.inside(idx)
        within = np.zeros(len(P), bool)
        within[ins] = full[idx[ins, 0], idx[ins, 1], idx[ins, 2]]
        if ct is not None:
            dc, _ = ct.query(P, k=1, distance_upper_bound=horizon)
            d = np.minimum(d, dc - self.SAMPLING)
        if ut is not None:
            k = min(6, len(centers))
            du, iu = ut.query(P, k=k, distance_upper_bound=horizon + res)
            if k == 1:
                du, iu = du[:, None], iu[:, None]
            valid = iu < len(centers)
            if valid.any():
                C = centers[np.where(valid, iu, 0)]
                gap = np.maximum(np.abs(P[:, None, :] - C) - 0.5 * res, 0.0)
                dd = np.where(valid, np.linalg.norm(gap, axis=2), np.inf)
                d = np.minimum(d, dd.min(axis=1))
        d[within] = 0.0                       # inside unknown / inferred-solid space
        return d
