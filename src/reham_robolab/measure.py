"""Scoped measurements on the calibrated 3-view upright RGB-D triplet submitted to Astra."""
from __future__ import annotations

from dataclasses import replace
from time import monotonic

import numpy as np

from . import config
from .droid_sim import ALL_CAMERAS, LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA
from .perception import grow_region

VISION_CAPABILITIES = {
    "mode": "on-demand",
    "enabled": True,
    "kinds": ["segment", "point", "surface"],
    "views": list(ALL_CAMERAS),
    "sam": "SAM3.1 text masks on requested queries",
    "depth": "calibrated measured RGB-D",
    "coordinates": "processed upright image pixels (u,v), integer pixel centers; world metres",
    "point_requires_pixel": True,
    "surface_requires_query_region_or_pixel": True,
    "query_requests_mask_evidence": True,
    "action_gate": False,
    "coordinate_overrides": False,
}


class MeasurementUnavailable(ValueError):
    """The requested visible support or depth evidence is missing from this frame."""


# ------------------------------------------------------------------ v9 P1 (spec section A; plan §2.6 item 1)
_TIMESTAMP_KEYS = frozenset({"captured_at_s", "measured_at_s", "generated_at_s", "served_at_s", "age_s", "elapsed_s"})
_NO_RGB = np.zeros((0, 0, 3), np.uint8)  # grow_region reads depth, K, T_wc, robot_mask and edge_mask only


def _round_p1(value, decimals, key=None):
    """P1 (A4): every float rounded to `decimals` (timestamps to 3), recursively through dicts and lists. Ints, bools,
    strings, None and arrays are left as they are. -0.0 becomes 0.0."""
    if isinstance(value, dict):
        return {k: _round_p1(item, decimals, k) for k, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_p1(item, decimals, key) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 3 if key in _TIMESTAMP_KEYS else decimals) + 0.0
    return value


def _native_ranging(frame, u, v):
    """P1 (A2): range processed pixel (u, v) on the 2x2 native block under it (exact 2x box downsample, no crop).

    Returns (depth, world point, native (row, col) of the ranged pixel), or None without native data or a valid depth
    in the block. The depth is the lower median of the block's valid depths, so it is always a measured depth (with
    two foreground and two background samples the mean of the middle pair would lie on neither surface). The world
    point lies on the ray through the block centre: native edge coordinates (2u+1, 2v+1), the ray of the processed
    pixel centre (u+0.5, v+0.5) under the processed K (native K with rows 0-1 halved) and the same T_wc."""
    native = frame.meta.get("native")
    if native is None:
        return None
    depth = native["depth"]
    h, w = frame.depth.shape
    if depth.shape != (2 * h, 2 * w):
        return None
    block = depth[2 * v:2 * v + 2, 2 * u:2 * u + 2]
    rows, cols = np.nonzero(np.isfinite(block) & (block > 0.02) & (block < 5.0))
    if not len(rows):
        return None
    z = block[rows, cols].astype(float)
    k = np.argsort(z, kind="stable")[(len(z) - 1) // 2]
    d = float(z[k])
    ray = np.linalg.solve(native["K"], np.array([2.0 * u + 1.0, 2.0 * v + 1.0, 1.0]))
    point = frame.T_wc[:3, :3] @ (ray * d) + frame.T_wc[:3, 3]
    return d, point, (2 * v + int(rows[k]), 2 * u + int(cols[k]))


def _grow_window(frame, seed_rc, radius):
    """The sub-frame holding every pixel whose back-projected point can lie within `radius` of the seed pixel's point,
    and the seed's (row, col) in it; None if the seed pixel has no back-projected point.

    grow_region keeps only pixels with |P - seed| < radius, so running it on this window gives the same region with
    the O(H*W) back-projection limited to the window. Bound: camera x/z (y/z) over the box seed +- radius with camera
    z in (max(0.02, z_seed - radius), z_seed + radius] (Frame.backproject keeps depths in (0.02, 5)), plus a pixel."""
    H, W = frame.depth.shape
    r, c = seed_rc
    z = float(frame.depth[r, c])
    edge = frame.meta.get("edge_mask")
    if not (np.isfinite(z) and 0.02 < z < 5.0) or (edge is not None and edge[r, c]):
        return None
    K = frame.K
    z_lo, z_hi = max(0.02, z - radius), z + radius

    def window(center, f, principal, n):
        lo, hi = center - radius, center + radius
        t_lo = lo / (z_lo if lo < 0 else z_hi)
        t_hi = hi / (z_lo if hi >= 0 else z_hi)
        # pixel i has its centre i + 0.5 at f * t + principal
        return (max(0, int(np.floor(f * t_lo + principal - 0.5)) - 1),
                min(n, int(np.ceil(f * t_hi + principal - 0.5)) + 2))

    c0, c1 = window((c + 0.5 - K[0, 2]) / K[0, 0] * z, K[0, 0], K[0, 2], W)
    r0, r1 = window((r + 0.5 - K[1, 2]) / K[1, 1] * z, K[1, 1], K[1, 2], H)
    K_sub = np.array(K, dtype=float)
    K_sub[0, 2] -= c0
    K_sub[1, 2] -= r0
    sub = replace(frame, rgb=_NO_RGB, depth=frame.depth[r0:r1, c0:c1], K=K_sub,
                  robot_mask=frame.robot_mask[r0:r1, c0:c1],
                  meta={} if edge is None else {"edge_mask": edge[r0:r1, c0:c1]})
    return sub, (r - r0, c - c0)


def _visible_patch(frame, seed_rc, table_z):
    """P1 (A3): world points of perception.grow_region's depth-continuous region seeded at seed_rc, (0, 3) if empty.

    grow_region snaps an invalid seed (on the robot mask, or at or below table_z + min_height) to the nearest valid
    pixel, which may belong to another surface; such a region does not contain the measured point: empty."""
    p = config.P_PROTOCOL_FEEDBACK
    window = _grow_window(frame, seed_rc, p.grow_radius_m)
    if window is None:
        return np.zeros((0, 3))
    sub, seed = window
    region = grow_region(sub, seed, table_z, radius=p.grow_radius_m, min_height=p.grow_min_height_m)
    if not region[seed]:
        return np.zeros((0, 3))
    return sub.backproject(region)[0]


def _local_geometry(points, grip_site_xyz):
    """P1 (A3): horizontal extent along the principal axes of the patch's world xy (major >= minor) and the major
    axis yaw in (-pi/2, pi/2], robust top (95th percentile z), the patch point nearest the grip site."""
    xy = points[:, :2] - points[:, :2].mean(0)
    _, axes = np.linalg.eigh(xy.T @ xy)
    extent = np.ptp(xy @ axes, axis=0)
    i = 1 if extent[1] >= extent[0] else 0
    yaw = float(np.arctan2(axes[1, i], axes[0, i]))
    if yaw > np.pi / 2:
        yaw -= np.pi
    elif yaw <= -np.pi / 2:
        yaw += np.pi
    geometry = {
        "horizontal_span_m": [float(extent[i]), float(extent[1 - i])],
        "major_axis_yaw_rad": yaw,
        "top_z_m": float(np.percentile(points[:, 2], 95)),
    }
    if grip_site_xyz is not None:
        grip = np.asarray(grip_site_xyz, dtype=float).reshape(3)
        geometry["nearest_point_to_grip_site_m"] = points[np.argmin(np.linalg.norm(points - grip, axis=1))].tolist()
    geometry.update(samples=len(points), is_visible_patch_only=True)
    return geometry


def _point_p1_fields(frame, u, v, ranged, table_z, grip_site_xyz):
    """P1 (A2, A3): depth_source and local_geometry for an ok point measurement."""
    if ranged is not None:
        native = frame.meta["native"]
        H, W = native["depth"].shape
        source = f"native_{W}x{H}"
        seed_frame = replace(frame, rgb=_NO_RGB, depth=native["depth"], K=native["K"],
                             robot_mask=native["robot_mask"], meta={})
        seed_rc = ranged[2]
    else:
        h, w = frame.depth.shape
        source = f"processed_{w}x{h}"
        seed_frame, seed_rc = frame, (v, u)
    geometry = None
    if table_z is not None:
        points = _visible_patch(seed_frame, seed_rc, float(table_z))
        if len(points):
            geometry = _local_geometry(points, grip_site_xyz)
    return {"depth_source": source, "local_geometry": geometry}


def _crossview(points, view, frames, segmenter=None, query=None):
    others = [v for v in ALL_CAMERAS if v != view and v in frames]
    observations = []
    supporting = [view]
    conflicting = []
    for other in others:
        frame = frames[other]
        uv, z = frame.project(points)
        uv -= 0.5  # Frame.project uses edge coordinates; V3 contract uses integer pixel centers.
        h, w = frame.depth.shape
        inside = np.isfinite(uv).all(1) & (z > 0) & (uv >= 0).all(1) & (uv <= [w - 1, h - 1]).all(1)
        cols, rows = np.floor(np.where(inside[:, None], uv, 0) + 0.5).astype(int).T
        observed = frame.depth[rows, cols]
        comparable = inside & np.isfinite(observed) & (observed > 0.02) & (observed < 5.0)
        delta = z - observed
        tolerance = 0.003 + 2.0 * z / min(frame.K[0, 0], frame.K[1, 1])
        agreed = comparable & (np.abs(delta) <= tolerance)
        conflict = comparable & (delta < -tolerance)
        occluded = comparable & (delta > tolerance)
        baseline = float(np.linalg.norm(frame.T_wc[:3, 3] - frames[view].T_wc[:3, 3]))
        independent = bool(baseline > 0.001)
        obs = {
            "view": other,
            "independent": independent,
            "status": "not_comparable",
            "surface_agreement": int(agreed.sum()),
            "front_conflict": int(conflict.sum()),
            "occluded": int(occluded.sum()),
            "not_comparable": int((~comparable).sum()),
        }
        if conflict.any():
            obs["status"] = "front_conflict"
        elif agreed.any():
            obs["status"] = "surface_agreement"
        elif occluded.any():
            obs["status"] = "occluded"
        if len(points) == 1 and comparable[0]:
            obs.update(
                pixel=uv[0].tolist(),
                projected_depth_m=float(z[0]),
                measured_depth_m=float(observed[0]),
                difference_m=float(delta[0]),
                tolerance_m=float(tolerance[0]),
            )
            if segmenter is not None and query is not None:
                dets = segmenter.detect(frame.rgb, query)
                obs["requested_mask_support"] = any(mask[rows[0], cols[0]].item() for mask, _ in dets)
        if independent and conflict.any():
            conflicting.append(other)
        elif independent and agreed.any():
            supporting.append(other)
        observations.append(obs)

    status = (
        "conflicting" if conflicting else
        "consistent" if len(supporting) > 1 else
        "single_view_unverified"
    )
    return {
        "status": status,
        "supporting_views": supporting,
        "conflicting_views": conflicting,
        "observations": observations,
        "agreement_is_accuracy_certificate": False,
    }


def _normal(points):
    if len(points) < 6:
        return None
    _, s, axes = np.linalg.svd(points - points.mean(0), full_matrices=False)
    if s[1] < 1e-8 or s[2] > 0.2 * s[1]:
        return None
    return {
        "normal_world": axes[-1].tolist(),
        "sign": "unoriented",
        "fit": "measured_points_plane",
        "flatness_ratio": float(s[2] / s[1]),
    }


def _measure_one(request, frames, segmenter, table_z=None, grip_site_xyz=None):
    view, kind, query = (request[k] for k in ("view", "kind", "query"))
    pixel, region = request["pixel"], request["region"]
    frame = frames[view]
    h, w = frame.depth.shape
    scope = np.ones((h, w), bool)
    if region is not None:
        x0, y0 = np.floor(region[:2]).astype(int)
        x1, y1 = np.ceil(region[2:]).astype(int)
        scope[:] = False
        scope[y0:y1, x0:x1] = True
    if pixel is not None:
        u, v = np.floor(np.asarray(pixel) + 0.5).astype(int)
    if kind == "surface" and region is None and pixel is not None:
        scope[:] = False
        scope[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = True

    summaries = []
    selected = scope.copy() if query is None else np.zeros_like(scope)
    matches = 0
    if query is not None:
        for mask, score in segmenter.detect(frame.rgb, query):
            scoped = mask & scope
            rows, cols = np.nonzero(scoped)
            if len(rows):
                selected |= scoped
                summaries.append(
                    {
                        "bbox_pixels": [int(cols.min()), int(rows.min()), int(cols.max() + 1), int(rows.max() + 1)],
                        "area_pixels": len(rows),
                        "score": float(score),
                        "score_calibrated": False,
                    }
                )
                if kind == "point":
                    matches += int(scoped[v, u])
        if not summaries:
            raise MeasurementUnavailable("requested_mask_unobserved")
    result = {
        "source": "SAM3.1_query_masks" if kind == "segment" else "calibrated_RGBD_on_requested_rays",
        "view": view,
        "query": query,
        "region": region,
        "status": "ok",
        "mask_candidates": summaries,
        "mask_candidate_count": len(summaries),
        "uncertainty_calibrated": False,
        "identity_verified": False,
        "complete_object_extent": False,
    }
    if kind == "segment":
        return result
    if kind == "point":
        if not selected[v, u]:
            raise MeasurementUnavailable("selected_pixel_outside_requested_material")
        depth = float(frame.depth[v, u])
        if not 0.02 < depth < 5.0:
            raise MeasurementUnavailable("selected_pixel_depth_unavailable")
        patch = np.zeros_like(scope)
        patch[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = True
        selected &= patch
        selected &= np.abs(frame.depth - depth) <= 0.003 + 4.0 * depth / frame.K[0, 0]
    points, rc = frame.backproject(selected)
    if not len(points):
        raise MeasurementUnavailable("requested_depth_unobserved")
    depths = frame.depth[rc[:, 0], rc[:, 1]]
    sample = points if len(points) <= 2048 else points[np.linspace(0, len(points) - 1, 2048, dtype=int)]
    result.update(
        observed_samples=len(points),
        local_normal=_normal(sample),
        verified=False,
        depth_range_m=[float(depths.min()), float(depths.max())],
        geometry_is_prediction=False,
        depth_q10_q90_m=np.quantile(depths, [0.1, 0.9]).tolist(),
        action_authorized_by_measurement=False,
    )
    if kind == "point":
        p1 = config.on("protocol_feedback")
        ranged = _native_ranging(frame, u, v) if p1 else None
        if ranged is None:
            ray = np.linalg.solve(frame.K, np.r_[np.asarray(pixel) + 0.5, 1.0])
            point = frame.T_wc[:3, :3] @ (ray * depth) + frame.T_wc[:3, 3]
        else:
            depth, point = ranged[0], ranged[1]
        result.update(
            pixel=pixel,
            point_world_m=point.tolist(),
            depth_m=depth,
            mask_matches_at_pixel=matches if query is not None else None,
            position_source="selected_material_pixel",
            whole_object_centroid_used=False,
            crossview=_crossview(point[None], view, frames, segmenter=segmenter, query=query),
        )
        if p1:
            result.update(_point_p1_fields(frame, u, v, ranged, table_z, grip_site_xyz))
    else:
        result.update(
            visible_bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
            identity_ambiguous=len(summaries) > 1,
            crossview=_crossview(sample, view, frames),
            scope_identity="union_of_requested_visible_masks" if query is not None else "requested_image_region",
        )
    return result


def measure(frames, requests, frame_id, segmenter, *, captured_at_s=None, table_z=None, grip_site_xyz=None):
    """Measure validated V3 requests on the bound triplet of DroidSimRobot frames.

    table_z (the harness's visual table estimate) and grip_site_xyz (current grip-site world position) are read only
    with v9 P1 on: a point's local_geometry needs table_z (null without it); nearest_point_to_grip_site_m needs both."""
    started = monotonic()
    named = {frame.name: frame for frame in frames}
    frame_map = {k: named[k] for k in (LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA) if k in named}
    steps = {f.step for f in frame_map.values()}
    results = []
    for request in requests:
        result = {key: request.get(key) for key in ("id", "kind", "view", "frame_id")}
        try:
            if request["frame_id"] != frame_id or len(steps) != 1 or next(iter(steps)) != frame_id:
                raise MeasurementUnavailable("measurement_source_frame_mismatch")
            result.update(_measure_one(request, frame_map, segmenter, table_z, grip_site_xyz))
        except MeasurementUnavailable as exc:
            result.update(status="unavailable", reason=str(exc)[:240], error_type=type(exc).__name__)
        result.update(captured_at_s=captured_at_s, measured_at_s=monotonic())
        results.append(result)
    available = sum(item["status"] == "ok" for item in results)
    now = monotonic()
    age = None if captured_at_s is None else now - captured_at_s
    for item in results:
        item.update(generated_at_s=item["measured_at_s"], served_at_s=now, age_s=age)
    output = {
        "frame_id": frame_id,
        "captured_at_s": captured_at_s,
        "generated_at_s": now,
        "age_s": age,
        "mode": "on-demand",
        "source": {
            "depth": "DroidSimRobot calibrated RGB-D",
            "sam": "Sam3Segmenter 3.1",
            "raster": "upright RGB",
            "coordinate_convention": "world metres",
        },
        "status": "ok" if results and available == len(results) else "partial" if available else "unavailable",
        "results": results,
        "elapsed_s": now - started,
        "measurement_is_control_gate": False,
        "unknown_space_is_free": False,
    }
    if config.on("protocol_feedback"):
        # P1 (A4): rounded numbers; timestamps to the millisecond
        return _round_p1(output, config.P_PROTOCOL_FEEDBACK.measure_decimals)
    return output
