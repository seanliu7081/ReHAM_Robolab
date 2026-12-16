#!/usr/bin/env python3
"""TRACE replay bench: replay archived trace requests of a RoboLab eval offline (no simulator, no model calls).

Read-only on the run directory. Modes:
  geom    compare the offline clearance with the live arm answers, on the live rolled-out joints
  oracle  every distinct end pose of every call: straight line, planner seeds, and a search with 4, 2 and 1 seeds,
          no time limit, with per-level timing, intermediate certification and seed provenance (input for
          scripts/trace_sim.py)
  planned the v9 T1 (trace_search) harness flow with the real TRACE code: the straight request (pose search), then
          the planner path on every matching end and the full request on one clock of --budget-ms

Live TRACE measured clearance with the harness's exact near field (snapshot.exact). Archived snapshots do not carry
it, so the bench sets snapshot.exact to a grid distance (--geom) and gives the same geometry to the arm check, which
is the harness's own make_arm_check on a stub harness (robot and controller model, plane, start joints).

usage: trace_replay.py MODE --run RUN_DIR --out OUT.jsonl [--files LIST] [--shard i/n] [--geom half|voxel]
       [--budget-ms 10000 --seeds 2 --slack 0.8]   (planned)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "8")      # the oracle's setting: unbounded threads on 256 cores skew every CPU timing
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reham_robolab import config  # noqa: E402
from reham_robolab.body import make_arm_check  # noqa: E402
from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel  # noqa: E402
from traceplan import scene as SC  # noqa: E402
from traceplan import search as SE  # noqa: E402
from traceplan import service as S  # noqa: E402
from traceplan.contract import SceneSnapshot  # noqa: E402
from traceplan.support import support_distance  # noqa: E402


# --------------------------------------------------------------------------------------------- inputs
def trace_files(run_dir, mode="trace"):
    """The archived requests of one mode, in a stable order."""
    out = []
    for f in sorted(Path(run_dir).glob("slots/*/*/*/trace/req_*.pkl")):
        req, _ = pickle.load(open(f, "rb"))
        if req.mode == mode:
            out.append(str(f))
    return out


def load_call(f):
    req, resp = pickle.load(open(f, "rb"))
    snap = SceneSnapshot.load(Path(f).parent / "snapshots" / f"v{req.scene_version}.npz")
    return req, resp, snap


def task_of(f):
    return Path(f).parts[-5]


# --------------------------------------------------------------------------------------------- geometry
def grid_sdf(snap, exclude=(), unknown=False, half=True):
    """Signed distance grid (m). half=False: TRACE's own fallback (one voxel subtracted outside, conservative);
    half=True: half a voxel (distance to the nearest solid voxel centre minus half a voxel)."""
    if not half:
        return SC.sdf_grid(snap, tuple(exclude), None, unknown)

    def make():
        m = SC.field_mask(snap, tuple(exclude), None, unknown)
        if not m.any():
            return np.full(m.shape, SC.CFG["open_air"], np.float32)
        return (np.where(m, -SC.edt(~m), SC.edt(m) - 0.5) * snap.res).astype(np.float32)
    return SC._cached(snap, ("sdf_half", tuple(sorted(exclude)), bool(unknown)), make)


def make_exact(snap, half=True):
    """snapshot.exact stand-in: exact(points, exclude, unknown) -> distance (m), table plane excluded."""
    def exact(pts, exclude=(), unknown=True):
        pts = np.asarray(pts, float).reshape(-1, 3)
        d = SC.trilinear_np(snap, grid_sdf(snap, exclude, False, half), pts)
        if unknown:
            d = np.minimum(d, SC.trilinear_np(snap, grid_sdf(snap, exclude, True, half), pts))
        return d
    return exact


class _Scene:
    def __init__(self, snap):
        self.table_z, self.table_xy = snap.table_z, snap.meta.get("table_xy")

    def plane_distance(self, W):
        return support_distance(W, self.table_z, self.table_xy)


class _Checker:
    def __init__(self, rm, exact):
        self.pr, self.attached, self._exact = rm.points.radius, None, exact

    def point_clearance(self, P, exclude=(), ignore_box=None, exact=True, unknown=True):
        P = np.asarray(P, float)
        return self._exact(P.reshape(-1, 3), (), unknown).reshape(P.shape[:-1])


class _Robot:
    def __init__(self, q7):
        self._q = np.r_[np.asarray(q7, float)[:7], 0.0, 0.0]

    def q(self):
        return self._q.copy()


class StubHarness:
    """What make_arm_check reads from the harness: rm, cm, checker, scene, rb. The held object is never in the
    snapshot's occupancy, so the checker needs no exclusion."""
    _rm = None

    def __init__(self, req, snap, exact):
        if StubHarness._rm is None:
            StubHarness._rm = DroidRobotModel()
        self.rm = StubHarness._rm
        self.cm = DroidControllerModel(self.rm)
        self.checker = _Checker(self.rm, exact)
        self.scene = _Scene(snap)
        self.rb = _Robot(req.start_q)


def offline_arm_check(req, snap, exact):
    return make_arm_check(StubHarness(req, snap, exact), req.margins, req.zone, req.finger)


def arm_slack(req, snap, exact, Q):
    """Per-sample arm slack of make_arm_check on given rolled-out joints Q (N,7): min(clearance including unseen
    space - guard - perception, plane - guard_plane)."""
    rm = StubHarness(req, snap, exact).rm
    m = req.margins
    W = rm.points_world(rm.full_q(np.asarray(Q, float), req.finger), groups=[0])
    pr = rm.points.radius[rm.points.group == 0]
    ck = _Checker(rm, exact)
    c = (ck.point_clearance(W, unknown=False) - pr).min(1)
    cu = (ck.point_clearance(W, unknown=True) - pr).min(1)
    cpl = (_Scene(snap).plane_distance(W) - 0.5 * pr).min(1)
    return np.minimum(np.minimum(c, cu) - m["guard"]["arm"] - m["perception"], cpl - m["guard_plane"]["arm"])


class RecordedIK:
    """The harness's live IK answers in call order; on a mismatch, the closest recorded call of the same shape."""

    def __init__(self, calls):
        self.rows = [(np.asarray(p, float), out) for k, p, out in calls if k == "ik"]
        self.i, self.miss = 0, 0

    def __call__(self, R, p, *rest):
        p = np.asarray(p, float)
        if self.i < len(self.rows):
            rp, out = self.rows[self.i]
            if rp.shape == p.shape and np.abs(rp - p).max() < 1e-4:
                self.i += 1
                return out
        self.miss += 1
        if not self.rows:
            return False, None
        best = min(self.rows, key=lambda r: np.inf if r[0].shape != p.shape else float(np.abs(r[0] - p).max()))
        return best[1]


class TimedArm:
    """Offline arm check, timed; when the same path was arm-checked live, the live answer is kept for comparison."""

    def __init__(self, req, snap, exact):
        self.off = offline_arm_check(req, snap, exact)
        self.live = [(np.asarray(p, np.float32), out) for k, p, out in req.meta.get("callbacks", []) if k == "arm"]
        self.n, self.t, self.last_dt, self.cmp = 0, 0.0, 0.0, []

    def __call__(self, R, p, s, q_ref):
        t = time.perf_counter()
        out = self.off(R, p, s, q_ref)
        self.last_dt = time.perf_counter() - t
        self.n += 1
        self.t += self.last_dt
        p32 = np.asarray(p, np.float32)
        for rp, live in self.live:
            if rp.shape == p32.shape and float(np.abs(rp - p32).max()) < 1e-4:
                self.cmp.append({"live_ok": bool(live.ok), "off_ok": bool(out.ok), "live_reason": live.reason,
                                 "off_reason": out.reason, "live_min": live.min_clearance,
                                 "off_min": out.min_clearance})
                break
        return out


# --------------------------------------------------------------------------------------------- geom mode
def geom_call(f, half):
    req, resp, snap = load_call(f)
    exact = make_exact(snap, half)
    rows = []
    for k, p, out in req.meta.get("callbacks", []):
        if k != "arm" or out.q is None or out.clearance is None:
            continue
        live = np.asarray(out.clearance, float)
        off = arm_slack(req, snap, exact, out.q)
        if len(off) != len(live):
            continue
        near = live < 0.05
        err = off - live
        rows.append({"live_ok": bool(out.ok), "live_reason": out.reason, "n": len(live), "n_near": int(near.sum()),
                     "err_med_near": float(np.median(err[near])) if near.any() else None,
                     "err_p10_near": float(np.percentile(err[near], 10)) if near.any() else None,
                     "err_p90_near": float(np.percentile(err[near], 90)) if near.any() else None,
                     "min_live": float(live.min()), "min_off": float(off.min())})
    return {"file": f, "task": task_of(f), "id": req.request_id, "arm": rows}


# --------------------------------------------------------------------------------------------- planned mode
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class CachedIK:
    """The T1 harness's IK cache (tracemotion.plan) over the recorded answers: both requests of a move share them."""

    def __init__(self, rec):
        self.rec, self.cache = rec, {}

    def __call__(self, R, p, q_seed=None):
        key = tuple(None if a is None else (np.round(np.asarray(a, float), 6) + 0.0).tobytes() for a in (R, p, q_seed))
        if key not in self.cache:
            self.cache[key] = self.rec(R, p, q_seed)
        ok, q = self.cache[key]
        return ok, None if q is None else np.array(q, float)


def attach_all(ends):
    """tracemotion.add_seeds under T1: the planner path also goes to every end whose posture is as close to the
    path's last configuration as the end it was attached to live."""
    for e in [e for e in ends if e.p_path is not None]:
        goal = np.asarray(e.q_path, float)[-1]
        d0 = np.abs(np.asarray(e.q, float) - goal).max() if e.q is not None else np.inf
        for o in ends:
            if o.p_path is None and o.q is not None and np.abs(np.asarray(o.q, float) - goal).max() <= d0 + 1e-6:
                o.q_path, o.p_path, o.R_path = e.q_path, e.p_path, e.R_path


def _summary(resp, dt):
    st = resp.stats or {}
    return {"result": resp.result, "stage": st.get("stage"), "end_index": resp.end_index, "ms": dt * 1e3,
            **{k: st.get(k) for k in ("budget_exhausted", "levels_run", "n_poses", "poses_searched", "poses",
                                      "candidates_tried", "straight_failed", "certify_ms")}}


def planned_call(f, half, device, budget_ms, seeds, slack, retry=2):
    req, resp0, snap = load_call(f)
    snap.exact = make_exact(snap, half)
    svc = S.TraceService({"device": device})
    ik = CachedIK(RecordedIK(req.meta.get("callbacks", [])))
    arm = TimedArm(req, snap, snap.exact)
    opt = {"seeds": seeds, "posture_retry": retry, "start_slack": slack}
    meta = {k: v for k, v in req.meta.items() if k != "callbacks"}
    st0 = resp0.stats
    row = {"file": f, "task": task_of(f), "id": req.request_id, "n_ends": len(req.ends),
           "live": {"result": resp0.result, "stage": st0.get("stage"), "end_index": resp0.end_index,
                    "solve_ms": st0.get("solve_ms")}}
    bare = [replace(e, q_path=None, p_path=None, R_path=None) for e in req.ends]     # before add_seeds
    rs = replace(req, seed=req.seed - 1, mode="straight", ends=bare, meta={**meta, "pose_search": opt})
    _sync()
    t = time.perf_counter()
    r1 = svc.plan(rs, snap, arm, ik)
    _sync()
    row["straight"] = _summary(r1, time.perf_counter() - t) | {"n_arm": arm.n, "arm_s": arm.t}
    terminal = (r1.result == "not_certifiable" and (r1.look_at or {}).get("axis") == "lateral") or \
        r1.stats.get("stage") == "terminal"
    if r1.result == "certified" or r1.result == "program_error" or terminal:
        row["result"] = "straight_" + r1.result if not terminal else "terminal"
        return row
    ends = [replace(e) for e in req.ends]
    attach_all(ends)
    rt = replace(req, mode="trace", ends=ends, budget_ms=float(budget_ms),
                 meta={**meta, "pose_search": opt, "straight_failed": list(r1.stats.get("straight_failed") or [])})
    n0, a0 = arm.n, arm.t
    _sync()
    t = time.perf_counter()
    r2 = svc.plan(rt, snap, arm, ik)
    _sync()
    row["trace"] = _summary(r2, time.perf_counter() - t) | {"n_arm": arm.n - n0, "arm_s": arm.t - a0}
    row["result"] = r2.result
    row["ik_miss"] = ik.rec.miss
    return row


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["geom", "oracle", "planned"])
    ap.add_argument("--run", default=str(ROOT / "runs" / "robolab120_full_seed0"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", default=None, help="text file with one request path per line")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--geom", choices=["half", "voxel"], default="half")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--variants", default="4,2,1")
    ap.add_argument("--budget-ms", type=float, default=10000.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--slack", type=float, default=0.8)
    a = ap.parse_args()
    config.configure("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1"))   # the replayed run: `full` before T1
    files = [x.strip() for x in open(a.files)] if a.files else trace_files(a.run)
    i, n = (int(x) for x in a.shard.split("/"))
    files = files[i::n]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    half = a.geom == "half"
    if a.mode == "oracle":
        from trace_oracle import oracle_call  # noqa: E402  (scripts/trace_oracle.py)
    with open(out, "a") as fh:
        for k, f in enumerate(files):
            if f in done:
                continue
            t = time.perf_counter()
            try:
                if a.mode == "geom":
                    row = geom_call(f, half)
                elif a.mode == "planned":
                    row = planned_call(f, half, a.device, a.budget_ms, a.seeds, a.slack)
                else:
                    row = oracle_call(f, half, a.device, tuple(int(v) for v in a.variants.split(",")))
            except Exception as exc:  # one bad call must not stop a shard
                row = {"file": f, "error": repr(exc), "trace": traceback.format_exc()[-2000:]}
            row["bench_s"] = time.perf_counter() - t
            fh.write(json.dumps(row, default=_jsonable) + "\n")
            fh.flush()
            print(f"[{k + 1}/{len(files)}] {Path(f).parts[-5]} {row.get('id')} {row['bench_s']:.1f}s"
                  f"{' ERROR ' + row['error'] if 'error' in row else ''}", flush=True)


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    return str(o)


if __name__ == "__main__":
    main()
