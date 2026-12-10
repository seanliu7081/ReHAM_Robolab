"""M0 gate 2 for v9 F1 (plan §3): the archived certified v8 TRACE paths through the certify + retime chain, with the
harness's own F1 perception rule (reham_robolab.self_clearance.out_of_view_prior) and retime joint-speed limit
(traceplan.retime, cfg["qd_max"], F1.4).

Geometry comes from an optional offline retiming model (`f1_retime_model.py`, set via `REHAM_RETIME_MODEL`; imported
read-only; it was validated against the archived retime: duration ratio 1.000, 99.5% within 5%). The live NearField
cloud points are not archived, so OCC and UNKNOWN distances are exact distances to voxel cubes, with an OCC offset
of 0 or +4 mm (the model's two "observation geometry" offsets). The chain per path and variant: release UNKNOWN
voxels -> traceplan.certify.certify() itself, with TRACE's Objective on the edited snapshot (dense report: clearance
terms, slow mask), the model's arm slack as the arm check's answer, and the archived request's limits; F1.4 is the same
call on the request an F1 harness sends (trace_limits() adds qd_max). certify() mirrors what the model does inline
(certify.py:39-48), and each timing is checked against that inline retime (identical arrays). One difference from
the model since the arm-slack fix: the model adds tube(v_min) to its arm slack, certify() does not (the arm slack
already leaves the tube out), so where the arm binds these timings are slower than the model's.

Variants (UNKNOWN voxels released; OCC never touched):
  base   archived snapshot (no release)
  ref6   reference: the Rev 5/6 rule written the offline model's way (f1_clause_radius.py prot_clause(0.40) without
         the dropped F1.3 carve): every non-shadow UNKNOWN voxel at z >= table + 0.12 m, > 0.10 m from a protected
         column; protected = OCC above table + 0.25 | off-table & (OCC above table + 0.02 | OCC & never crossed by
         FREE above table + 0.15 & > 0.40 m from the base axis). This is what RECHECK_REV5 reports the drafting
         agent ran (2.35x / 2.47x, -55.7% / -57.7%, 383 / 410 paths >= 2x at 0 / +4 mm).
  f1     the harness rule: out_of_view_prior() on the snapshot read back into map state (OCC = snap.occ minus
         inferred solids, UNKNOWN = snap.unknown, the rest FREE), with F1.1 at its upper bound under the plan's
         convention: seen = 1 everywhere (every remaining UNKNOWN voxel was in some frustum) and seen_clear = 1 only
         on archived object-shadow voxels (snap.shadow > 0: hidden behind an object, so seen outside the robot mask),
         i.e. every other UNKNOWN voxel was only ever seen behind the robot. Snapshots store no seen flag, so F1.1
         cannot be replayed exactly (plan §2.1 item 1). Timed without and with F1.4 (qd_max). Gate 2 uses this.
  f1_strict  the same with seen_clear = 0 everywhere (object shadows also treated as robot-occluded). Every archived
         shadow is the transit target's temporary label 2 (v3_trace.py:1329-1348), which finalize never sees, so
         this variant shows what the strict bound frees around the target.

Run from the work copy (CPU only, CUDA hidden):
  .venv/bin/python scripts/self_clearance_replay.py OUT_DIR [--nproc 96] [--probe N] [--deltas 0,0.004]
  .venv/bin/python scripts/self_clearance_replay.py OUT_DIR --summarize-only
  .venv/bin/python scripts/self_clearance_replay.py OUT_DIR --files REQ.pkl ... [--deltas 0]   (tests/test_v9_f1.py)
Writes OUT_DIR/rows.pkl (per path), OUT_DIR/summary.txt and OUT_DIR/summary.json (gate verdicts).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

WORK = Path(__file__).resolve().parents[1]
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))
# The work copy's packages first: the offline model below inserts the main repo's src on sys.path, but modules already
# imported are not reloaded, so its traceplan.retime is this copy's (with F1.4).
import traceplan.retime  # noqa: E402,F401
import traceplan.scene  # noqa: E402,F401
from traceplan.certify import certify  # noqa: E402
from traceplan.contract import ArmResult, SceneSnapshot  # noqa: E402
from traceplan.objective import Objective  # noqa: E402
from traceplan.retime import retime  # noqa: E402
from traceplan.support import support_distance  # noqa: E402

from reham_robolab import config  # noqa: E402
from reham_robolab.perception import FREE, OCC, UNKNOWN  # noqa: E402
from reham_robolab.self_clearance import (object_shadow, out_of_view_prior, protected_columns,  # noqa: E402
                                             trace_limits)

_MODEL_ENV = os.environ.get("REHAM_RETIME_MODEL")
MODEL_PATH = Path(_MODEL_ENV) if _MODEL_ENV else WORK / "analysis" / "f1_retime_model.py"
MODEL_ROWS = MODEL_PATH.parent / "rows_full.pkl"
RUN = Path(os.path.realpath(WORK / "runs")) / "robolab120_baseline_seed0"    # absolute, as in the model's rows
QD_MAX = tuple(config.P_SELF_CLEARANCE.qd_max)
OVER_TOL = 1e-9          # joint speed above qd_max * (1 + this) counts as overspeed (float rounding below it)


def load_model():
    """The offline model as a module, without writing bytecode into the read-only evidence directory."""
    if "f1_retime_model" in sys.modules:
        return sys.modules["f1_retime_model"]
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Offline retiming model not found at {MODEL_PATH}; set REHAM_RETIME_MODEL to f1_retime_model.py"
        )
    dont = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("f1_retime_model", MODEL_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["f1_retime_model"] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = dont
    assert mod.retime is retime, "the model must time with this work copy's traceplan.retime"
    return mod


def files():
    return sorted(glob.glob(str(RUN / "slots/*/*/v3_trace_ep0/trace/req_*.pkl")))


# ------------------------------------------------------------------------------------------------ release rules
def grid(snap):
    o, res = np.asarray(snap.origin, float), float(snap.res)
    nx, ny, nz = snap.occ.shape
    xc, yc, zc = (o[i] + (np.arange(n) + 0.5) * res for i, n in enumerate((nx, ny, nz)))
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    return X, Y, zc


def ref6_release(snap, M, r_mount=0.40):
    """The reference rule, written the offline model's way (f1_clause_radius.py, prot_clause; no carve)."""
    occ, unk, sh = snap.occ, snap.unknown, snap.shadow
    res, tz = float(snap.res), float(snap.table_z)
    X, Y, zc = grid(snap)
    txy = snap.meta.get("table_xy")
    if txy:
        xmin, xmax, ymin, ymax = txy
        off = (X < xmin - 0.03) | (X > xmax + 0.03) | (Y < ymin - 0.03) | (Y > ymax + 0.03)
    else:
        off = np.zeros(X.shape, bool)
    any_occ = occ.any(axis=2)
    high25 = occ[:, :, zc > tz + 0.25].any(axis=2)
    occ_above02 = occ[:, :, zc > tz + 0.02].any(axis=2)
    free = ~occ & ~unk
    never_trav = ~free[:, :, zc > tz + 0.15].any(axis=2)
    ex = (X - M.BASE_XY[0]) ** 2 + (Y - M.BASE_XY[1]) ** 2 <= r_mount ** 2
    prot = high25 | (off & occ_above02) | (off & any_occ & never_trav & ~ex)
    zok = (zc >= tz + 0.12)[None, None, :]
    return unk & M.far_from(prot, res)[:, :, None] & zok & (sh == 0), prot


def map_state(snap):
    """The snapshot read back into SceneMap terms: state, label, inferred (snapshot.py: occ = OCC | inferred,
    unknown = UNKNOWN obstacles, so occ & unknown = inferred solids; everything else, prior-freed voxels included, is
    FREE)."""
    inferred = snap.occ & snap.unknown
    state = np.full(snap.occ.shape, FREE, np.int8)
    state[snap.unknown] = UNKNOWN
    state[snap.occ & ~snap.unknown] = OCC
    return state, np.asarray(snap.labels), inferred


def f1_release(snap, base_xy, seen=None, seen_clear=None):
    """The harness's F1 out-of-view prior on a snapshot; seen / seen_clear default to F1.1's upper bound."""
    state, label, inferred = map_state(snap)
    X, Y, zc = grid(snap)
    tz = float(snap.table_z)
    seen = np.ones(state.shape, bool) if seen is None else seen
    seen_clear = np.zeros(state.shape, bool) if seen_clear is None else seen_clear
    unknown = (state == UNKNOWN) & ~inferred
    return out_of_view_prior(state, label, unknown, seen, seen_clear, zc, np.stack([X, Y], -1), tz,
                             snap.meta.get("table_xy"), base_xy, tz + 0.12, float(snap.res))


def near_base_columns(snap, M, prot, r=0.40):
    X, Y, _ = grid(snap)
    return int((prot & ((X - M.BASE_XY[0]) ** 2 + (Y - M.BASE_XY[1]) ** 2 <= r ** 2)).sum())


def v8_protected(snap):
    """v8's protection on the same read-back state (perception.py:296-305), for the mechanism counts."""
    state, _, _ = map_state(snap)
    X, Y, zc = grid(snap)
    tz, txy = float(snap.table_z), snap.meta.get("table_xy")
    occ = state == OCC
    prot = occ[:, :, zc > tz + 0.25].any(axis=2)
    if txy:
        xmin, xmax, ymin, ymax = txy
        off = (X < xmin - 0.03) | (X > xmax + 0.03) | (Y < ymin - 0.03) | (Y > ymax + 0.03)
        prot = prot | (off & occ.any(axis=2))
    return prot


# ------------------------------------------------------------------------------------------------ per path
class OnceReport:
    """An Objective whose dense report is computed once: certify() runs twice per variant (v8 and F1.4 limits)."""

    def __init__(self, obj):
        self.obj, self.flags, self.rep = obj, obj.flags, None

    def dense_report(self, th, n):
        if self.rep is None:
            self.rep = self.obj.dense_report(th, n)
        return self.rep


def same_timed(a, b):
    return all(np.array_equal(getattr(a, f), getattr(b, f)) for f in ("t", "p", "R", "q", "tube", "speed"))


def joint_speed(T):
    q = np.asarray(T.q, float)
    dt = float(T.t[1] - T.t[0]) if len(T.t) > 1 else 1.0 / 15.0
    if len(q) < 2:
        return 0.0
    return float((np.abs(np.diff(q[:, :7], axis=0)) / dt / np.asarray(QD_MAX)).max())


def timing(M, T, L):
    r = M.timing_metrics(T, L)
    r["qd_ratio"] = joint_speed(T)
    return r


def work(f, deltas=(0.0, 0.004)):
    M = load_model()
    t0 = time.time()
    try:
        rq, rs = pickle.load(open(f, "rb"))
    except Exception as e:  # noqa: BLE001
        return {"f": f, "error": f"load {e!r}"}
    if rs.result != "certified" or rs.timed is None:
        return None
    out = {"f": f, "task": f.split("/slots/")[1].split("/")[0], "holding": rq.holding is not None}
    path = os.path.join(os.path.dirname(f), "snapshots", f"v{rq.scene_version}.npz")
    if not os.path.exists(path):
        out["error"] = "no snapshot"
        return out
    snap0 = SceneSnapshot.load(path)
    sp, th, ts, R, p = M.dense_path(rs)
    ar = M.find_arm(rq, p.astype(np.float32).astype(float))
    if ar is None:
        out["error"] = "no matching arm call"
        return out
    Q = np.asarray(ar.q, float)
    m, lim = rq.margins, rq.limits
    tz, txy = float(snap0.table_z), snap0.meta.get("table_xy")
    W = M.RM.points_world(M.RM.full_q(Q, rq.finger), groups=[0])
    out["L"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    out["archived"] = timing(M, rs.timed, float(np.linalg.norm(np.diff(np.asarray(rs.timed.p), axis=0), axis=1).sum()))

    # release sets
    rel_ref, prot_ref = ref6_release(snap0, M)
    ones = np.ones(snap0.occ.shape, bool)
    rel_f1 = f1_release(snap0, M.BASE_XY, seen=ones, seen_clear=snap0.shadow > 0)       # plan convention (gate 2)
    rel_strict = f1_release(snap0, M.BASE_XY, seen=ones, seen_clear=np.zeros_like(ones))
    rel_noguard = f1_release(snap0, M.BASE_XY, seen=np.zeros_like(ones), seen_clear=np.zeros_like(ones))
    state, label, inferred = map_state(snap0)
    shadow_live = object_shadow(state, label)
    X, Y, zc = grid(snap0)
    prot_f1 = protected_columns(state == OCC, state == FREE, zc, np.stack([X, Y], -1), tz, txy, M.BASE_XY)
    out["release"] = {
        "ref6": int(rel_ref.sum()), "f1": int(rel_f1.sum()), "f1_strict": int(rel_strict.sum()),
        "only_ref6": int((rel_ref & ~rel_f1).sum()), "only_f1": int((rel_f1 & ~rel_ref).sum()),
        "only_ref6_inferred": int((rel_ref & ~rel_f1 & inferred).sum()),
        "shadow_f1": int((rel_f1 & (snap0.shadow > 0)).sum()),              # archived object shadows released
        "shadow_f1_strict": int((rel_strict & (snap0.shadow > 0)).sum()),
        "shadow_f1_live": int((rel_strict & (shadow_live > 0)).sum()),      # by the harness's own shadow rule
        "guard_kept": int((rel_noguard & ~rel_strict).sum()),               # voxels the shadow guard keeps unknown
        "shadow_ref6": int((rel_ref & (snap0.shadow > 0)).sum()),
        "shadow_unknown": int((snap0.unknown & (snap0.shadow > 0)).sum()),
        "shadow_mismatch": int(((snap0.shadow > 0) != (shadow_live > 0))[snap0.unknown].sum()),
        "prot_near_base": {"v8": near_base_columns(snap0, M, v8_protected(snap0)),
                           "ref6": near_base_columns(snap0, M, prot_ref), "f1": near_base_columns(snap0, M, prot_f1)},
        "prot_cols": {"ref6": int(prot_ref.sum()), "f1": int(prot_f1.sum()),
                      "differ": int((prot_ref != prot_f1).sum())},
    }

    start = {"R": np.asarray(rq.start_R, float), "p": np.asarray(rq.start_p, float)}
    e = rq.ends[rs.end_index] if rs.end_index is not None and rs.end_index < len(rq.ends) else None
    a = None
    if e is not None and e.approach is not None:
        a = np.asarray(e.approach, float) / np.linalg.norm(e.approach)
    end = {"R": np.asarray(rs.end_R, float), "p": np.asarray(rs.end_p, float), "approach": a}
    cfg0 = {k: m[k] for k in ("tube0", "tube_k", "v_min") + tuple(k for k in ("tube_w", "w_min") if k in m)}
    cfg0.update({k: lim[k] for k in ("v_max", "a_max", "w_max", "dt", "v_slow")})
    config.configure("v9", "F1")
    try:
        rq_f1 = replace(rq, limits=trace_limits(rq.limits))     # the request an F1 harness sends (F1.4)
    finally:
        config.reset()
    assert rq_f1.limits["qd_max"] == QD_MAX and "qd_max" not in rq.limits
    cand = SimpleNamespace(src=None, q=None)    # only shapes certify's posture reference, which the arm answer ignores
    out["certify"] = {"rejected": [], "inline_mismatch": []}
    fo_arm = M.BoxField(snap0.occ, snap0.origin, snap0.res, 0.0)
    flat = W.reshape(-1, 3)
    do_raw = fo_arm(flat, 0.0).reshape(W.shape[:2])
    inside = do_raw <= 0.0
    cpl = (support_distance(W, tz, txy) - 0.5 * M.PR).min(1)
    occ_cache = {}
    variants, alias = {"base": np.zeros_like(snap0.unknown)}, {}
    for tag, rel in (("ref6", rel_ref), ("f1", rel_f1), ("f1_strict", rel_strict)):
        twin = next((t for t, r in variants.items() if t != "base" and np.array_equal(r, rel)), None)
        if twin is None:
            variants[tag] = rel
        else:
            alias[tag] = twin                    # identical release set: identical chain inputs and timing
    out["same_release"] = alias.get("f1") == "ref6"
    out["alias"] = alias
    for tag, rel in variants.items():
        unk = snap0.unknown & ~rel
        snap = M.variant_snapshot(snap0, unk)
        du = M.BoxField(unk, snap0.origin, snap0.res, 0.0)(flat).reshape(W.shape[:2])
        res = {}
        for delta in deltas:
            do = np.where(inside, 0.0, np.minimum(do_raw + delta, M.HORIZON))
            arm_sl, _, _ = M.arm_slack_model(do, du, cpl, m)
            snap.exact = M.make_exact(snap, delta, occ_cache)
            prog, flags = M.program_for(rq, snap, rq.terms, start, end)
            obj = OnceReport(Objective(prog, snap, rq.bodies, sp, start, end, "cpu", margins=m, flags=flags))

            def arm(R_, p_, s_, q_ref, clearance=arm_sl):          # the archived rollout, the model's arm slack
                return ArmResult(True, Q, clearance=clearance)
            dkey = f"d{int(round(delta * 1000))}"
            for key, req in ((dkey, rq), (dkey + "_qd", rq_f1)) if tag != "base" else ((dkey, rq),):
                ok, cert = certify(obj, th, req, cand, arm, n=M.N_DENSE)
                rep = obj.rep
                # certify's chain inline (certify.py:39-48), as a check on the call above. The arm slack goes in as it
                # is: arm_slack_model, like body.make_arm_check, already leaves the tube out (the model's own chain
                # still adds tube(v_min) to it, the double count certify.py no longer makes)
                term_slack = (np.min(np.stack(list(rep["slack"].values())), 0) if rep["slack"]
                              else np.full(M.N_DENSE, np.inf))
                slack = np.minimum(term_slack, arm_sl)
                cfg = dict(cfg0, slow=rep["slow"] if rep["slow"].any() else None)
                if key.endswith("_qd"):
                    cfg["qd_max"] = QD_MAX
                T_inline = retime(rep["p"], rep["R"], Q, rep["ts"], slack, cfg)
                if not ok:              # a term violated under the voxel-cube geometry: time it inline, as the model
                    out["certify"]["rejected"].append((tag, key, cert.get("reason")))
                    T = T_inline
                else:
                    T = cert["timed"]
                    if not same_timed(T, T_inline):
                        out["certify"]["inline_mismatch"].append((tag, key))
                res[key] = timing(M, T, out["L"])
        out[tag] = res
    for tag, twin in alias.items():
        out[tag] = out[twin]
    out["sec"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ summary
def summarize(rows, model_rows=None):
    """Text lines and a dict of gate numbers."""
    ok = [r for r in rows if "error" not in r]
    err = [r for r in rows if "error" in r]
    L, S = [], {"paths": len(ok), "errors": len(err)}
    L.append(f"paths {len(ok)} usable, {len(err)} errors {sorted(set(r['error'] for r in err))}")
    # 1) the chain reproduces the offline model's baseline, path by path
    if model_rows is not None:
        mb = {r["f"]: r for r in model_rows if "error" not in r}
        for d in ("d0", "d4"):
            pairs = [(r["base"][d]["dur"], mb[r["f"]]["base"][f"model_{d}"]["dur"]) for r in ok
                     if r["f"] in mb and d in r["base"]]
            if pairs:
                a = np.array(pairs)
                same = int(np.sum(np.abs(a[:, 0] - a[:, 1]) <= 1e-9))
                S[f"base_matches_model_{d}"] = [same, len(a)]
                L.append(f"[{d}] base vs offline model rows_full.pkl: identical duration {same}/{len(a)}; "
                         f"max |diff| {np.abs(a[:, 0] - a[:, 1]).max():.2e} s")
    rej = [x for r in ok for x in r["certify"]["rejected"]]
    mis = [x for r in ok for x in r["certify"]["inline_mismatch"]]
    S["certify_rejected"], S["certify_inline_mismatch"] = len(rej), len(mis)
    L.append(f"traceplan.certify.certify() accepted every replayed timing but {len(rej)} (timed inline instead: "
             f"{sorted(set((t, k, str(why)[:40]) for t, k, why in rej))[:6]}); its timing differs from the model's "
             f"inline chain in {len(mis)} cases")
    # 2) release sets: the harness rule vs the reference rule
    same = sum(r["same_release"] for r in ok)
    only_ref = np.array([r["release"]["only_ref6"] for r in ok])
    only_f1 = np.array([r["release"]["only_f1"] for r in ok])
    S["release_identical_paths"] = [int(same), len(ok)]
    L.append(f"release sets identical (harness F1 rule vs reference): {same}/{len(ok)} paths; voxels only in reference "
             f"{only_ref.sum()} (inferred solids {sum(r['release']['only_ref6_inferred'] for r in ok)}), only in "
             f"harness {only_f1.sum()}; released voxels total ref6 {sum(r['release']['ref6'] for r in ok)}, "
             f"f1 {sum(r['release']['f1'] for r in ok)}")
    sh = [r["release"]["shadow_f1"] for r in ok]
    sh_strict = [r["release"]["shadow_f1_strict"] for r in ok]
    sh_live = [r["release"]["shadow_f1_live"] for r in ok]
    S["shadow_release_paths"] = [int(sum(x > 0 for x in sh)), len(ok)]
    S["shadow_release_paths_strict"] = [int(sum(x > 0 for x in sh_strict)), len(ok), int(sum(sh_strict))]
    S["shadow_release_paths_live_rule"] = [int(sum(x > 0 for x in sh_live)), len(ok)]
    L.append(f"object-shadow voxels released (archived snap.shadow, all label 2 = the transit target): paths with any "
             f"{sum(x > 0 for x in sh)}/{len(ok)} under the plan's convention (f1), {sum(x > 0 for x in sh_strict)}"
             f"/{len(ok)} ({sum(sh_strict)} voxels) under the strict bound (f1_strict); by the harness's own "
             f"finalize-time shadow rule {sum(x > 0 for x in sh_live)}/{len(ok)} (strict); shadow-unknown voxels in "
             f"the snapshots {sum(r['release']['shadow_unknown'] for r in ok)}; archived vs recomputed shadow disagree "
             f"on {sum(r['release']['shadow_mismatch'] for r in ok)} voxels (the target's one-voxel propagate_label "
             f"ring is not a column shadow); voxels the harness's shadow guard keeps unknown "
             f"{sum(r['release']['guard_kept'] for r in ok)} in {sum(r['release']['guard_kept'] > 0 for r in ok)} paths")
    for k in ("v8", "ref6", "f1"):
        v = [r["release"]["prot_near_base"][k] for r in ok]
        L.append(f"protected columns within 0.40 m of the base axis, {k}: median {np.median(v):.0f}, p90 "
                 f"{np.percentile(v, 90):.0f}, max {max(v)}")
    # 3) timing
    arch = np.array([r["archived"]["dur"] for r in ok])
    L.append(f"archived TRACE time {arch.sum():.0f} s; archived joint overspeed paths "
             f"{sum(r['archived']['qd_ratio'] > 1 + OVER_TOL for r in ok)}")
    for d in ("d0", "d4"):
        if d not in ok[0]["base"]:
            continue
        base = np.array([r["base"][d]["dur"] for r in ok])
        Lsum = sum(r["L"] for r in ok)
        L.append(f"[{d}] base (model) TRACE time {base.sum():.0f} s, pooled speed {Lsum / base.sum():.3f} m/s")
        for tag, key in (("ref6", d), ("f1", d), ("f1", d + "_qd"), ("f1_strict", d), ("f1_strict", d + "_qd")):
            dur = np.array([r[tag][key]["dur"] for r in ok])
            su = base / dur
            ratio = np.array([r[tag][key]["qd_ratio"] for r in ok])
            n_over = int((ratio > 1 + OVER_TOL).sum())
            name = f"{tag}{'+F1.4' if key.endswith('_qd') else ''}"
            S[f"{name}_{d}"] = {"time_s": float(dur.sum()), "time_change": float(dur.sum() / base.sum() - 1),
                                "median_speedup": float(np.median(su)), "paths_2x": int((su >= 2).sum()),
                                "overspeed_paths": n_over, "max_qd_ratio": float(ratio.max()),
                                "pooled_speed": float(Lsum / dur.sum())}
            L.append(f"[{d}] {name:8s} TRACE time {dur.sum():7.0f} s ({100 * (dur.sum() / base.sum() - 1):+.1f}%), "
                     f"median per-path speed-up {np.median(su):.2f}x, paths >= 2x {int((su >= 2).sum())}/{len(ok)}, "
                     f"pooled speed {Lsum / dur.sum():.3f} m/s, joint overspeed {n_over} paths "
                     f"(max ratio {ratio.max():.3f})")
        # per-path agreement: harness F1 (no F1.4) vs the reference, and what F1.4 changes
        a = np.array([r["f1"][d]["dur"] for r in ok])
        b = np.array([r["ref6"][d]["dur"] for r in ok])
        c = np.array([r["f1"][d + "_qd"]["dur"] for r in ok])
        agree = int((np.abs(a - b) <= 1e-9).sum())
        S[f"duration_agreement_{d}"] = [agree, len(ok)]
        rel = np.abs(a / b - 1)
        L.append(f"[{d}] per path, harness F1 vs reference duration: identical {agree}/{len(ok)}, within 5% "
                 f"{int((rel <= 0.05).sum())}, max rel diff {rel.max():.4f}")
        e = np.array([r["f1_strict"][d]["dur"] for r in ok])
        agree_s = int((np.abs(e - b) <= 1e-9).sum())
        S[f"duration_agreement_strict_{d}"] = [agree_s, len(ok)]
        L.append(f"[{d}] per path, harness F1 strict bound vs reference duration: identical {agree_s}/{len(ok)}, "
                 f"max rel diff {np.abs(e / b - 1).max():.4f}")
        ch = np.flatnonzero(np.abs(c - a) > 1e-9)
        L.append(f"[{d}] F1.4 changes {len(ch)} paths' duration: "
                 + ", ".join(f"{ok[i]['task']}:{Path(ok[i]['f']).stem} {a[i]:.2f}->{c[i]:.2f} s "
                             f"(qd ratio {ok[i]['f1'][d]['qd_ratio']:.2f})" for i in ch[:12]))
    return L, S


GATES = """Gate 2 (plan §3 M0): F1 implementation agrees path by path with the offline retime model and reproduces
-55.7% / -57.7% TRACE time and a per-path median speed-up >= 2.3x at the 0 / +4 mm offsets; joint overspeed 0/628
after F1.4; object-shadow voxels released 0/628."""


def verdict(S):
    out = {}
    for d, target in (("d0", -0.557), ("d4", -0.577)):
        k = f"f1+F1.4_{d}"
        if k in S:
            out[f"time_{d}"] = {"value": S[k]["time_change"], "plan": target,
                                "pass": abs(S[k]["time_change"] - target) <= 0.01}
            out[f"median_speedup_{d}"] = {"value": S[k]["median_speedup"], "pass": S[k]["median_speedup"] >= 2.3}
            out[f"overspeed_{d}"] = {"value": S[k]["overspeed_paths"], "pass": S[k]["overspeed_paths"] == 0}
            out[f"ref6_time_{d}"] = {"value": S[f"ref6_{d}"]["time_change"], "plan": target,
                                     "pass": abs(S[f"ref6_{d}"]["time_change"] - target) <= 0.01}
    out["shadow"] = {"value": S["shadow_release_paths"], "pass": S["shadow_release_paths"][0] == 0,
                     "strict_bound": S["shadow_release_paths_strict"]}
    out["release_agreement"] = {"value": S["release_identical_paths"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--nproc", type=int, default=96)
    ap.add_argument("--probe", type=int, default=0, help="only N random certified requests (seed 0)")
    ap.add_argument("--deltas", default="0,0.004")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--files", nargs="*", help="replay only these request pickles (the unit test's handful)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        rows = pickle.load(open(out / "rows.pkl", "rb"))
    else:
        fs = [os.path.realpath(f) for f in args.files] if args.files else files()
        if args.probe:
            fs = list(np.random.default_rng(0).choice(fs, min(len(fs), 4 * args.probe), replace=False))
        from functools import partial
        from multiprocessing import Pool
        t = time.time()
        fn = partial(work, deltas=tuple(float(x) for x in args.deltas.split(",")))
        with Pool(min(args.nproc, len(fs))) as pool:
            rows = [r for r in pool.imap_unordered(fn, fs, chunksize=1) if r]
        if args.probe:
            rows = [r for r in rows if "error" not in r][:args.probe] + [r for r in rows if "error" in r]
        rows.sort(key=lambda r: r["f"])
        pickle.dump(rows, open(out / "rows.pkl", "wb"))
        print(f"{len(rows)} rows in {time.time() - t:.0f} s")
    model_rows = pickle.load(open(MODEL_ROWS, "rb")) if MODEL_ROWS.exists() else None
    lines, S = summarize(rows, model_rows)
    M = load_model()
    S["verdict"] = verdict(S)
    S["modules"] = {"traceplan.retime": sys.modules["traceplan.retime"].__file__,
                    "reham_robolab.self_clearance": sys.modules["reham_robolab.self_clearance"].__file__,
                    "model": M.__file__, "model_retime_is_work_copy": M.retime is retime}
    S["qd_max"] = list(QD_MAX)
    text = "\n".join([GATES, ""] + lines + ["", "verdict: " + json.dumps(S["verdict"], indent=1),
                                           "modules: " + json.dumps(S["modules"], indent=1)])
    (out / "summary.txt").write_text(text + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
