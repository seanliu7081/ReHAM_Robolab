"""Shared rig of the v9 F7 TRACE tests (PLAN rev 2 step 1, tests 16-19): TRACE's arm check (body.make_arm_check) on
fixed joint rollouts. Imports only numpy and modules that exist in the v8 base (body, droid_model, levels), so the
fixture builder (analysis/reham_chassis_20261211/impl/step1/partc/build_trace_fixture.py) runs the same rig on the
base source to record the base digests of tests/data/f7_trace_rollouts.json.

The harness stub: the real robot model; DroidControllerModel with its rollout replaced by the fixture rollout (zero
tracking error, so only the clearance, plane, limit, jump and self terms decide); an analytic scene (a far sphere for
the observed and unseen clearances, a horizontal plane); rb.q() = [start q7, f, -f]; motion_v3.self_guard = the shared
DroidSelfCollisionCheck (F7's guard_of takes it from there)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FIXTURE = Path(__file__).parent / "data" / "f7_trace_rollouts.json"
SCENES = {
    "far": {"plane_z": -0.8},          # nothing near: only the self term (F7) can refuse
    "plane": {"plane_dz": 0.004},      # a plane 4 mm below the lowest arm point of the rollout: arm_clearance
}
SPHERE = (np.array([1.5, 0.0, 0.3]), np.array([1.5, 0.2, 0.3]), 0.1)   # observed, unseen centre; radius


def load():
    return json.loads(FIXTURE.read_text())


def arrays(case):
    """(start_q7, finger, Q (N,7), p (N,3)) of a fixture case."""
    return (np.array(case["start_q"], float), float(case["finger"]), np.array(case["Q"], float),
            np.array(case["p"], float))


def harness(rm, sg, Q, start_q, finger, scene="far"):
    from reham_robolab.droid_model import DroidControllerModel

    cm = DroidControllerModel(rm)
    n = len(Q)
    cm.rollout = lambda q0, R, p, q_ref: (np.array(Q, float), np.zeros(n), np.zeros(n))
    obs, unseen, rad = SPHERE
    ck = SimpleNamespace(
        pr=rm.points.radius, attached=None,
        point_clearance=lambda W, held, unknown: np.linalg.norm(W - (unseen if unknown else obs), axis=-1) - rad)
    if scene == "far":
        z0 = SCENES["far"]["plane_z"]
    else:
        W = rm.points_world(rm.full_q(np.asarray(Q, float), finger), groups=[0])
        z0 = float(W[..., 2].min()) - SCENES["plane"]["plane_dz"]
    sc = SimpleNamespace(plane_distance=lambda W: W[..., 2] - z0)
    q9 = np.r_[np.asarray(start_q, float), finger, -finger]
    return SimpleNamespace(rm=rm, cm=cm, checker=ck, scene=sc, rb=SimpleNamespace(q=lambda: q9.copy()),
                           motion_v3=SimpleNamespace(self_guard=sg))


def arm_inputs(rm, Q, p, finger):
    """TRACE's arm-check arguments for rollout Q: R = the site orientation along Q, p = the path, s = linspace(0, 1, N),
    q_ref = Q."""
    R = rm.site_pose(rm.full_q(np.asarray(Q, float), finger))[0]
    return R, np.asarray(p, float), np.linspace(0.0, 1.0, len(Q)), np.asarray(Q, float)


def run(rm, sg, case, scene="far"):
    """(arm_check, ArmResult) of the current config on one fixture case."""
    from reham_robolab.body import make_arm_check
    from reham_robolab.levels import LADDER, ZONE

    start_q, finger, Q, p = arrays(case)
    arm = make_arm_check(harness(rm, sg, Q, start_q, finger, scene), LADDER, ZONE, finger)
    return arm, arm(*arm_inputs(rm, Q, p, finger))


def _sha(x):
    return None if x is None else hashlib.sha256(np.ascontiguousarray(np.asarray(x, float)).tobytes()).hexdigest()


def digest(res):
    """Byte-level digest of an ArmResult: flags, exact float reprs, sha256 of the q and clearance arrays, the detail."""
    return {"ok": bool(res.ok), "reason": res.reason, "at_t": repr(res.at_t), "min_clearance": repr(res.min_clearance),
            "q": _sha(res.q), "clearance": _sha(res.clearance), "detail": json.dumps(res.detail, sort_keys=True)}
