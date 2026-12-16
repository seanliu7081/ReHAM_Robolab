"""Robot bodies and the controller model behind the TRACE contract (DESIGN §3.3).

TRACE knows no robot: the harness hands it collision spheres rigid in the grip-site frame (hand, link 7, payload)
and answers its arm check by rolling the controller's own redundancy resolution along the path, so the arm is
checked where the absolute-pose OSC will actually put it.
"""
from __future__ import annotations

import time
from copy import copy
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm
from traceplan.contract import GROUPS, ArmResult, Spheres

from . import limit_escape, config, self_escape
from .geometry import rot_err
from .guard import GUARD, f8_depth_limit, f8_out_depth
from .levels import tube

BODY = {"palm": 0.012, "finger": 0.008, "link": 0.02, "payload": 0.015, "payload_r": 0.009, "payload_gap": 0.003}
ROLLOUT = {"lam": 0.03, "null_gain": 0.3, "stride": 8, "key_iters": 2, "iters": 4, "limit_margin": 0.02}
ARM = {"err_p": 0.003, "err_r": 0.03, "at_limit": 0.01, "dq_max": 0.35}


def _cover(pts, spacing, r0):
    """Voxel-downsample at `spacing`: one sphere per occupied voxel at the middle of its points' box, radius = its
    farthest point + r0, so the spheres cover every sample sphere."""
    _, inv = np.unique(np.floor(pts / spacing).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, inv, pts)
    np.maximum.at(hi, inv, pts)
    c = 0.5 * (lo + hi)
    r = np.zeros(n)
    np.maximum.at(r, inv, np.linalg.norm(pts - c[inv], axis=1))
    return c, r + r0


def hand_spheres(rm, finger, cfg=BODY):
    """Palm and finger collision samples at this finger opening plus link 7 (rigid with the hand), as spheres in
    the grip-site frame (groups palm, finger, link)."""
    qf = rm.full_q(np.zeros((1, 7)), finger)
    Rs, ps = rm.site_pose(qf)
    L = (rm.points_world(qf)[0] - ps[0]) @ Rs[0]
    g, rad, body = rm.points.group, rm.points.radius, rm.points.body
    link7_name = "panda_link7" if "panda_link7" in rm.body_names else "robot0_link7"
    parts = (("palm", g == 1), ("finger", g == 2), ("link", body == rm.body_names.index(link7_name)))
    C, R, G = [], [], []
    for name, sel in parts:
        c, r = _cover(L[sel], cfg[name], rad[sel].max())
        C.append(c)
        R.append(r)
        G.append(np.full(len(c), GROUPS.index(name)))
    return Spheres(np.concatenate(C), np.concatenate(R), np.concatenate(G))


def payload_spheres(attached, cfg=BODY):
    """The held object's closed collision model as spheres (group payload). Radius at least 0.9 cm and always the
    voxel's farthest sample plus half the hull-sample spacing, so the surface between samples is covered too."""
    c, r = _cover(attached.pts_site, cfg["payload"], cfg["payload_gap"])
    return Spheres(c, np.maximum(r, cfg["payload_r"]), np.full(len(c), GROUPS.index("payload")))


class ControllerModel:
    """Model of the absolute-pose OSC (robosuite OSC_POSE, position and orientation uncoupled). Per substep it applies
    tau = J_p^T L_p f + J_o^T L_o m + null space + bias, f = kp e_p - kd v, m = kp e_o - kd w, kd = 2 damping sqrt(kp),
    so the grip site closes x'' = A (kp e - kd x') with A = Lambda^-1 blockdiag(L_p, L_o), Lambda = (J M^-1 J^T)^-1,
    and L_p, L_o the inverses of its diagonal blocks. A is not the identity: on the Panda (large rotor armature) its
    eigenvalues span about 0.2-1.8, a slow, lightly damped position/orientation mode that a per-axis lead command
    excites (1 cm off the path at the end of a 20 cm radial move, measured). `predict` is the exact one-step
    discretization with the command held (the contact detector's prediction; its error is the contact signal),
    `command` its inverse along a timed path (the executor's feedforward), `rollout` the redundancy resolution."""

    def __init__(self, rm, kp=150.0, damping=1.0, dt=0.05, cfg=ROLLOUT, kp_null=10.0):
        self.rm, self.kp, self.dt, self.cfg = rm, kp, dt, cfg
        self.kd = 2.0 * damping * np.sqrt(kp)
        # robosuite's OSC null-space posture loop: tau_null = N^T M (kp_null (q_post - q) - 2 sqrt(kp_null) q')
        self.kp_null, self.kd_null = kp_null, 2.0 * np.sqrt(kp_null)
        lim = rm.limits[:7]
        self.lo, self.hi = lim[:, 0] + cfg["limit_margin"], lim[:, 1] - cfg["limit_margin"]

    def coupling(self, q):
        """A (6,6) and the grip-site Jacobian (6,7) at the robot configuration q (9,)."""
        J = self.rm.jacobian(np.asarray(q, float)[None])[0]
        Li = J @ np.linalg.solve(self.rm.mass_matrix(q), J.T)
        B = np.zeros((6, 6))
        B[:3, :3], B[3:, 3:] = np.linalg.inv(Li[:3, :3]), np.linalg.inv(Li[3:, 3:])
        return Li @ B, J

    def predict(self, A, e, v):
        """(e, v) one control step later under a held command: e = pose minus command (position, rotation vector) and
        v = (linear, angular) velocity, both (6,)."""
        F = np.block([[np.zeros((6, 6)), np.eye(6)], [-self.kp * A, -self.kd * A]])
        z = expm(F * self.dt) @ np.r_[e, v]
        return z[:6], z[6:]

    def posture(self, q, qd, qdd):
        """Posture command whose null-space loop tracks q(t): q + (q'' + kd_null q') / kp_null, the loop's inverse.
        Commanding q itself leaves the elbow ~kd_null/kp_null = 0.63 s behind the rolled-out arm the certificate checked."""
        return q + (qdd + self.kd_null * qd) / self.kp_null

    def command(self, A, J, v, qdd):
        """Pose offset (6,) of the command held over one step of a path, from the path's velocity v (6,) and joint
        acceleration qdd (7,) at the step's middle: (A^-1 J qdd + kd v) / kp, the closed loop's inverse (J qdd is the
        site acceleration the joint torques must produce; the per-axis lead x(t + kd/kp) is its decoupled first-order
        part)."""
        return (np.linalg.solve(A, J @ qdd) + self.kd * v) / self.kp

    def _dls(self, Q, R, P, Qref, lo, hi):
        """One damped least-squares step per row toward (R, P), with null-space attraction to Qref."""
        rm, c = self.rm, self.cfg
        qf = rm.full_q(Q)
        Rb, Pb = rm.fk(qf)
        Rs, ps = rm.site_pose(qf, Rb, Pb)
        ep, er = P - ps, rot_err(R, Rs)
        # bounded steps, as CP-5's IK: a far target must not throw the linearization away
        ep = ep * np.minimum(1.0, 0.08 / np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-9))
        er = er * np.minimum(1.0, 0.4 / np.maximum(np.linalg.norm(er, axis=1, keepdims=True), 1e-9))
        J = rm.jacobian(qf, Rb, Pb)
        Jp = np.swapaxes(J, 1, 2) @ np.linalg.inv(J @ np.swapaxes(J, 1, 2) + c["lam"] ** 2 * np.eye(6))
        dq = (Jp @ np.concatenate([ep, er], 1)[..., None])[..., 0]
        dq += ((np.eye(7) - Jp @ J) @ (c["null_gain"] * (Qref - Q))[..., None])[..., 0]
        return np.clip(Q + dq, lo, hi)

    def rollout(self, q0, R, p, q_ref):
        """Joint configurations the controller reaches along the pose path: DLS warm-started from the previous
        configuration (sequentially on every stride-th sample, which keeps the branch), interpolated between them
        and refined together. Returns (q (N,7), err_p (N,), err_r (N,))."""
        c, N = self.cfg, len(p)
        keys = np.unique(np.r_[np.arange(0, N, c["stride"]), N - 1])
        q0_7 = np.asarray(q0, float)[:7]
        lim = self.rm.limits[:7]
        lo = np.minimum(self.lo, np.maximum(lim[:, 0] + 0.001, q0_7 - 1e-4))
        hi = np.maximum(self.hi, np.minimum(lim[:, 1] - 0.001, q0_7 + 1e-4))
        q = np.clip(q0_7, lo, hi)[None]
        Qk = []
        for k in keys:
            for _ in range(c["key_iters"]):
                q = self._dls(q, R[k:k + 1], p[k:k + 1], q_ref[k:k + 1], lo, hi)
            Qk.append(q[0])
        Qk = np.array(Qk)
        Q = np.stack([np.interp(np.arange(N), keys, Qk[:, j]) for j in range(7)], 1)
        for _ in range(c["iters"]):
            Q = self._dls(Q, R, p, q_ref, lo, hi)
        Rs, ps = self.rm.site_pose(self.rm.full_q(Q))
        return Q, np.linalg.norm(p - ps, axis=1), np.linalg.norm(rot_err(R, Rs), axis=1)


JOINT_SLACK = 0.10      # rad: an end posture keeps this far from every joint limit when it can (see ik_check)


def _zone_need(margin, c, p, zone, end_floor=None, final_only=False):
    """Allow departure from low clearance while enforcing the guard floor near a planned end. final_only (v9 F8.3,
    zone_guard_align): the end floor holds on the final sample and on end-zone samples outside the start zone only, so
    inside the start zone the start relief stands until the destination."""
    need = np.full(len(c), margin, dtype=float)
    near0 = np.linalg.norm(p - p[0], axis=1) < zone
    need[near0] = np.minimum(need[near0], c[0] - 0.001)
    near1 = np.linalg.norm(p - p[-1], axis=1) < zone
    need[near1] = np.minimum(need[near1], c[-1] - 0.001)
    if end_floor is not None and final_only:
        sel = near1 & ~near0          # v9 F8.3: end-zone samples outside the start zone ...
        sel[-1] = True                # ... and the destination (cf. near_start[-1] = False in make_arm_check)
        need[sel] = np.maximum(need[sel], end_floor)
    elif end_floor is not None:
        # Applies even when the start and end zones overlap, e.g. on a wrist rotation.
        need[near1] = np.maximum(need[near1], end_floor)
    return need


def _f8_arm_close(c, cpl, Cw, W, p, zone, m_arm, m_plane, margins, plane_of, pr, box, lim):
    """v9 F8.3 zone_guard_align (PLAN step 2; F8_DESIGN 2.4 (9); DECISIONS D5, D21): make_arm_check's clearance
    refusals with the arm end floor on the destination only. c, cpl: per-sample arm scene / table clearance (the
    minima of the per-point Cw and of plane_of(W) - 0.5 pr), p: the path. D21: an arm point deeper outside the map box
    than `lim` (f8_depth_limit; None = no limit) keeps v8's need. Returns (close_v8, close, kept): v8's refusals,
    F8's (a subset: F8.3 only lowers needs) and the samples D21 kept refused."""
    n_c = _zone_need(m_arm, c, p, zone, end_floor=margins["guard"]["arm"], final_only=True)
    n_p = _zone_need(m_plane, cpl, p, zone, end_floor=margins["guard_plane"]["arm"], final_only=True)
    o_c = _zone_need(m_arm, c, p, zone, end_floor=margins["guard"]["arm"])
    o_p = _zone_need(m_plane, cpl, p, zone, end_floor=margins["guard_plane"]["arm"])
    close_v8 = (c < o_c) | (cpl < o_p)
    close = (c < n_c) | (cpl < n_p)
    kept = np.zeros(len(c), bool)
    if lim is not None and (close_v8 & ~close).any():
        # D21 (out_of_map): only where F8.3 relieves a sample does the per-point rule matter
        deep = np.ones(W.shape[:2], bool) if box is None or not np.isfinite(lim) else f8_out_depth(W, box) > lim
        if deep.any():
            Cp = plane_of(W) - 0.5 * pr
            sh_c, dp_c = np.where(deep, np.inf, Cw).min(1), np.where(deep, Cw, np.inf).min(1)
            sh_p, dp_p = np.where(deep, np.inf, Cp).min(1), np.where(deep, Cp, np.inf).min(1)
            close_d21 = (sh_c < n_c) | (sh_p < n_p) | (dp_c < o_c) | (dp_p < o_p)
            kept = close_d21 & ~close
            close = close_d21
    return close_v8, close, kept


def _f7_self_term(sg, P7, rm, Q, finger, f0, d0, stop=None, fk_rows=None):
    """v9 F7 self_collision_escape (PLAN step 1, F7_DESIGN 2.5; DECISIONS D33, D34): the arm check's self term on
    rolled-out joints Q (N,7) with the request's finger opening. Robot model only (the self-collision guard's samples).
    - d12 per sample (`distance_many`, capped at trace_cap_m); need trace_need_m mid-path, trace_end_m on the final
      sample (no _zone_need: no end-floor bleed in the self term).
    - Start relief, only when the start is below trace_need_m (f0 = its fine clearance, else None; d0 = its d12): from
      the first sample until the path first clears trace_need_m the d12 need is waived; the final sample is never
      relieved. Inside that window (D33):
      - the user's floor: a sample whose d12 < min(floor_m, d0 - noise_m) is refused;
      - on EVERY relief sample with d12 < trace_cap_m (all of them: the window ends below trace_need_m) the fine metric
        must stay within trace_dip_m of the best fine clearance so far (f0 included): a ratchet that lets a path
        leave the band through the d12 metric's bumps but not go deeper first.
    D34 (same answers, less work): one FK for the rollout (`fk_rows` = rm.fk(rm.full_q(Q, finger)) when the caller
    has it: make_arm_check passes the rows its v8 arm points were built from), whose rows the d12 and the fine checks
    reuse; the ratchet runs in path order and stops at the first refused sample, because the arm check answers with
    the first refused sample and nothing after it can change that: the term's own d12 refusals (need, floor), its
    first ratchet refusal and, given `stop` (make_arm_check passes v8's first refused sample), v8's. A rollout
    without a refused sample has every relief sample fine-checked, as in D33; on a refused one, idx / fk hold the
    samples checked before its first refusal (and the refusing one when the ratchet refused it).
    Returns a SimpleNamespace(bad, ds, pk, need, relief, idx, fk): per-sample refusals (the d12 refusals on every
    sample, ratchet refusals up to the first refused sample), d12, pair index (into sg.pairs, -1 at the cap), need,
    relief mask, the fine-checked sample indices and their fine clearances."""
    R, Pw = rm.fk(rm.full_q(Q, finger)) if fk_rows is None else fk_rows   # D34: one FK per rollout
    ds, pk = sg.distance_many_fk(R, Pw, cap=P7.trace_cap_m)
    need = np.full(len(Q), P7.trace_need_m)
    need[-1] = P7.trace_end_m
    relief = np.zeros(len(Q), bool)
    if f0 is not None:                                   # start in (or near) the band
        out = np.flatnonzero(ds >= P7.trace_need_m)
        relief[: out[0] if len(out) else len(Q)] = True
        relief[-1] = False                               # the destination always needs trace_end_m
    bad = (ds < need) & ~relief
    idx, fk = [], []
    if relief.any():
        bad |= relief & (ds < min(P7.floor_m, d0 - P7.noise_m))          # D33: the floor inside the window
        first = np.flatnonzero(bad)                                       # D34: nothing after the first refusal counts
        end = min(int(first[0]) if len(first) else len(Q), len(Q) if stop is None else int(stop))
        best = f0
        for k in np.flatnonzero(relief[:end] & (ds[:end] < P7.trace_cap_m)):   # D33: every relief sample
            f = sg.fine_distance_fk(R[k], Pw[k], slack=P7.fine_slack_m, spacing=P7.fine_spacing_m,
                                    cap=self_escape.FINE_CAP, d12=ds[k]).d
            idx.append(int(k))
            fk.append(f)
            if f < best - P7.trace_dip_m:                # the ratchet: within trace_dip_m of the best so far
                bad[k] = True
                break
            best = max(best, f)
    return SimpleNamespace(bad=bad, ds=ds, pk=pk, need=need, relief=relief, idx=np.asarray(idx, dtype=np.intp),
                           fk=np.asarray(fk, dtype=float))


def _f7_count(stats, term, v8_bad, bad, ms):
    """v9 F7: book one arm call into make_arm_check's f7_stats (`refused` = the call's answer is the self term's, i.e.
    its first refused sample is refused by the self term alone; `last` = this call, which is the certified one when
    TRACE certifies: it returns on the first certificate whose arm check passes)."""
    stats["calls"] += 1
    stats["ms"] += ms
    stats["relieved"] += bool(term.relief.any())
    stats["refused"] += bool(bad.any()) and not bool(v8_bad[int(np.argmax(bad))])
    stats["last"] = {"ok": not bool(bad.any()), "min_d": float(term.ds.min()), "end_d": float(term.ds[-1]),
                     "relief_samples": int(term.relief.sum()), "fine_samples": int(len(term.idx)),
                     "fine_min": float(term.fk.min()) if len(term.fk) else None,
                     "fine_best": (float(max(stats["start_fine"], term.fk.max())) if len(term.fk) else None)}


def make_arm_check(h, margins, zone, finger=0.04, cfg=ARM):
    """TRACE's arm check: the controller rollout from the measured joints (reach, joint limits, continuity) plus
    exact whole-arm clearance (CP-5 arm samples, scene and table) against guard + tube(v_min) + perception."""
    cm, rm, ck = h.cm, h.rm, h.checker
    q0 = h.rb.q()[:7].copy()
    lim = rm.limits[:7]
    m_lim = cm.cfg["limit_margin"] + cfg["at_limit"]
    at_limit = cfg["at_limit"]
    f6 = config.on("limit_escape_v2")
    if f6:
        # F6: de-stacked joint margin, 10 mm rollout clip + 4 mrad certificate (v8: 20 + 10); the clip on a copy, so
        # the harness's controller model is untouched
        clip, at_limit = limit_escape.destacked_margins()
        cm = copy(cm)
        cm.lo, cm.hi = lim[:, 0] + clip, lim[:, 1] - clip
        m_lim = clip + at_limit
    retreat = np.minimum(q0 - lim[:, 0], lim[:, 1] - q0).min() < m_lim
    arm = rm.points.group == 0
    pr = ck.pr[arm]
    held = (ck.attached.oid,) if ck.attached is not None else ()
    tv = tube(margins, margins["v_min"])
    m_arm = margins["guard"]["arm"] + tv + margins["perception"]
    m_plane = margins["guard_plane"]["arm"] + tv
    f8 = config.on("zone_guard_align") and config.P_ZONE_GUARD_ALIGN.arm_end_floor_final_only
    if f8:
        # v9 F8.3 (PLAN step 2, DECISIONS D5, D21): the map box and the start's out-of-box arm depth, once per request
        box8 = (np.asarray(h.scene.lo, float), np.asarray(h.scene.hi, float)) \
            if getattr(h.scene, "lo", None) is not None and getattr(h.scene, "hi", None) is not None else None
        lim8 = f8_depth_limit(rm.points_world(rm.full_q(q0[None], finger), groups=[0])[0], box8,
                              config.P_ZONE_GUARD_ALIGN)
        stats8 = {"calls": 0, "relieved": 0, "v8_at_t": [], "out_of_map_kept": 0}
    f7 = config.on("self_collision_escape")
    if f7:
        # v9 F7 (PLAN step 1, F7_DESIGN 2.5): set up once per request, outside the closure, so f7_stats counts calls
        t7 = time.perf_counter()
        P7 = config.P_SELF_COLLISION_ESCAPE
        sg = self_escape.guard_of(h)
        q0f = self_escape.full_q(q0, finger)
        d0 = sg.distance(q0f, cap=P7.trace_cap_m).d
        f0 = sg.fine_distance(q0f, slack=P7.fine_slack_m, spacing=P7.fine_spacing_m,
                              cap=self_escape.FINE_CAP).d if d0 < P7.trace_need_m else None
        stats = {"calls": 0, "refused": 0, "relieved": 0, "start_d": float(d0), "start_fine": f0, "last": None,
                 "ms": 1e3 * (time.perf_counter() - t7)}

    def arm_check(R, p, s, q_ref):
        Q, ep, er = cm.rollout(q0, R, p, q_ref)
        if f7:
            # v9 F7 (DECISIONS D34): one FK of the rollout, shared by v8's arm points and the self term (same rows)
            fk9 = rm.fk(rm.full_q(Q, finger))
            W = rm.points_world(rm.full_q(Q, finger), groups=[0], fk=fk9)
        else:
            W = rm.points_world(rm.full_q(Q, finger), groups=[0])
        Cw = ck.point_clearance(W, held, unknown=False) - pr      # observed geometry: the hard check
        c = Cw.min(1)
        # unseen space is not refused: the arm crosses it slowly (it lowers the slack the retimer sets speed from)
        cu = (ck.point_clearance(W, held, unknown=True) - pr).min(1)
        cpl = (h.scene.plane_distance(W) - 0.5 * pr).min(1)          # CP-5's plane rule: sample spacing counts half
        unreach = (ep > cfg["err_p"]) | (er > cfg["err_r"])
        if retreat:
            raw_gap = np.minimum(Q - lim[:, 0], lim[:, 1] - Q)
            lim_min = raw_gap.min(1)
            near_start = np.linalg.norm(p - p[0], axis=1) < zone
            near_start[-1] = False  # even a path ending inside the start zone needs a safe destination
            need_lim = np.where(near_start, max(0.002, min(m_lim, float(lim_min[0]) - 0.001)), m_lim)
            if config.on("limit_escape"):
                # F5: TRACE may start from a joint pinned at its limit (q5 = +-2.8975): relieve the start-zone need
                need_lim = np.where(near_start, limit_escape.start_need(need_lim, float(lim_min[0]), m_lim), need_lim)
            at_lim = lim_min < need_lim
            gap = raw_gap - need_lim[:, None]
            if f6:
                # F6 monotonic retreat: the end may stay within m_lim when every joint that starts there gains
                # retreat_gain_rad and every other joint keeps m_lim (v8: m_lim for every joint at the end)
                need_end = limit_escape.retreat_end_need(raw_gap[0], m_lim, bool(np.linalg.norm(p[-1] - p[0]) < zone),
                                                         GUARD["joint_margin"])
                at_lim[-1] = bool((raw_gap[-1] < need_end).any())
                gap[-1] = raw_gap[-1] - need_end
        else:
            # Preserve the nominal certificate, including its reported margin and boundary arithmetic.
            gap = np.minimum(Q - cm.lo, cm.hi - Q)
            at_lim = gap.min(1) < at_limit
        jump = np.r_[False, np.abs(np.diff(Q, axis=0)).max(1) > cfg["dq_max"]]
        if f8:
            # v9 F8.3: the arm end floor on the destination only; close is a subset of v8's (kept for the annotation)
            close_v8, close, kept8 = _f8_arm_close(c, cpl, Cw, W, p, zone, m_arm, m_plane, margins,
                                                   h.scene.plane_distance, pr, box8, lim8)
            stats8["calls"] += 1
            stats8["out_of_map_kept"] += int(kept8.sum())
        else:
            close = ((c < _zone_need(m_arm, c, p, zone, end_floor=margins["guard"]["arm"]))
                     | (cpl < _zone_need(m_plane, cpl, p, zone, end_floor=margins["guard_plane"]["arm"])))
        bad = unreach | at_lim | jump | close
        if f7:
            # v9 F7: the self term after every v8 term (its clearance and slack stay v8's: no self term in them)
            t7 = time.perf_counter()
            f7_term = _f7_self_term(sg, P7, rm, Q, finger, f0, d0,
                                    stop=int(np.argmax(bad)) if bad.any() else None,   # D34: v8's first refusal
                                    fk_rows=fk9)                                       # D34: v8's FK rows
            v8_bad, bad = bad, bad | f7_term.bad
            _f7_count(stats, f7_term, v8_bad, bad, 1e3 * (time.perf_counter() - t7))
        slack = np.minimum(np.minimum(c, cu) - margins["guard"]["arm"] - margins["perception"],
                           cpl - margins["guard_plane"]["arm"])
        if not bad.any():
            if f8 and close_v8.any():
                # v9 F8.3: v8 would have refused this path (OK details are never shown to the agent)
                stats8["relieved"] += 1
                stats8["v8_at_t"].append(float(s[int(np.argmax(close_v8))]))
                return ArmResult(True, Q, None, None, float(min(c.min(), cpl.min())), slack,
                                 {"f8_end_floor": {"samples": int((close_v8 & ~close).sum()),
                                                   "v8_at_t": float(s[int(np.argmax(close_v8))])}})
            return ArmResult(True, Q, None, None, float(min(c.min(), cpl.min())), slack)
        i = int(np.argmax(bad))
        why = ("joint_limit" if at_lim[i] else "unreachable") if unreach[i] else \
            "joint_limit" if at_lim[i] else "discontinuous" if jump[i] else "arm_clearance" if close[i] else \
            "self_collision"                         # v9 F7's self term; with F7 off close[i] always holds here
        if why == "joint_limit":
            j = int(np.argmin(gap[i]))
            detail = {"joint": j + 1, "q": round(float(Q[i, j]), 3), "margin": round(float(gap[i, j]), 3)}
        elif why == "unreachable":
            detail = {"err_p": round(float(ep[i]), 4), "err_r": round(float(er[i]), 4)}
        elif why == "arm_clearance":
            k = int(np.argmin(Cw[i]))
            detail = {"at": np.round(W[i, k], 4).tolist(), "clearance": round(float(min(c[i], cpl[i])), 4),
                      "plane": bool(cpl[i] < c[i])}
        elif why == "self_collision":
            # v9 F7: the closest self pair (d12 metric), its distance, the need and whether the start relief applied
            detail = {"pair": sg.pair_name(int(f7_term.pk[i])), "d": round(float(f7_term.ds[i]), 4),
                      "need": round(float(f7_term.need[i]), 4), "relief": bool(f7_term.relief[i])}
        else:
            detail = {"jump": round(float(np.abs(np.diff(Q, axis=0)).max(1)[i - 1]), 3)}
        return ArmResult(False, Q, why, float(s[i]), float(min(c.min(), cpl.min())), slack, detail)
    if f7:
        arm_check.f7_stats = stats
    if f8:
        arm_check.f8_stats = stats8
    return arm_check


def _f7_ik_prefer(sg, P7, sols, ok, finger, R, p, q_seed, q0, n, reorders):
    """v9 F7 ik_prefer (PLAN step 1 and section 2, F7_DESIGN 2.5 with the corrected index): the JOINT_SLACK solutions
    `ok` (indices into sols, nearest first) in the stable order "self-clear end postures first", i.e.
    ok[argsort(self_d < trace_end_m, kind="stable")] with self_d = d12 (cap trace_end_m) of sols[ok], the request's
    finger opening. Only ok[0] is used, so the other solutions' distances are computed only when the nearest one ends
    in the zone; the answer equals the full stable reorder. When the chosen solution differs from v8's (ok[0]), one
    record is appended to `reorders` (archived as req.meta["f7_ik"]): the call (p, R, q_seed, the start q0,
    n_random), the candidates in v8's order with their self_d, and v8's and F7's choices with theirs. Robot model only."""
    cap = P7.trace_end_m
    d = [sg.distance(self_escape.full_q(sols[ok[0]], finger), cap=cap).d]
    if d[0] >= cap:
        return ok
    d += [sg.distance(self_escape.full_q(sols[j], finger), cap=cap).d for j in ok[1:]]
    order = ok[np.argsort(np.asarray(d) < cap, kind="stable")]
    if order[0] == ok[0]:                                # no self-clear solution: v8's choice stands
        return ok
    k = int(np.flatnonzero(ok == order[0])[0])
    reorders.append({
        "p": np.asarray(p, float).tolist(), "R": np.asarray(R, float).tolist(),
        "q_seed": None if q_seed is None else np.asarray(q_seed, float).tolist(),
        "q0": np.asarray(q0, float)[:7].tolist(), "n_random": int(n), "finger": float(finger), "cap_m": float(cap),
        "ok_index": [int(j) for j in ok], "ok_self_d": [float(x) for x in d],
        "v8_index": int(ok[0]), "chosen_index": int(order[0]),
        "q_v8": np.asarray(sols[ok[0]], float).tolist(), "q_chosen": np.asarray(sols[order[0]], float).tolist(),
        "self_d_v8": float(d[0]), "self_d_chosen": float(d[k])})
    return order


def make_ik_check(h, finger=0.04):
    """TRACE's ik_check for free ends: CP-5's multi-seed IK."""
    lim = h.rm.limits[:7]
    f7 = config.on("self_collision_escape") and config.P_SELF_COLLISION_ESCAPE.ik_prefer
    if f7:
        # v9 F7 ik_prefer: self-clear end postures first (stable); the reordered calls go to ik_check.f7_reorders
        P7, sg = config.P_SELF_COLLISION_ESCAPE, self_escape.guard_of(h)
        reorders, f7_stats = [], {"checked": 0, "ms": 0.0}

    def ik_check(R, p, q_seed=None):
        # few seeds first; more before an end is given up (a narrow IK query misses postures that exist). Among the
        # solutions, the nearest one that keeps every joint JOINT_SLACK from its limits (the next move starts there)
        q0 = h.rb.q()[:7] if q_seed is None else q_seed
        for n in (8, 32):
            sols = h.rm.solve_ik(R, p, q0, n_random=n, finger=finger)
            if len(sols):
                m = np.minimum(sols - lim[:, 0], lim[:, 1] - sols).min(1)
                ok = np.flatnonzero(m >= JOINT_SLACK)
                if len(ok):
                    if f7:
                        t7 = time.perf_counter()
                        ok = _f7_ik_prefer(sg, P7, sols, ok, finger, R, p, q_seed, q0, n, reorders)
                        f7_stats["checked"] += 1
                        f7_stats["ms"] += 1e3 * (time.perf_counter() - t7)
                    return True, sols[ok[0]]
                if n == 32:
                    return True, sols[int(np.argmax(m))]
        return False, None
    if f7:
        ik_check.f7_reorders, ik_check.f7_stats = reorders, f7_stats
    return ik_check
