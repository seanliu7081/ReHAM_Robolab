"""Contact detection and the per-step guard (DESIGN §3.6, §3.7).

ContactDetector: in free motion the measured hand follows the controller model's one-step prediction (the coupled
OSC loop of body.ControllerModel plus the velocity-product acceleration J'q') to within its noise; a contact stops
the hand, so the measured position falls behind the prediction along the predicted step. Measured on the dev scene:
free-motion residuals ~0.01 mm in guarded descents and below 0.5 mm in 0.3-0.4 m/s certified moves, while a blocked
hand falls short by most of its step (2-3 mm at 4-6 cm/s). One step past a low threshold, or two steps past the
noise floor, end a guarded move within a step or two of contact. The second signal is the wrist force (the force
the arm exerts on the hand) growing along the predicted step while the hand falls behind the prediction: a contact
does both within its first step (15-27 N and 0.2-0.5 mm in the dev-scene descents); leaving a jammed contact also
raises the force along the motion (20-30 N measured) but the hand keeps to the prediction (-0.03 mm).

StepGuard: on a certified path, robot and payload clearance on the snapshot's exact (observed) geometry against the
guard distances alone (the ladder's bottom rung), with the certificate's "do not get closer" zones, plus joint limits.
"""
from __future__ import annotations

from traceplan.support import support_distance
import numpy as np
from traceplan.contract import GROUPS

from . import limit_pin
from .geometry import rot_err

# e_min: residual floor (m), above the measured free-motion residuals (<= 0.38 mm) and far below a blocked step;
# strong: a single step past strong * threshold fires; win: free-motion steps the residual's mean and spread are taken
# over; e_push: how far behind the prediction the hand must be for the force signal to count (m)
DETECT = {"f_thr": 8.0, "e_min": 0.0022, "strong": 2.2, "hits": 3, "k_sigma": 4.5, "n_free": 4, "win": 8,
          "min_step": 3e-4, "h": 1e-3, "e_push": 8e-4}
GUARD = {"joint_margin": 0.01}


def f8_box(snap):
    """v9 F8 zone_guard_align (DECISIONS D21): the scene map box (lo, hi) of a snapshot (its grids' extent), or None."""
    origin, occ = getattr(snap, "origin", None), getattr(snap, "occ", None)
    if origin is None or occ is None:
        return None
    lo = np.asarray(origin, float)
    return lo, lo + float(snap.res) * np.asarray(np.shape(occ), float)


def f8_out_depth(pts, box):
    """v9 F8 (D21): Euclidean distance (m) of points (..., 3) outside the box (lo, hi); 0 inside."""
    lo, hi = box
    pts = np.asarray(pts, float)
    return np.linalg.norm(np.maximum(np.maximum(lo - pts, 0.0), np.maximum(pts - hi, 0.0)), axis=-1)


def f8_depth_limit(W0, box, align):
    """v9 F8 (D21, out_of_map): the out-of-box depth up to which an arm point gets F8.3's relaxed need. None: no limit
    ("as_designed"); 0.0: inside the box only ("in_map_only"); "no_deeper": the deepest out-of-box arm point at the
    request's start (W0: its arm points at req.start_q) + map_excursion_tol_m. -inf when no box is known: every arm
    point keeps v8's rule (the conservative reading)."""
    if align.out_of_map == "as_designed":
        return None
    if align.out_of_map not in ("no_deeper", "in_map_only"):
        raise ValueError(f"zone_guard_align: unknown out_of_map rule {align.out_of_map!r}")
    if box is None:
        return -np.inf
    if align.out_of_map == "in_map_only":
        return 0.0
    W0 = np.asarray(W0, float).reshape(-1, 3)
    return (float(f8_out_depth(W0, box).max()) if len(W0) else 0.0) + align.map_excursion_tol_m


class ContactDetector:
    def __init__(self, controller_model, f_thr=DETECT["f_thr"], e_min=DETECT["e_min"], cfg=DETECT):
        self.cm, self.f_thr, self.e_min, self.cfg = controller_model, f_thr, e_min, cfg
        self.reset()

    def reset(self):
        self.prev = None          # (A, R, p, v6, J'q', q7, qd7) measured after the previous step
        self.free = []            # residuals of the free-motion steps so far
        self.F_ref = None         # wrist force once the move is under way (absorbs a payload's weight coming on)
        self.hits = 0
        self.k = 0
        self.last = {}

    def update(self, q, qd, cmd, F, F0, q_cmd=None, tau_load=None, hold=None):
        """One control step: the command cmd = (R, p) (or joint target q_cmd) was held during it; joints (q, qd) and
        the wrist force F (world frame, arm on hand) were measured after it; F0 is the force at the start of the move.
        hold: v9 F9 (PE-12) joints (7,) the joint-PD prediction keeps at their previous reading (pinned-start joints at
        their stop); None for v8."""
        c, cm = self.cfg, self.cm
        q, qd = np.asarray(q, float), np.asarray(qd, float)[:7]
        A, J = cm.coupling(q)
        Rs, ps = cm.rm.site_pose(q[None])
        Jh = cm.rm.jacobian((q + c["h"] * np.r_[qd, 0.0, 0.0])[None])[0]
        state = (A, Rs[0], ps[0], J @ qd, (Jh - J) @ qd / c["h"], q[:7].copy(), qd.copy())
        if self.prev is None:
            self.prev = state
            return False
        (A0, R0, p0, v0, d0, q0_7, qd0_7), self.prev = self.prev, state
        self.k += 1
        if q_cmd is not None and hasattr(cm, "predict_joint_step"):
            q_pred, _ = cm.predict_joint_step(q0_7, qd0_7, np.asarray(q_cmd, float)[:7], tau_load)
            if hold is not None and hold.any():
                q_pred = np.where(hold, q0_7, q_pred)   # v9 F9: a pinned-start joint is expected to stay at its stop
            _, ps_pred = cm.rm.site_pose(cm.rm.full_q(q_pred[None, :]))
            p_pred = ps_pred[0]
        else:
            R_cmd, p_cmd = cmd
            sh = np.linalg.solve(A0, d0) / cm.kp
            e, _ = cm.predict(A0, np.r_[p0 - p_cmd, -rot_err(R_cmd, R0)] - sh, v0)
            p_pred = p_cmd + sh[:3] + e[:3]
        step = p_pred - p0
        n = np.linalg.norm(step)
        if self.k == c["n_free"]:
            self.F_ref = F
        if n <= c["min_step"]:
            self.hits = 0
            self.last = {"err": 0.0, "thr": 0.0, "mu": 0.0, "force": 0.0}
            return False
        u = step / n
        err = float((p_pred - ps[0]) @ u)
        free = self.free[-c["win"]:]
        mu, sd = (float(np.mean(free)), float(np.std(free))) if len(free) >= 2 else (0.0, 0.0)
        thr = max(self.e_min, c["k_sigma"] * sd)
        x = err - mu
        self.hits = self.hits + 1 if x > thr else 0
        if x <= thr:
            self.free.append(err)
        push = None if F is None else float((F - (F0 if self.F_ref is None else self.F_ref)) @ u)
        self.last = {"err": err, "thr": thr, "mu": mu, "force": push}
        return x > c["strong"] * thr or self.hits >= c["hits"] or (push is not None and push > self.f_thr and err > c["e_push"])

    def guard(self, reason, rule=None, hold_pinned=None):
        """A guard with CP-5's signature (robot, F, F0, k) -> reason | None.
        hold_pinned: v9 F9 (P0, pinned_rad): the pinned-start joints P0 (7,) still within pinned_rad of their limit at
        the previous reading are held in the prediction, and no free-motion load sample is committed while any is
        (F9_DESIGN 2.4, ContactDetector companion). None for v8."""
        self.reset()

        def g(robot, F, F0, k):
            why = rule(robot, F, F0, k) if rule is not None and F is not None else None
            if why:
                return why
            q_cmd = getattr(robot, "last_q_applied", getattr(robot, "last_q_cmd", None))
            hold = None
            if hold_pinned is not None and self.prev is not None:
                P0, pinned_rad = hold_pinned
                hold = np.asarray(P0, bool) & (limit_pin.margins(self.prev[5], self.cm.rm.limits) <= pinned_rad)
            hit = self.update(robot.q(), robot.joint_vel(), robot.last_goal, F, F0, q_cmd=q_cmd,
                              tau_load=getattr(robot, "last_tau_load", None), hold=hold)
            if hit:
                return reason
            if (self.k and self.hits == 0 and hasattr(robot, "accept_free_motion_step")
                    and not (hold is not None and hold.any())):
                robot.accept_free_motion_step()
            return None
        return g


class StepGuard:
    """Per-step guard of one certified execution (built from its request, snapshot and timed path)."""

    def __init__(self, h, snap, req, timed, ladder, zone, cfg=GUARD, contact=None, align=None, pin=None,
                 self_check=None):
        """contact: the entity whose clearance the certified end waived for the fingers (contract.contact_exempt).
        The fingers then get a second check without it, with its own end floors, as the certificate's zone-rule
        companions (traceplan.search.contact_companions): the fingers' overlap with the entity, which floors their
        check with everything near the end, no longer floors their distance to anything else.
        align: v9 F8 zone_guard_align parameters (config.P_ZONE_GUARD_ALIGN), None for v8. With them the guard is
        index-aware (run_timed passes check(q, k)) and a zone check's need follows the certified plan (F8_DESIGN 2.2).
        pin, self_check: v9 F9 limit_pin_escape parameters (config.P_LIMIT_PIN_ESCAPE) and the self-collision guard
        (with distance()), None for v8. With them a pinned-start joint gets the breakaway grace (F9_DESIGN 2.4)."""
        self.rm, self.exact, self.zone, self.cfg = h.rm, snap.exact, zone, cfg
        self.arm_exact = getattr(snap, "upstream_exact", self.exact)
        b = req.bodies
        self.c, self.r, self.g = b.centers, b.radii, b.groups
        self.names = [GROUPS[i] for i in np.unique(self.g)]
        self.contact = contact if "finger" in self.names else None
        self.base = {n: n for n in self.names}          # check name -> the group whose guard distances it uses
        if self.contact is not None:
            self.base[f"finger_except_{self.contact}"] = "finger"
        self.arm = self.rm.points.group == 0
        self.pr = h.checker.pr[self.arm]
        self.tz, self.table_xy = snap.table_z, snap.meta.get("table_xy")
        self.guard, self.plane = ladder["guard"], ladder["guard_plane"]
        self.ends = (timed.p[0], timed.p[-1])
        self.lim = self.rm.limits[:7]
        q_plan, q_init = timed.q[0][:7], h.rb.q()[:7]
        self.j0 = min(float(np.minimum(q - self.lim[:, 0], self.lim[:, 1] - q).min())
                      for q in (q_plan, q_init))
        # Endpoint clearances used for the certificate's local relaxations.
        self.at_ends = [self._clear(R, p, q) for R, p, q in ((timed.R[0], timed.p[0], timed.q[0]),
                                                            (timed.R[-1], timed.p[-1], timed.q[-1]))]
        self.align = align                          # v9 F8 (zone_guard_align) parameters; None: v8
        self.index_aware = align is not None        # run_timed passes the step index only to index-aware guards
        if align is not None:
            self._f8_init(snap, req, timed)
        self.pin = pin                              # v9 F9 (limit_pin_escape) parameters; None: v8
        if pin is not None:
            self._f9_init(h, req, timed, self_check)

    def _f8_init(self, snap, req, timed):
        """v9 F8 state (PLAN 1.4; F8_DESIGN 2.4 (1)): the timed path, the plan-clearance cache seeded with the ends, the
        buffered records (logged by tracemotion after the run) and their summary counters; D21's map box and arm depth
        limit (the request's start: req.start_q, else the plan's first sample)."""
        A = self.align
        self._timed, self._K = timed, len(timed.p)
        self._plan = {0: self.at_ends[0], self._K - 1: self.at_ends[1]}   # sample -> _clear() of the plan
        self.f8_events = []                     # relief / zone_stop records, logged by tracemotion._log_f8
        self.f8_stats = {"zone_steps": 0, "relieved_steps": 0, "bound_binds": 0, "min_margin_f8_m": None,
                         "min_margin_v8_m": None, "max_deficit_m": None, "out_of_map_kept": 0}
        self._f8_box, self._f8_lim = None, None
        if A.arm_end_floor_final_only:
            self._f8_box = f8_box(snap)
            q0 = getattr(req, "start_q", None)
            q0 = timed.q[0] if q0 is None else q0
            W0 = self.rm.points_world(self.rm.full_q(np.asarray(q0, float)[None, :7]), groups=[0])[0]
            self._f8_lim = f8_depth_limit(W0, self._f8_box, A)

    def _exact(self, x):
        """Observed geometry only: unseen space is crossed slowly with the contact detector on (DESIGN §3.4 as changed
        by CONTACT_STAGE_PLAN 4.2.4), so the guard must not stop a certified slow crossing at its border."""
        return self.exact(x, (), False)

    def _clear(self, R, p, q):
        """Group -> (scene clearance, table clearance) at one pose (spheres) and joint configuration (arm)."""
        x = p + self.c @ R.T
        cs = self._exact(x) - self.r
        zs = support_distance(x, self.tz, self.table_xy) - self.r
        out = {n: (cs[self.g == GROUPS.index(n)].min(), zs[self.g == GROUPS.index(n)].min()) for n in self.names}
        if self.contact is not None:            # the fingers without the waived entity (table: checked above)
            f = self.g == GROUPS.index("finger")
            out[f"finger_except_{self.contact}"] = ((self.exact(x[f], (self.contact,), False) - self.r[f]).min(),
                                                    np.inf)
        W = self.rm.points_world(self.rm.full_q(np.asarray(q, float)[None, :7]), groups=[0])[0]
        out["arm"] = ((self.arm_exact(W, (), False) - self.pr).min(), (support_distance(W, self.tz, self.table_xy) - 0.5 * self.pr).min())
        return out

    # ------------------------------------------------------------------ v9 F8 zone_guard_align (PLAN step 2)
    def _plan_clear(self, i):
        """F8: _clear() of the certified timed sample i (lazy; each zone sample costs one _clear)."""
        c = self._plan.get(i)
        if c is None:
            T = self._timed
            c = self._plan[i] = self._clear(T.R[i], T.p[i], T.q[i])
        return c

    def _f8_zc(self, n, j, near, k1, f83=True):
        """F8: the zone contract Zc of check (n, j) (F8_DESIGN 2.2) and its anchor clearance (the clearance of the zone
        end(s) Zc follows; both ends in the overlap). For the arm in the end zone Zc is v8's end floor (the guard),
        except (F8.3, f83) inside the start zone before the final sample."""
        g = self.base.get(n, n)
        base = (self.guard[g], self.plane[g])[j]
        zc, anchor = base, np.inf
        if near[0]:
            zc = min(zc, self.at_ends[0][n][j] - 0.001)
            anchor = self.at_ends[0][n][j]
        if near[1]:
            anchor = min(anchor, self.at_ends[1][n][j])
            if n == "arm" and (not f83 or not near[0] or k1 == self._K - 1):
                zc = base
            else:
                zc = min(zc, self.at_ends[1][n][j] - 0.001)
        return float(zc), float(anchor)

    def _f8_contract(self, zc, p_win, anchor):
        """F8: need = min(Zc, max(P - a, Zc - b)) (F8_DESIGN 2.2). Only with an explicit positive_anchor_floor_m (None,
        the default, disables it: DECISIONS D46): need >= min(Zc, floor) when the anchor clearance is > 0 (physics
        m8). Returns (need, bound, clamped); bound: P - a < Zc - b (the bound binds)."""
        A = self.align
        need = min(zc, max(p_win - A.tracking_allowance_m, zc - A.max_relax_m))
        bound = bool(p_win - A.tracking_allowance_m < zc - A.max_relax_m)
        clamped = False
        if A.positive_anchor_floor_m is not None and anchor > 0:
            floor = min(zc, A.positive_anchor_floor_m)
            if need < floor:
                need, clamped = floor, True
        return float(need), bound, clamped

    def _f8_arm_split(self, q, j):
        """F8 (D21): the measured arm points' clearances (check j: scene or table) split into the points that may take
        F8.3's need and those deeper outside the map than allowed: ((min, mask) shallow, (min, mask) deep)."""
        W = self.rm.points_world(self.rm.full_q(np.asarray(q, float)[None, :7]), groups=[0])[0]
        v = self.arm_exact(W, (), False) - self.pr if j == 0 else \
            support_distance(W, self.tz, self.table_xy) - 0.5 * self.pr
        if self._f8_box is None or not np.isfinite(self._f8_lim):
            deep = np.ones(len(W), bool)
        else:
            deep = f8_out_depth(W, self._f8_box) > self._f8_lim
        return (float(v[~deep].min()) if (~deep).any() else np.inf), (float(v[deep].min()) if deep.any() else np.inf)

    def _f8_check(self, n, j, val, need_v8, near, k, k1, zone, q):
        """F8 (F8_DESIGN 2.4 (3)): one in-zone check under the zone contract. Returns (stop dict or None, relieved)."""
        A = self.align
        name = n if j == 0 else "plane_" + n
        lo, hi = max(k1 - A.window, 0), min(k1 + A.window, self._K - 1)
        vals = [float(self._plan_clear(i)[n][j]) for i in range(lo, hi + 1)]
        i_min = int(np.argmin(vals))
        p_win = vals[i_min]
        zc, anchor = self._f8_zc(n, j, near, k1)
        if n == "arm" and not A.arm_end_floor_final_only:
            # F8.3 sub-toggle off (PLAN test 17): the arm keeps v8's need; the hand groups keep F8.1
            zc, need, bound, clamped = float(need_v8), float(need_v8), False, False
            cand = [(float(val), need, zc, bound, clamped)]
        else:
            need, bound, clamped = self._f8_contract(zc, p_win, anchor)
            cand = [(float(val), need, zc, bound, clamped)]
            if n == "arm" and self._f8_lim is not None and zc < self._f8_zc(n, j, near, k1, f83=False)[0]:
                # D21: where F8.3 lowers the arm's Zc, arm points deeper outside the map than the start (+ tol) keep
                # v8's need (PLAN test 20; the toggle-off rule of test 17 for those points)
                v_sh, v_dp = self._f8_arm_split(q, j)
                if np.isfinite(v_dp):
                    cand = [c for c in ((v_sh, need, zc, bound, clamped),
                                        (v_dp, float(need_v8), float(need_v8), False, False)) if np.isfinite(c[0])]
                    if need <= v_dp < need_v8:
                        self.f8_stats["out_of_map_kept"] += 1
        # the binding pair: a violated one with the largest deficit, else the pair holding the smallest clearance
        viol = [c for c in cand if c[0] < c[1]]
        val_r, need, zc, bound, clamped = min(viol, key=lambda c: c[0] - c[1]) if viol else min(cand, key=lambda c: c[0])
        st = self.f8_stats
        margin = min(c[0] - c[1] for c in cand)
        st["min_margin_f8_m"] = margin if st["min_margin_f8_m"] is None else min(st["min_margin_f8_m"], margin)
        m8 = float(val) - float(need_v8)
        st["min_margin_v8_m"] = m8 if st["min_margin_v8_m"] is None else min(st["min_margin_v8_m"], m8)
        dfc = p_win - float(val)
        st["max_deficit_m"] = dfc if st["max_deficit_m"] is None else max(st["max_deficit_m"], dfc)
        st["bound_binds"] += bound
        rec = {"k": int(k), "k1": int(k1), "check": name, "zone": zone, "need_v8": float(need_v8), "need": need,
               "zone_need": zc, "plan_clearance": p_win, "plan_index": lo + i_min, "bound": bound,
               "anchor_c": anchor, "anchor_clamped": clamped, "plan_ahead": lo + i_min == k1 + 1}
        if viol:
            out = {"group": name, "clearance": val_r, "need": need, "zone": zone, "need_v8": float(need_v8),
                   "plan_clearance": p_win, "allowance": A.tracking_allowance_m}
            self.f8_events.append({"kind": "zone_stop", **rec, "clearance": val_r,
                                   "allowance": A.tracking_allowance_m})
            return out, False
        if val < need_v8:
            self.f8_events.append({"kind": "relief", **rec, "clearance": float(val)})
            return None, True
        return None, False

    # ------------------------------------------------------------------ v9 F9 limit_pin_escape (PLAN step 3)
    def _f9_init(self, h, req, timed, self_check):
        """F9 PE-12 state (F9_DESIGN 2.4, PLAN O1): per-joint start margin m0, the pinned-start joints P0 (m0 below
        grace_start_margin_rad; a type-b start only if its plan does not close on the limit over the grace, O1), their
        floors min(m0, 0) - pin_slack_rad, the check counter n, and the start self distance d0 (when any P0)."""
        P = self.pin
        if not callable(getattr(self_check, "distance", None)):
            raise TypeError("limit_pin_escape needs DroidSelfCollisionCheck.distance")   # F9 Q15
        q_full0 = np.asarray(h.rb.q(), float)
        m0 = limit_pin.start_margins(np.asarray(timed.q[0], float)[:7], q_full0[:7], self.lim)
        self.f9_m0 = m0
        self.f9_P0 = (m0 < P.grace_start_margin_rad) & limit_pin.o1_eligible(P, m0, timed.q, self.lim)
        self.f9_floor = np.minimum(m0, 0.0) - P.pin_slack_rad
        self.f9_n, self.f9_free, self.f9_last = 0, ~self.f9_P0, None
        self.f9_self, self.f9_fingers0 = self_check, q_full0[7:9].copy()
        self.f9_d0 = float(self_check.distance(q_full0, cap=P.self_cap_m).d) if self.f9_P0.any() else None
        self.f9_h, self.f9_req = h, getattr(req, "request_id", None)

    def _f9_event(self, name, **fields):
        """F9 transit record, logged live from check() (step = rb.steps = first_step + n - 1), with request_id; through
        reham.switch_log (never raises)."""
        from .reham import switch_log
        switch_log(self.f9_h, name, request_id=self.f9_req, **fields)

    def _f9_joint(self, q_in, q, jneed, near):
        """F9 PE-12 (F9_DESIGN 2.4): v8's joint rule, except that during the first grace_steps checks inside the start
        zone a violating joint that is a pinned start and reads at or above its floor is relieved, unless the check's
        self distance fell into the band below the start's (self_band_m, self_tol_m). Returns the stop dict or None."""
        P = self.pin
        self.f9_n += 1                                   # == k + 1 of run_timed (one check per executed step)
        n, gaps = self.f9_n, limit_pin.margins(q, self.lim)
        self.f9_last = (q.copy(), gaps)
        for j in np.flatnonzero(self.f9_P0 & ~self.f9_free & (gaps > P.pinned_rad)):
            self.f9_free[j] = True
            self._f9_event("v9_f9_start_freed", decision="relieved", n=n, joint=int(j) + 1,
                           margin_rad=limit_pin.rad(gaps[j]), start_margin_rad=limit_pin.rad(self.f9_m0[j]),
                           v8_would_stop=bool(gaps.min() < jneed))
        v8_bad = gaps < jneed                            # v8's rule per joint, with v8's (global) need
        if not v8_bad.any():
            return None
        grace = bool(near[0]) and n <= P.grace_steps
        inside = self.f9_P0 & (gaps >= self.f9_floor)
        if grace and not (v8_bad & ~inside).any():       # every violating joint: a pinned start above its floor
            d = None
            if self.f9_d0 is not None:                   # the breakaway step must not worsen self-clearance into the band
                q9 = q_in if q_in.shape[-1] >= 9 else np.r_[q, self.f9_fingers0]
                d = float(self.f9_self.distance(q9, cap=P.self_cap_m).d)
                if d < P.self_band_m and d < self.f9_d0 - P.self_tol_m:
                    return self._f9_stop(n, gaps, jneed, v8_bad, "self_clearance", d)
            self._f9_event("v9_f9_start_relief", decision="allowed", n=n, joints=(np.flatnonzero(v8_bad) + 1).tolist(),
                           margin_rad=limit_pin.rad(gaps[v8_bad]), v8_need_rad=limit_pin.rad(jneed),
                           floor_rad=limit_pin.rad(self.f9_floor[v8_bad]),
                           start_margin_rad=limit_pin.rad(self.f9_m0[v8_bad]), self_distance_m=limit_pin.m5(d),
                           self_distance_start_m=limit_pin.m5(self.f9_d0), v8_would_stop=True)
            return None
        j = int(np.argmin(np.where(v8_bad, gaps, np.inf)))
        why = ("not_pinned_start" if not self.f9_P0[j] else "below_floor" if gaps[j] < self.f9_floor[j]
               else "outside_start_zone" if not near[0] else "grace_expired")
        return self._f9_stop(n, gaps, jneed, v8_bad, why, None)

    def _f9_stop(self, n, gaps, jneed, v8_bad, why, d):
        """v8's joint_limit dict (group, clearance, need) plus the binding joint; a pinned-start binding joint adds
        pinned_start, start_margin_rad, pin_reason, grace_steps and logs v9_f9_start_stop."""
        j = int(np.argmin(np.where(v8_bad, gaps, np.inf)))
        out = {"group": "joint_limit", "clearance": float(gaps.min() - jneed), "need": 0.0, "joint": j + 1}
        if self.f9_P0[j]:
            out.update(pinned_start=True, start_margin_rad=float(self.f9_m0[j]), pin_reason=why,
                       grace_steps=int(min(n - 1, self.pin.grace_steps)))
            self._f9_event("v9_f9_start_stop", decision="stopped", n=n, joint=j + 1, reason=why,
                           margin_rad=limit_pin.rad(gaps[j]), floor_rad=limit_pin.rad(self.f9_floor[j]),
                           v8_need_rad=limit_pin.rad(jneed), start_margin_rad=limit_pin.rad(self.f9_m0[j]),
                           self_distance_m=limit_pin.m5(d), self_distance_start_m=limit_pin.m5(self.f9_d0))
        return out

    def f9_feedback(self):
        """F9 agent fields when a run stops with a pinned-start joint still at its stop (any status != done)."""
        if self.pin is None or self.f9_last is None or not self.f9_P0.any():
            return {}
        q, gaps = self.f9_last
        held = self.f9_P0 & (gaps <= self.pin.pinned_rad)
        if not held.any():
            return {}
        j = int(np.argmin(np.where(held, gaps, np.inf)))
        upper = self.lim[j, 1] - q[j] < q[j] - self.lim[j, 0]
        return {"pin": f"joint {j + 1} pinned", "pinned_joint": j + 1, "pinned_limit": "upper" if upper else "lower",
                "pinned_margin_rad": round(float(gaps[j]), 5) + 0.0, "pin_escape": "still_pinned"}

    def check(self, q, k=None):
        """None when the measured configuration is clear, else {group, clearance, need} of the first violation.
        k: run_timed's loop index, passed only to an index-aware guard (v9 F8: in a zone the need follows the certified
        plan near k1 = min(k + 1, K - 1); a stop then also carries zone, need_v8, plan_clearance and allowance)."""
        q_in = q                                    # v9 F9: the full reading (fingers) for the self distance
        q = np.asarray(q, float)[:7]
        Rs, ps = self.rm.site_pose(self.rm.full_q(q[None]))
        near = [np.linalg.norm(ps[0] - e) < self.zone for e in self.ends]
        jgap = float(np.minimum(q - self.lim[:, 0], self.lim[:, 1] - q).min())
        jneed = self.cfg["joint_margin"]
        if near[0]:
            jneed = min(jneed, max(0.001, self.j0 - 0.001))
        if self.pin is not None:                    # v9 F9 PE-12: relief only where v8's rule fails (PLAN 1.4)
            bad = self._f9_joint(np.asarray(q_in, float), q, jneed, near)
            if bad is not None:
                return bad
        elif jgap < jneed:
            return {"group": "joint_limit", "clearance": float(jgap - jneed), "need": 0.0}
        cur = self._clear(Rs[0], ps[0], q)
        f8 = self.align is not None and k is not None and (near[0] or near[1])
        if f8:
            k1 = min(k + 1, self._K - 1)
            zone = "both" if near[0] and near[1] else "start" if near[0] else "end"
            self.f8_stats["zone_steps"] += 1
            relieved = False
        for n, (cs, zs) in cur.items():
            g = self.base.get(n, n)
            for val, need, j in ((cs, self.guard[g], 0), (zs, self.plane[g], 1)):
                if near[0]:
                    need = min(need, self.at_ends[0][n][j] - 0.001)
                if near[1]:
                    if n == "arm":
                        need = (self.guard[n], self.plane[n])[j]
                    else:
                        need = min(need, self.at_ends[1][n][j] - 0.001)
                if f8 and np.isfinite(val):
                    # v9 F8: the zone contract replaces v8's comparison (F8_DESIGN 2.4 (3)); need is v8's need here
                    out, rel = self._f8_check(n, j, val, need, near, k, k1, zone, q)
                    if out is not None:
                        return out
                    relieved = relieved or rel
                    continue
                if val < need:
                    return {"group": n if j == 0 else "plane_" + n, "clearance": float(val), "need": float(need)}
        if f8 and relieved:
            self.f8_stats["relieved_steps"] += 1
        return None
