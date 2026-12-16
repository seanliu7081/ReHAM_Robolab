"""Every contact-free segment through the TRACE contract (DESIGN §3.5-3.9).

TraceMotion builds one TraceRequest per segment from the measured state, the stage's terms (level table) and the
harness's safety terms, calls TRACE (imported lazily, so atrace works without it), and maps its four results to
the sequencer's reactions:
  certified       execute with the tracking tube, the per-step guard and the contact detector; a stop on a
                  certified path is a defect: logged, re-observe, re-request once;
  conflict        unseen space quoted: one look aimed where it binds, then (if it stays unseen) relax to slow guarded
                  motion; other quotes: relax what the plan allowed in advance (no model call), else
                  StageFailure("trace_conflict") so one REPAIR call carries the quote;
  not_certifiable look closer at the entity and re-request (at most 2 looks per move);
  no_path         None: the caller's ladder tries its next candidate (a search failure, not a fact); last_move["why"]
                  says why in typed form (end blocked by what, no arm posture, which joint, where the path binds);
  program_error   drop the offending language terms (reported at the next REPAIR) and re-request.
The straight line is tried first (mode "straight"); only when it fails is CP-5's planner path computed and added
as a seed for the full request (mode "v0" or "trace").
v9 T1 (trace_search): both requests carry meta["pose_search"] (TRACE's search by pose, one clock of
P_TRACE_SEARCH.budget_ms for the whole call), the full request skips the straight lines the straight request failed
on the same snapshot (meta["straight_failed"]), IK answers are reused between the two requests, and the planner
path is attached to every end whose posture is as close to its last configuration as the nearest one's.
v9 T2 (trace_margins): a flow that would give up, and whose refusal binds by less than tier 2 relaxes, runs once more
on the same snapshot at tier 2 (trace_margins.py: margins, payload cover, limits); the per-step guard stays live.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
from traceplan.contract import TraceRequest, contact_exempt

from . import config, trace_margins
from .body import hand_spheres, make_arm_check, make_ik_check, payload_spheres
from .exceptions import EpisodeStopped, StageFailure
from .guard import StepGuard
from .levels import KNOWN_SPACE, LADDER, LIMITS, LIMITS_HOLDING, ZONE, can_relax, compile_terms, relax, safety_terms
from .motion import densify
from .perception import OCC, UNKNOWN, mask_points
from .self_clearance import trace_limits
from .droid_sim import WRIST_CAMERA
from .snapshot import build_snapshot, entity_of
from .tactile import MeasuredRobotSweep

TRACE = {"max_looks": 2, "q_tol": 0.02, "seed_budget_s": 2.0, "carve_step": 0.15}

# T1 infra (P1/P2 Stage 0): one dummy TRACE search per process and device before the first real request
WARMUP = {"scene": "S2", "budget_ms": 5000.0}
_warmed = set()


def warm_trace(device, log=None, svc_cfg=None):
    """One dummy TRACE search on an analytic scene, once per process and device. traceplan.synthetic's S2 puts a box
    across the straight line, so the straight line fails, then the search, the dense check and the certificate run.
    The first search of a fresh process pays the GPU's one-time costs: CUDA context, lazy kernel loading, allocator
    growth. Live that is about 7 s (analysis/reham_search_budget_20261210/step1/NOTES.md), and T1's one clock per call
    would otherwise take it from the episode's first real request. The dummy search is policy-blind: an analytic scene,
    a trivial arm check, no harness state, no log_dir (nothing reaches trace/ or the replay files). Every TRACE request
    re-seeds numpy and torch (service._Plan), so later requests draw the same numbers. Returns the record it logged as
    `trace_warmup`, or None when this device is already warm. Never raises: a failed warmup is logged and skipped."""
    key = str(device)
    if key in _warmed:
        return None
    _warmed.add(key)
    t = time.perf_counter()
    try:
        from traceplan import synthetic
        from traceplan.service import TraceService
        sc = synthetic.standard_scenes()[WARMUP["scene"]]
        P = config.P_TRACE_SEARCH
        req = synthetic.make_request(sc, request_id="warmup", seed=0, budget_ms=WARMUP["budget_ms"], mode="trace",
                                     meta={"pose_search": {"seeds": P.seeds, "posture_retry": P.posture_retry,
                                                           "start_slack": P.start_slack}})
        resp = TraceService({**(svc_cfg or {}), "device": key}).plan(req, sc["snap"], synthetic.trivial_arm_check)
        rec = {"device": key, "result": resp.result, "stage": resp.stats.get("stage")}
    except Exception as exc:  # noqa: BLE001 -- the warmup is an optimisation; the episode must not depend on it
        rec = {"device": key, "result": "error", "error": repr(exc)[:300]}
    rec["ms"] = round(1e3 * (time.perf_counter() - t), 1)
    if log is not None:
        log("trace_warmup", **rec)
    return rec


def maybe_warm_trace(device, log=None):
    """warm_trace behind trace_search (T1): baseline and execution keep their behaviour byte-identical (no warmup)."""
    if not config.on("trace_search"):
        return None
    return warm_trace(device, log)


def _robot_steps(h):
    """Control steps the executor's robot has taken (run_timed counts the same), or None for a robot without a count."""
    robot = getattr(getattr(h, "ex", None), "robot", None)
    if robot is None:
        robot = getattr(h, "rb", None)
    steps = getattr(robot, "steps", None)
    return None if steps is None else int(steps)


def _stage_index(term_id):
    return int(term_id.split("_")[0][4:])          # lang<i>_<prim>_<of>: index of the stage term it came from


class TraceMotion:
    def __init__(self, h, mode="trace", device="cuda:0", budget_ms=2000.0, log_dir=None, cfg=TRACE):
        self.h, self.mode, self.budget_ms, self.cfg = h, mode, float(budget_ms), cfg
        self.svc_cfg, self.log_dir = {"device": device}, log_dir
        self._svc = None
        self.n = 0                     # per-episode request counter, also the request's seed
        self.depth = 0                 # > 0 while a look reaction moves the arm: no nested looks
        self.true_scene_hook = None    # evaluator side (--true-scene): called with the request id only
        self.counts = {"results": Counter(), "reactions": Counter(), "stops": Counter(), "executions": 0}
        self.wall_ms, self.fast = [], 0
        self._hands = {}
        self._last_touch = None
        self._robot_sweep = None
        self._ik_cache = None          # v9 T1: IK answers of one snapshot and robot state (one pass of move's loop)

    @property
    def svc(self):
        if self._svc is None:
            from traceplan.service import TraceService
            self._svc = TraceService(self.svc_cfg, log_dir=self.log_dir)
        return self._svc

    # ------------------------------------------------------------------------------------------- one segment
    def _snapshot(self, tag):
        snap = build_snapshot(self.h)
        if tag == "ucs_r1_standoff":
            return self.h._r1_entry_region.snapshot(self.h, snap)
        return snap

    def move(self, ends, tag, grip=None, finger=0.04, entity=None, approach=None, seed_goal=None, goal_near=False,
             retreat=False, keep_ends=None):
        """One segment to the first reachable end candidate. Returns the ExecResult of the executed certified path
        (done, dropped, or how it stopped after the one re-request), or None when nothing was certified. A retreat
        never looks or calls the model: anything but a certificate returns None (the caller's move_line).
        keep_ends: how many end candidates TRACE keeps after its end test (default its own G); self.last_end is the
        end the executed path went to.
        v9 T2: where the move would give up, a strict near-miss (trace_margins.near_miss) runs the flow once more on
        the same snapshot at tier 2 (one retry per move); its certificate goes through the same validity check and
        execution as any other."""
        from .exceptions import StageFailure
        h = self.h
        looks, slow, retried, seeded, looked_unseen = 0, False, False, False, False
        t2_left, t2_cert = config.on("trace_margins"), None
        self.last_end = self.last_standoff = None
        while True:
            if t2_cert is None:
                h.carve_robot()
                snap = self._snapshot(tag)
                self._ik_cache = {} if config.on("trace_search") else None
                req, resp, seeded = self._flow(snap, ends, tag, finger, entity, approach, slow, keep_ends, seeded,
                                               seed_goal, goal_near)
            else:
                (req, resp), t2_cert = t2_cert, None    # v9 T2: the retry of the last pass certified on its snapshot
            r = resp.result
            if r == "certified":
                if not self.valid(req, resp, snap):
                    self.react(req, "void_certificate")
                    continue
                self.last_end = req.ends[resp.end_index] if resp.end_index is not None and req.ends else None
                self.last_standoff = getattr(resp, "standoff", None)  # certified standoff of last_end (v9 F3 relay)
                res = self.execute(req, resp, snap, grip, finger)
                if res.status in ("done", "dropped") or retried:
                    return res
                self.react(req, "reobserve_rerequest", status=res.status)
                h.reobserve()
                retried, seeded = True, self.clear_seeds(ends)
                continue
            if r == "conflict":
                terms = {t.id: t for t in req.terms}
                if resp.quote and all(can_relax(q, terms[q["term"]]) for q in resp.quote):
                    unseen = [q for q in resp.quote if terms[q["term"]].level in KNOWN_SPACE and q.get("at")]
                    if unseen and not looked_unseen and not retreat and self.depth == 0:
                        # unseen space binds: look at it first (it may well be free); only what stays unseen is then
                        # crossed slowly with the contact detector on
                        looked_unseen = True
                        if self.look_unseen(unseen[0]["at"], approach):
                            seeded = self.clear_seeds(ends)
                            self.react(req, "look_unseen", at=unseen[0]["at"])
                            continue
                    slow |= self.relax(resp.quote, terms)
                    self.react(req, "relax", quote=resp.quote)
                    continue
                if not retreat:
                    self.react(req, "repair", quote=resp.quote)
                    raise StageFailure("trace_conflict", quote=resp.quote, segment=tag,
                                       terms=[{k: q.get(k) for k in ("term", "prim", "level", "relax_to")}
                                              for q in resp.quote])
            if r == "not_certifiable" and not retreat and looks < self.cfg["max_looks"] and self.look(snap, resp.look_at):
                looks += 1
                seeded = self.clear_seeds(ends)            # the arm moved and the map changed: seeds are stale
                self.react(req, "look", look_at=resp.look_at)
                continue
            if r == "program_error":
                self.drop(req, resp.findings)
                self.react(req, "drop_terms", findings=resp.findings)
                continue
            why = self.why(resp)
            if not retreat and self.depth == 0 and why.get("kind") == "path_blocked" and \
                    why.get("thing") == "unobserved space" and (not looked_unseen or not slow):
                # the search ended blocked by unseen space only (no formal conflict, e.g. its budget ran out): look at
                # it first; what stays unseen is then crossed slowly (CONTACT_STAGE_PLAN 4.2.4, user decision D2)
                if not looked_unseen and why.get("at") is not None:
                    looked_unseen = True
                    if self.look_unseen(why["at"], approach):
                        seeded = self.clear_seeds(ends)
                        self.react(req, "look_unseen", at=why["at"])
                        continue
                looked_unseen, slow = True, True
                self.react(req, "relax", why=why)
                continue
            if t2_left and not retreat and self.depth == 0 and trace_margins.near_miss(why):
                # v9 T2: the flow missed by less than tier 2 relaxes: once more at tier 2, on the same snapshot
                t2_left = False
                req2, resp2, seeded = self._flow(snap, ends, tag, finger, entity, approach, slow, keep_ends, seeded,
                                                 seed_goal, goal_near, tier=2)
                self.react(req2, "t2_retry", after=req.request_id, why=why, result=resp2.result,
                           why_t2=None if resp2.result == "certified" else self.why(resp2))
                if resp2.result == "certified":
                    t2_cert = (req2, resp2)
                    continue
            self.react(req, "fallback" if retreat else "next_candidate", result=r, why=why)
            h.last_move = {"tag": tag, "status": "no_path", "planner": "trace", "result": r,
                           "request": req.request_id, "why": why}
            return None

    def _flow(self, snap, ends, tag, finger, entity, approach, slow, keep_ends, seeded, seed_goal, goal_near, tier=1):
        """The planned flow on one snapshot: the straight request; unless it certifies or no end survived its own
        check, the planner seeds (once per move) and the full request. tier 2: v9 T2's margins, payload cover and
        limits. Returns (request, response, seeded)."""
        kw = {"tier": tier} if tier != 1 else {}        # tier 1: the calls of v8 and T1 as they were
        req = self.request(snap, ends, tag, finger, entity, approach, slow, "straight", keep_ends, **kw)
        resp = self.plan(req, snap, finger)
        r = resp.result
        # no end survived its own check (lateral window, clearance, IK): seeds and search cannot change that
        terminal = (r == "not_certifiable" and resp.look_at.get("axis") == "lateral") or \
            resp.stats.get("stage") == "terminal"
        if r in ("conflict", "no_path", "not_certifiable") and not terminal:
            if not seeded:
                self.add_seeds(ends, finger, seed_goal, goal_near)
                seeded = True
            skip = {"straight_failed": list(resp.stats.get("straight_failed") or [])} \
                if config.on("trace_search") else None
            req = self.request(snap, ends, tag, finger, entity, approach, slow, self.mode, keep_ends, skip, **kw)
            resp = self.plan(req, snap, finger)
        return req, resp, seeded

    def why(self, resp):
        """Typed reason of a refusal, in the terms the sequencer and System 1 can act on: which body, what it meets
        (named object, unsegmented surface, unobserved space, table) and by how much; or which joint of the arm."""
        h, st = self.h, resp.stats or {}
        name = lambda at: (h.nearest_obstacle(np.asarray(at, float)[None]) or {}).get("object") if at is not None \
            else None
        if st.get("stage") == "terminal":
            d = (st.get("ends_dropped") or [{}])[0]
            if d.get("why") == "no_posture":
                return {"kind": "no_arm_posture", "where": "at the end pose", "n_ends": len(st.get("ends_dropped"))}
            return {"kind": "end_blocked", "body": d.get("group"), "thing": name(d.get("at")),
                    "overlap_mm": round(-1e3 * float(d.get("clearance", 0.0)), 1),
                    "n_ends": len(st.get("ends_dropped") or [])}
        arm = st.get("arm")
        rows = [r for r in (resp.report or []) if r.get("role") != "prefer" and r.get("max_violation", 0) > 1.0]
        if rows:
            r = max(rows, key=lambda r: r["max_violation"])
            unseen = r.get("level") in KNOWN_SPACE
            out = {"kind": "path_blocked", "term": r["term"], "at_t": round(float(r.get("at_t", 0.0)), 2),
                   "short_mm": round(1e3 * (float(r.get("r_max", 0.0)) - float(r.get("sigma", 0.0))), 1),
                   "thing": "unobserved space" if unseen else name(r.get("at")), "at": r.get("at")}
            if arm:
                out["arm"] = {k: arm.get(k) for k in ("reason", "at_t", "detail")}
            return out
        if arm:
            return {"kind": "arm", "reason": arm.get("reason"), "at_t": arm.get("at_t"), "detail": arm.get("detail")}
        return {"kind": "no_path", "stage": st.get("stage"), "budget_exhausted": st.get("budget_exhausted")}

    def look_unseen(self, at, approach=None):
        """One look aimed at unseen space where a request binds (from above, else along the approach); True when the
        map was refreshed. Never nested inside another look."""
        h = self.h
        self.depth += 1
        try:
            fr = h.look_at_point(np.asarray(at, float), approach)
        finally:
            self.depth -= 1
        h.log("look_unseen", at=np.asarray(at, float), ok=fr is not None)
        if fr is None:
            return False
        h.rebuild_map(h.frames[-8:])
        return True

    def request(self, snap, ends, tag, finger, entity, approach, slow, mode, keep_ends=None, extra_meta=None, tier=1):
        """tier 2 (v9 T2): trace_margins' ladder (safety terms, the arm check in plan(), the retimed tube), payload
        cover and limits; meta["tier"] = 2."""
        h = self.h
        self.n += 1
        t2 = tier == 2
        margins = trace_margins.ladder() if t2 else LADDER
        holding = entity_of(h, h.held) if h.held is not None else None
        phase = "carry" if holding is not None else "move"
        st = h.cur_stage
        terms = compile_terms((st.get("terms") or []) if st else [], h, phase, holding, approach, entity)
        terms += [relax(t) if slow and t.level == "strict" else t for t in safety_terms(h, phase, margins, ZONE, holding)]
        key = round(float(finger), 4)
        if key not in self._hands:
            self._hands[key] = hand_spheres(h.rm, finger)
        if t2 and holding is not None:
            bodies = self._hands[key] + payload_spheres(h.checker.attached, trace_margins.body())
        else:
            bodies = self._hands[key] + payload_spheres(h.checker.attached) if holding is not None else self._hands[key]
        Rs, ps = h.rb.eef_pose()
        budget, meta = self.budget_ms, {"tag": tag, "stage": st["id"] if st else None, "phase": phase,
                                        **({"keep_ends": int(keep_ends)} if keep_ends else {})}
        if config.on("trace_search"):
            P = config.P_TRACE_SEARCH
            budget = P.budget_ms
            meta["pose_search"] = {"seeds": P.seeds, "posture_retry": P.posture_retry, "start_slack": P.start_slack}
        if config.on("zone_guard_align"):
            meta["look_exclude_held"] = True        # v9 F8 PE-14: TRACE's look_rule skips the held entity
        meta.update(extra_meta or {})
        if t2:
            meta["tier"] = 2
        limits = trace_margins.limits() if t2 else LIMITS_HOLDING if holding is not None else LIMITS
        return TraceRequest(f"{self.n:04d}_{tag}", snap.version, self.n, budget, Rs, ps, h.rb.q()[:7].copy(),
                            float(finger), holding, ends, terms, bodies, margins, trace_limits(limits), mode=mode,
                            zone=ZONE, meta=meta)

    def plan(self, req, snap, finger):
        h = self.h
        h.log("trace_request", id=req.request_id, tag=req.meta["tag"], n_ends=len(req.ends), mode=req.mode,
              scene_version=req.scene_version, n_terms=len(req.terms),
              **({"tier": 2} if req.meta.get("tier") == 2 else {}))
        # v9 T2: a tier-2 request's arm check uses its own ladder (tier 1's is LADDER)
        margins = req.margins if config.on("trace_margins") else LADDER
        arm, ik = make_arm_check(h, margins, ZONE, finger), make_ik_check(h, finger)
        calls = req.meta.setdefault("callbacks", [])    # the harness's answers, logged with the request for replay
        if config.on("self_collision_escape"):
            # v9 F7: the IK calls whose answer ik_prefer changed (filled while TRACE plans, so its req archive has them)
            req.meta["f7_ik"] = getattr(ik, "f7_reorders", [])

        def arm_rec(R, p, s, q_ref):
            out = arm(R, p, s, q_ref)
            calls.append(("arm", np.asarray(p, np.float32), out))
            return out

        cache = self._ik_cache

        def ik_rec(R, p, q_seed=None):
            key = None
            if cache is not None:          # v9 T1: the same snapshot and robot state answer the same
                key = tuple(None if a is None else (np.round(np.asarray(a, float), 6) + 0.0).tobytes()
                            for a in (R, p, q_seed)) + (round(float(finger), 4),)
            if key is not None and key in cache:
                ok, q = cache[key]
                out = (ok, None if q is None else np.array(q, float))
            else:
                out = ik(R, p, q_seed)
                if key is not None:
                    cache[key] = (out[0], None if out[1] is None else np.array(out[1], float))
            calls.append(("ik", np.asarray(p, float), out))
            return out
        t = time.time()
        resp = self.svc.plan(req, snap, arm_rec, ik_rec)
        ms = 1e3 * (time.time() - t)
        h._tick("plan", t)
        st = resp.stats
        self.counts["results"][resp.result] += 1
        self.wall_ms.append(ms)
        self.fast += resp.result == "certified" and st.get("stage") == "fast_path"
        h.log("trace_result", id=req.request_id, result=resp.result, stage=st.get("stage"), solve_ms=st.get("solve_ms"),
              wall_ms=round(ms, 1), tube_mm=(resp.valid_while or {}).get("tube_mm"), standoff=resp.standoff,
              end_index=resp.end_index, quote=resp.quote, look_at=resp.look_at, findings=resp.findings,
              closed_by_contact=st.get("closed_by_contact"), ends_dropped=st.get("ends_dropped") or None,
              arm=st.get("arm"), end_unseen=st.get("end_unseen"))
        if config.on("self_collision_escape"):
            from .reham import switch_safe              # lazy: reham imports this module (DECISIONS, test-rig notes)
            switch_safe(h, self._f7_trace_log, req, resp, snap, arm, ik)
        if config.on("zone_guard_align"):
            from .reham import switch_safe
            switch_safe(h, self._f8_plan_log, req, resp, arm)
        if self.true_scene_hook is not None:
            self.true_scene_hook(req.request_id)
        return resp

    def _f7_trace_log(self, req, resp, snap, arm, ik):
        """v9 F7 self_collision_escape (PLAN step 1 events; F7_DESIGN 2.5, 2.7), after the trace_result log:
        - v9_f7_trace when the request's arm checks refused a path by the self term, used the start relief, started
          with d12 < zone_m, had an IK answer reordered (req.meta["f7_ik"]), or was rerouted. `rerouted`: certified
          while F7 changed the outcome, by refusals or IK reorders in this request or in an earlier request on the same
          snapshot (`prior_changed`: e.g. the straight request F7 refused before this full request, or tier 1 before
          tier 2), so its exec_timed joins F7's changed set. decision: escalated if rerouted, stopped if refused and
          uncertified, else info. certified_min_d / certified_end_d: d12 of the certified rollout (capped at
          trace_cap_m), from the request's last arm call (TRACE returns on the first certificate). f7_s: the
          F7 self-term time of the request (s, SI per PLAN 1.7; timing-dependent, dropped by byte comparisons).
        - v9_f7_relieved (kind trace_start) when the request certified on a rollout that used the start relief
          (v8_would_stop false: v8's arm check has no self term).
        Robot model and the request's own answers only (no simulator state)."""
        from .reham import _m5, switch_log
        st = getattr(arm, "f7_stats", None)
        if st is None:
            return
        h, P7 = self.h, config.P_SELF_COLLISION_ESCAPE
        n_ik = len(req.meta.get("f7_ik") or ())
        seen = getattr(self, "_f7_pass", None)
        if seen is None or seen["snap"] is not snap:     # a new pass of move() plans on a new snapshot
            seen = self._f7_pass = {"snap": snap, "changed": 0}
        prior = seen["changed"]
        seen["changed"] += st["refused"] + n_ik
        certified = resp.result == "certified"
        last = st["last"] if certified and st["last"] is not None and st["last"]["ok"] else None
        rerouted = bool(certified and (st["refused"] or n_ik or prior))
        ms = st["ms"] + (getattr(ik, "f7_stats", None) or {}).get("ms", 0.0)
        if st["refused"] or st["relieved"] or st["start_d"] < P7.zone_m or n_ik or rerouted:
            decision = "escalated" if rerouted else "stopped" if st["refused"] and not certified else "info"
            switch_log(h, "v9_f7_trace", decision=decision, id=req.request_id, request_id=req.request_id,
                       mode=req.mode, result=resp.result, start_d=_m5(st["start_d"]),
                       start_fine=_m5(st["start_fine"]), calls=st["calls"], refused=st["refused"],
                       relieved=st["relieved"], ik_reordered=n_ik, prior_changed=prior, rerouted=rerouted,
                       certified_min_d=_m5(last["min_d"]) if last else None,
                       certified_end_d=_m5(last["end_d"]) if last else None, f7_s=round(1e-3 * ms, 4))
        if last is not None and last["relief_samples"]:
            switch_log(h, "v9_f7_relieved", decision="relieved", kind="trace_start", id=req.request_id,
                       request_id=req.request_id, v8_would_stop=False, start_d=_m5(st["start_d"]),
                       f_now=_m5(st["start_fine"]), fine_min=_m5(last["fine_min"]),
                       fine_best=_m5(last["fine_best"]), relief_samples=last["relief_samples"],
                       fine_samples=last["fine_samples"], relief_rad=None, relief_scale=None, cap_scale=None,
                       dropped_by=None, null_norm=None, expected_gain=None, clear_relieved=None,
                       clear_unrelieved=None)

    # ------------------------------------------------------------------------------------------ execution
    def valid(self, req, resp, snap):
        """Certificate validity (DESIGN §3.7): the same held entity, start q within q_tol, and the same snapshot
        version, or no occupancy / unknown change inside the swept tube."""
        h = self.h
        vw = resp.valid_while
        holding = entity_of(h, h.held) if h.held is not None else None
        if vw["holding"] != holding or np.abs(np.asarray(vw["start_q"]) - h.rb.q()[:7]).max() > self.cfg["q_tol"]:
            return False
        now = self._snapshot(req.meta["tag"])
        if vw["scene_version"] == now.version:
            return True
        from traceplan.scene import changed_inside
        T, b = resp.timed, req.bodies
        X = (T.p[:, None, :] + np.einsum("kij,sj->ksi", T.R, b.centers)).reshape(-1, 3)
        return not changed_inside(snap, now, X, float(T.tube.max() + b.radii.max()))

    def execute(self, req, resp, snap, grip, finger):
        h = self.h
        T, tag = resp.timed, req.meta["tag"]
        kw = {"align": config.P_ZONE_GUARD_ALIGN} if config.on("zone_guard_align") else {}
        pin = config.P_LIMIT_PIN_ESCAPE if config.on("limit_pin_escape") else None
        if pin is not None:
            from .self_escape import guard_of       # v9 F9 (PLAN 1.6): PE-12 grace with its self band
            kw.update(pin=pin, self_check=guard_of(h))
        guard = StepGuard(h, snap, req, T, LADDER, ZONE, contact=self._contact_entity(req, resp, snap), **kw)
        h._rec("on_plan", T.q, finger, tag, "trace")
        t = time.time()
        first = _robot_steps(h) + 1 if config.version() == "v9" and _robot_steps(h) is not None else None
        try:
            res = h.ex.run_timed(T, cm=h.cm, grip=grip, finger=finger, guard=guard,
                                 detector=(h.detector.guard("contact") if pin is None else
                                           h.detector.guard("contact", hold_pinned=(guard.f9_P0, pin.pinned_rad))),
                                 drop_check=h._drop_check if h.held is not None else None)
        except (StageFailure, EpisodeStopped) as exc:
            if first is not None:
                self._log_unreturned(req, first, exc)
            if getattr(guard, "align", None) is not None:
                from .reham import switch_safe          # v9 F8: the buffered records, after exec_timed
                switch_safe(h, self._log_f8, req, guard, first,
                            "episode_end" if isinstance(exc, EpisodeStopped) else exc.reason)
            raise
        h._tick("execute", t)
        self.counts["executions"] += 1
        h.last_move = {"tag": tag, "status": res.status, "planner": f"trace:{resp.stats.get('stage')}",
                       "request": req.request_id}
        patch = None
        signal = h.detector.last or {}
        if res.status == "contact" or (res.status == "tube_exit" and signal.get("err", 0.) > signal.get("thr", np.inf)):
            observation, patch = self._contact_front(T, res.info, finger, res.measured_q)
            observation.update(contact_detector=dict(signal), force_n=np.round(res.info.get("force", []), 1).tolist())
            res.info.update(observation)
            h.last_move.update(observation)
        if pin is not None and res.status != "done":
            res.info.update(guard.f9_feedback())    # v9 F9 (PLAN 1.6): before exec_timed, so the log and agent see it
        h.log("exec_timed", request_id=req.request_id, status=res.status, steps=res.steps,
              first_step=res.info["first_step"], last_step=res.info["last_step"], info=res.info)
        if getattr(guard, "align", None) is not None:
            from .reham import switch_safe              # v9 F8: the buffered records, after exec_timed
            switch_safe(h, self._log_f8, req, guard, res.info["first_step"], res.status)
        if res.status not in ("done", "dropped"):
            self.defect(req, resp, res)            # before carving: the map version tells whether the scene moved
        if res.status == "done":
            n = len(T.q)
            h.carve_robot(densify(T.q[np.unique(np.r_[np.arange(0, n, 5), n - 1])], self.cfg["carve_step"]))
        else:
            h.carve_robot()                        # stopped part-way: the rest of the path was never occupied
        if patch is not None:
            h.scene.add_surface(patch)
            h._forget_free(patch)
            h.scene.finalize()
            self._last_touch = np.asarray(res.info["approx_contact_xyz_m"])
            h.log("contact_marked", request_id=req.request_id, at=res.info["approx_contact_xyz_m"],
                  body=res.info["contact_body"], source=res.info["contact_localization"], points=len(patch))
        h._rec("on_map", "move:" + tag)
        return res

    def _log_f8(self, req, guard, first, status):
        """v9 F8 zone_guard_align (PLAN step 2 events, 1.7): StepGuard's buffered records of one certified execution,
        logged after its exec_timed (also when run_timed raised): v9_f8_relief (decision relieved, v8_would_stop true)
        and v9_f8_zone_stop (stopped) per record, joined by at_step = first_step + k (the harness step whose measured
        state was checked: HDF5 row at_step - 1), then v9_f8_zone_summary (info) when the execution had an in-zone
        step. m rounded to 1e-5. Robot model, the certified plan and the snapshot's observed geometry only."""
        from .reham import _m5, switch_log
        h = self.h
        while guard.f8_events:
            r = guard.f8_events.pop(0)
            kind = r["kind"]
            fields = {"request_id": req.request_id, "first_step": first,
                      "at_step": None if first is None else first + r["k"], "k": r["k"], "k1": r["k1"],
                      "check": r["check"], "zone": r["zone"], "clearance": _m5(r["clearance"]),
                      "need_v8": _m5(r["need_v8"]), "need": _m5(r["need"]), "zone_need": _m5(r["zone_need"]),
                      "plan_clearance": _m5(r["plan_clearance"]), "plan_index": r["plan_index"],
                      "bound": bool(r["bound"]), "anchor_c": _m5(r["anchor_c"]),
                      "anchor_clamped": bool(r["anchor_clamped"]), "plan_ahead": bool(r["plan_ahead"])}
            if kind == "zone_stop":
                switch_log(h, "v9_f8_zone_stop", decision="stopped", **fields, allowance=_m5(r["allowance"]))
            else:
                switch_log(h, "v9_f8_relief", decision="relieved", v8_would_stop=True, **fields)
        st = guard.f8_stats
        if st["zone_steps"] > 0:
            switch_log(h, "v9_f8_zone_summary", decision="info", request_id=req.request_id, first_step=first,
                       status=status, zone_steps=st["zone_steps"], relieved_steps=st["relieved_steps"],
                       bound_binds=st["bound_binds"], min_margin_f8_m=_m5(st["min_margin_f8_m"]),
                       min_margin_v8_m=_m5(st["min_margin_v8_m"]), max_deficit_m=_m5(st["max_deficit_m"]))

    def _f8_plan_log(self, req, resp, arm):
        """v9 F8 (PLAN step 2 events), after trace_result: v9_f8_look_rule (relabelled) when the held-entity exclusion
        changed look_rule's answer (resp.stats["look_rule_f8"]); v9_f8_arm_end_floor (relieved, v8_would_stop true)
        when >= 1 arm-check call of the request passed only thanks to F8.3 (calls = relieved calls, v8_at_t = v8's
        refusal per relieved call, out_of_map_kept = samples D21 kept on v8's rule over the request's calls)."""
        from .reham import switch_log
        h = self.h
        lr = (resp.stats or {}).get("look_rule_f8")
        if lr:
            switch_log(h, "v9_f8_look_rule", decision="relabelled", id=req.request_id, mode=req.mode,
                       held=lr["held"], v8_entity=lr["v8_entity"], v8_term=lr["v8_term"], entity=lr["entity"],
                       result=lr["result"])
        st = getattr(arm, "f8_stats", None)
        if st and st["relieved"]:
            switch_log(h, "v9_f8_arm_end_floor", decision="relieved", v8_would_stop=True, id=req.request_id,
                       mode=req.mode, calls=st["relieved"], result=resp.result,
                       v8_at_t=[round(float(x), 6) for x in st["v8_at_t"]], out_of_map_kept=st["out_of_map_kept"])

    @staticmethod
    def _contact_entity(req, resp, snap):
        """The entity whose clearance the certified end waived for the fingers (TRACE's end test), or None: the guard
        then holds the fingers to everything else by their own end floors, as the certificate does. A request
        without ends (TRACE's own end solve) has no contact end."""
        ends, i = getattr(req, "ends", None), getattr(resp, "end_index", None)
        if not ends or i is None:
            return None
        holding = getattr(req, "holding", None)
        return contact_exempt(snap, ends[i].entity, ends[i].approach is not None, (holding,) if holding else ())

    def _log_unreturned(self, req, first, exc):
        """v9 logging: exec_timed for a path that run_timed did not return from, so the step accounting sees its steps.
        A StageFailure from the drop check (grip_lost, gap_rise) logs its reason as the status; the episode end logs
        "episode_end" and counts the action in flight (the environment executed it before it stopped). v8 logs
        nothing for either, and nothing else changes: the exception propagates as before."""
        h = self.h
        last = _robot_steps(h)
        stopped = isinstance(exc, EpisodeStopped)
        if stopped and last is not None:
            last += 1
        info = {"first_step": first, "last_step": last}
        if not stopped:
            info.update(exc.info)
        extra = {"step": last} if stopped and last is not None else {}
        h.log("exec_timed", **extra, request_id=req.request_id, status="episode_end" if stopped else exc.reason,
              steps=None if last is None else last - first + 1, first_step=first, last_step=last, info=info,
              returned=False)

    def _contact_front(self, timed, stop, finger, measured_q=None):
        """The detector identifies obstruction, not its location. Estimate a moving surface from encoders and the map."""
        h, scene = self.h, self.h.scene
        q = np.asarray(stop["stop_q"] if "stop_q" in stop else h.rb.q())
        if len(q) >= 9:
            finger = 0.5 * (q[7] - q[8])
        k = stop["step"]
        dq = timed.q[min(k + 1, len(timed.q) - 1)] - timed.q[max(k - 1, 0)]
        poses = np.stack((q[:7], q[:7] - .5 * dq, q[:7] + .5 * dq, timed.q[k]))
        W, payload = h.checker.world_points(poses, finger)
        groups, bodies = h.checker.pg, h.rm.points.body
        names = list(h.rm.body_names)
        if payload is not None:
            W = np.concatenate((W, payload), axis=1)
            groups = np.r_[groups, np.full(payload.shape[1], 3)]
            bodies = np.r_[bodies, np.full(payload.shape[1], len(names))]
            names.append("payload")
        pts, v = W[0], W[2] - W[1]
        speed = np.linalg.norm(v, axis=1)
        direction = v / np.maximum(speed[:, None], 1e-12)
        group_names = ("arm", "palm", "finger", "payload")
        static_dist, obstacles = h.observed_obstacles(pts)

        def nearest(i):
            if not np.isfinite(static_dist[i]):
                return None
            return {"object": obstacles[i], "distance_m": round(float(static_dist[i]), 4)}

        group_near = {}
        for g in np.unique(groups):
            ix = np.flatnonzero(groups == g)
            group_near[group_names[g]] = nearest(ix[np.argmin(static_dist[ix])])

        def blind(points):
            ix = scene.index(points)
            valid = scene.inside(ix)
            keys = tuple(ix[valid].T)
            valid[valid] = (scene.prior_free[keys] | (scene.state[keys] == UNKNOWN)) & (scene.state[keys] != OCC)
            return valid

        # A receding side of a rotating link cannot be its leading contact.
        # Project points in each physical body's *local direction of travel*,
        # allowing wrist/forearm and payload to have different tangents.
        front = np.zeros(len(pts), bool)
        moving = speed >= max(1e-6, .1 * speed.max())
        for body in np.unique(bodies[moving]):
            part = bodies == body
            ix = np.flatnonzero(part & moving)
            lead = np.einsum("ij,ij->i", pts[ix] - pts[part].mean(0), direction[ix])
            front[ix[lead >= lead.max() - scene.res]] = True
        ahead = pts + .003 * direction
        covered = front & (static_dist <= .025)
        unseen = front & blind(ahead) & (static_dist > .025)
        if self._robot_sweep is None:
            self._robot_sweep = MeasuredRobotSweep(h.rm)
        poses = h.rm.fk(np.atleast_2d(q if measured_q is None else measured_q))
        sweep_ids = np.flatnonzero(unseen)
        swept = np.zeros(len(pts), bool)
        swept[sweep_ids] = self._robot_sweep.contains(ahead[sweep_ids], poses)
        unseen &= ~swept
        patch = None
        candidates = unseen.copy()
        if self._last_touch is not None:
            # A recently written, still-covered front remains a candidate if
            # revisited. Its new OCC must not redirect the estimate elsewhere.
            candidates |= covered & (np.linalg.norm(ahead - self._last_touch, axis=1) < scene.res)
        if swept.any() and not candidates.any() and not covered.any():
            return {"contact_group": None, "contact_body": None, "approx_contact_xyz_m": None,
                    "contact_localization": "uncertain_after_measured_sweep", "contact_near": None,
                    "contact_near_by_group": group_near, "swept_front_points": int(swept.sum()),
                    "tactile_patch_points": 0}, None
        if not candidates.any():
            candidates = covered if covered.any() else front & ~swept
        if candidates.any():
            ix = np.flatnonzero(candidates)
            # First rank how far each part fell behind its certified reference
            # along its own tangent. For equal lag use speed and leading extent.
            lag = np.maximum(0., np.einsum("ij,ij->i", W[3, ix] - pts[ix], direction[ix]))
            extent = np.einsum("ij,ij->i", pts[ix] - pts.mean(0), direction[ix])
            i = ix[np.lexsort((extent, np.round(speed[ix], 8), np.round(lag, 5)))[-1]]
        else:
            i = int(np.argmin(static_dist))
        if unseen[i]:
            source = "blind_moving_surface_estimate"
            u = direction[i]
            a = np.cross(u, np.eye(3)[np.abs(u).argmin()])
            a /= np.linalg.norm(a)
            b = np.cross(u, a)
            x, y = np.meshgrid(np.linspace(-.015, .015, 7), np.linspace(-.015, .015, 7))
            patch = ahead[i] + x.reshape(-1, 1) * a + y.reshape(-1, 1) * b
            patch = patch[blind(patch)]
            patch = patch[~self._robot_sweep.contains(patch, poses)]
        elif covered[i]:
            source = "moving_surface_near_mapped_obstacle"
        else:
            source = "motion_front_estimate" if front.any() else "stationary_nearest_geometry"
        return {"contact_group": group_names[groups[i]], "contact_body": names[bodies[i]],
                "approx_contact_xyz_m": ahead[i].round(5).tolist(), "contact_localization": source,
                "contact_near": nearest(i),
                "contact_near_by_group": group_near, "swept_front_points": int(swept.sum()),
                "tactile_patch_points": 0 if patch is None else len(patch)}, patch

    def defect(self, req, resp, res):
        """A stop on a certified path, with one of three explanations (DESIGN §3.7)."""
        h, i = self.h, res.info
        expl = "scene_changed" if self._snapshot(req.meta["tag"]).version != resp.valid_while["scene_version"] else \
            "tracking_left_tube" if i["ratio_max"] > 1.0 else "geometry_disagreement"
        self.counts["stops"][res.status] += 1
        h.log("guard_defect", request_id=req.request_id, path_index=i.get("step"), kind=res.status,
              group=i.get("group"), clearance=i.get("clearance"), tracking_err=i.get("tracking_err"),
              tube=i.get("tube"), scene_version=resp.valid_while["scene_version"], explanation=expl,
              detector=h.detector.last, contact_body=i.get("contact_body"), contact_group=i.get("contact_group"),
              approx_contact_xyz_m=i.get("approx_contact_xyz_m"), contact_localization=i.get("contact_localization"))

    # -------------------------------------------------------------------------------------------- reactions
    def react(self, req, reaction, **kw):
        self.counts["reactions"][reaction] += 1
        self.h.log("trace_reaction", id=req.request_id, reaction=reaction, **kw)

    def relax(self, quote, terms):
        """Switch the quoted terms to the levels the plan allowed in advance; True when unknown space becomes slow."""
        slow, st = False, self.h.cur_stage
        for q in quote:
            t = terms[q["term"]]
            if t.src == "language":
                src = st["terms"][_stage_index(t.id)]
                src["level"], src["relax_to"] = t.relax_to, None
            else:
                slow = True
        return slow

    def drop(self, req, findings):
        """Interface repair: the language terms the program tests rejected leave the stage (reported at the next
        REPAIR). A finding on a harness term is a bug and raises."""
        terms = {t.id: t for t in req.terms}
        bad = {f["term"] for f in findings}
        if any(terms[b].src != "language" for b in bad):
            raise RuntimeError(f"TRACE program tests rejected harness terms: {findings}")
        st = self.h.cur_stage
        gone = [st["terms"][_stage_index(b)] for b in bad]
        st["terms"] = [t for t in st["terms"] if not any(t is g for g in gone)]
        self.h.dropped_terms += [{"stage": st["id"], **{k: g[k] for k in ("prim", "of", "level", "role")},
                                  "findings": [f for f in findings if f["term"] in bad]} for g in gone]

    def look(self, snap, look_at):
        """Look closer (CP-5's grasp-time look from above and model refresh) at the entity TRACE could not certify
        against, then rebuild the map. False when a look cannot help (no entity, the held object, or one the wrist
        camera has already seen close: its covariance is at its floor) or the view is unreachable."""
        h = self.h
        e = snap.entities.get(look_at.get("entity"))
        if e is None or self.depth > 0:
            return False
        obj = h.objects[e.label]
        if obj.held or any(v[0] == WRIST_CAMERA for v in obj.views):
            return False
        self.depth += 1
        try:
            fr = h.look_from_above(np.r_[obj.footprint_center(), obj.top_z], height=0.26)
        finally:
            self.depth -= 1
        if fr is None:
            return False
        mt = h.mask_matching(fr, [obj.category] + ([obj.name] if obj.name != obj.category else []), obj)
        if mt is not None:
            obj.add_points(h.filter_points(mask_points(fr, mt[0]), obj))
            obj.views.append((fr.name, "trace_look", float(mt[3])))
        h.rebuild_map(h.frames[-8:])
        return True

    def add_seeds(self, ends, finger, seed_goal, goal_near):
        """CP-5's planner path (the v0 seed, and the last seed in trace mode), computed only after the straight line
        failed: one planner call over the candidates' configurations (or the caller's pre-pose), attached to the
        candidate it reaches as q_path / p_path / R_path."""
        from .exceptions import NEAR, TRANSIT
        h = self.h
        pairs = [(ends[0], np.asarray(seed_goal, float))] if seed_goal is not None else \
            [(e, np.asarray(e.q, float)) for e in ends if e.q is not None]
        if not pairs:
            return
        q0 = h.rb.q()[:7]
        goals = [g for _, g in pairs]
        pl = h.planner
        pl.set_relax(q0, finger=finger)
        pl.goal_relax = (goals, NEAR) if goal_near else None
        t = time.time()
        path, how = pl.plan(q0, goals, TRANSIT, finger=finger, lift_z=h._lift_heights(q0, goals, finger),
                            time_budget=self.cfg["seed_budget_s"], allow_rrt=True)
        pl.set_relax(None)
        pl.goal_relax = None
        h._tick("plan", t)
        h.log("trace_seed", how=how, ok=path is not None, seconds=round(time.time() - t, 2))
        if path is None:
            # the joint-space straight line: joint-feasible by construction, and its orientation profile is the one
            # the arm turns through naturally (the eef geodesic can drive the wrist past its limit when the base
            # turns); TRACE certifies its clearance with its own margins
            path = np.array([q0, goals[0]])
        Q = densify(path, 0.03)
        Rq, pq = h.rm.site_pose(h.rm.full_q(Q, finger))
        d = [np.abs(Q[-1] - g).max() for g in goals]
        if config.on("trace_search"):     # every end whose posture is as close to the path's end as the nearest one's
            chosen = [e for (e, _), di in zip(pairs, d) if di <= min(d) + 1e-6]
        else:
            chosen = [pairs[int(np.argmin(d))][0]]
        for e in chosen:
            e.q_path, e.p_path, e.R_path = Q, pq, Rq

    @staticmethod
    def clear_seeds(ends):
        for e in ends:
            e.q_path = e.p_path = e.R_path = None
        return False

    # ------------------------------------------------------------------------------------------------ summary
    def summary(self):
        ms = np.array(self.wall_ms) if self.wall_ms else np.zeros(1)
        return {"mode": self.mode, "requests": self.n, "results": dict(self.counts["results"]),
                "reactions": dict(self.counts["reactions"]), "executions": self.counts["executions"],
                "fast_path_share": round(self.fast / max(self.n, 1), 3),
                "solve_ms_p50": round(float(np.percentile(ms, 50)), 1),
                "solve_ms_p95": round(float(np.percentile(ms, 95)), 1),
                "guard_stops": dict(self.counts["stops"])}
