"""Oracle for the TRACE replay bench (`trace_replay.py oracle`).

For one archived trace request, with no time limit:
- rebuild the kept ends exactly as live, with the recorded IK answers;
- attach the planner seed also to every kept end whose posture is the seed's goal (Step 2);
- group the ends by end pose: one program per pose, postures differ;
- for every pose, in rank order:
  - **straight line:** dense check, then the arm check with every posture of the pose;
  - **planner seeds** reaching the pose, deduplicated by (q_path, p_path): dense check, then the arm check;
  - **one search per seed count** (4, 2, 1 by default). It is the live continuation, run level by level and timed
    per level. After each level, the level's paths are certified in J order, as a deadline cut there would
    certify them. At the end, every final path is certified with every posture.

Certification time is reported apart from the search time, split into the dense check and the arm check. A cold
and then a warm 1-seed search of pose 0 measure the call's one-time warmup (coarse occupancy, blurred grids).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from traceplan import service as S
from traceplan.certify import certify
from traceplan.objective import Objective
from traceplan.program import lint, run_program_tests
from traceplan.search import path_seeds, score_candidates
from traceplan.solvers import exploit, explore
from traceplan.spline import SE3Spline
from trace_replay import RecordedIK, TimedArm, load_call, make_exact, task_of


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def pose_key(c):
    """Ends with the same key compile the same program and end constraint (R, p after standoff, approach, entity,
    window): only their arm posture differs."""
    a = None if c.approach is None else tuple(np.round(np.asarray(c.approach, float), 5))
    return (tuple(np.round(np.asarray(c.R, float), 5).ravel()), tuple(np.round(np.asarray(c.p, float), 5)), a,
            c.entity, c.window)


def path_key(q_path, p_path):
    h = hashlib.sha1()
    for x in (q_path, p_path):
        h.update(np.ascontiguousarray(np.round(np.asarray(x, float), 6)).tobytes())
    return h.hexdigest()[:16]


def quality(info):
    tm = info["timed"]
    p = np.asarray(tm.p, float)
    return {"T": float(tm.t[-1]), "length": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            "min_slack": float(np.min(info["slack"])), "mean_speed": float(np.mean(tm.speed))}


class Cert:
    """certify() with its time split into the dense check (plus retiming) and the arm check."""

    def __init__(self, P, arm):
        self.P, self.arm = P, arm

    def __call__(self, obj, th, c):
        n0 = self.arm.n
        t = time.perf_counter()
        ok, info = certify(obj, th, self.P.req, c, self.arm, self.P.n_dense)
        dt = time.perf_counter() - t
        t_arm = self.arm.last_dt if self.arm.n > n0 else 0.0
        r = {"end": int(c.index), "ok": bool(ok), "dense_ok": "arm" in info, "t_dense": dt - t_arm,
             "t_arm": t_arm, "reason": info.get("reason")}
        if ok:
            r["q"] = quality(info)
        return r

    def postures(self, obj, th, grp):
        """The path with posture 0, then (when it passes the dense check) every other posture of the pose."""
        rows = [self(obj, th, grp[0])]
        if rows[0]["dense_ok"]:
            rows += [self(obj, th, c) for c in grp[1:]]
        return rows


def setup(P):
    """_Plan.run up to the kept, ranked ends (service.py), with the same calls."""
    req, snap = P.req, P.snap
    if lint(req.terms, snap):
        return "program_error", []
    if not req.ends:
        return "free_end", []
    cands = [P.candidate(i, e) for i, e in enumerate(req.ends)]
    prog, R_t, p_t, a_t = cands[0].program, cands[0].R, cands[0].p, cands[0].approach
    found = run_program_tests(prog, snap, lambda: SE3Spline(P.start["R"], P.start["p"], R_t, p_t, 4, False,
                                                            device="cpu", dtype=torch.float64),
                              req.bodies, P.rng, a_t)
    if found:
        return "program_error", []
    for c in cands:
        if c.flag and c.flag["uncertainty"] <= req.margins.get("look_floor", 0.0):
            c.closed, c.flag = c.flag, None
    flagged = [c for c in cands if c.flag]
    cands = [c for c in cands if not c.flag]
    if flagged and not cands:
        return "not_certifiable", []
    keep = int(req.meta.get("keep_ends", P.cfg["G"]))
    cands = score_candidates(cands, snap, req.bodies, P.start, req.holding, P.ik, keep, P.dropped)
    return (None if cands else "no_cands"), cands


def attach_seeds(cands):
    """Step 2: the planner path also reaches every kept end whose posture is as close to the path's end as the end
    it was attached to. Returns the number of extra attachments."""
    extra = 0
    carriers = [c.src for c in cands if c.src is not None and getattr(c.src, "p_path", None) is not None]
    for e in {id(x): x for x in carriers}.values():
        goal = np.asarray(e.q_path, float)[-1]
        d0 = np.abs(np.asarray(e.q, float) - goal).max() if e.q is not None else np.inf
        for c in cands:
            o = c.src
            if o is None or o is e or getattr(o, "p_path", None) is not None or o.q is None:
                continue
            if np.abs(np.asarray(o.q, float) - goal).max() <= d0 + 1e-6:
                o.q_path, o.p_path, o.R_path = e.q_path, e.p_path, e.R_path
                extra += 1
    return extra


def cut_certs(cert, obj, theta, order, c0):
    out = []
    for i in order:
        r = cert(obj, theta[i], c0)
        out.append({k: r[k] for k in ("ok", "dense_ok", "t_dense", "t_arm")})
        if r["ok"]:
            break
    return out


def search(P, cert, grp, M, seed, certs=True):
    """search.continuation with H = M seeds and no deadline, level by level (same calls, same order)."""
    c0 = grp[0]
    cfg = dict(P.cfg, H=int(M))
    gen = torch.Generator().manual_seed(int(seed))
    obj, sp = P.objective(c0, P.levels[0]["K"])
    _sync()
    t0 = time.perf_counter()
    theta = path_seeds(sp, c0, P.snap, P.req.bodies, gen, cfg)
    _sync()
    rec = {"M": int(M), "n_seeds": int(len(theta)), "t_seeds": time.perf_counter() - t0, "levels": []}
    prov = ["straight"] + [f"astar{i}" for i in range(1, len(theta))]
    carrier = next((c for c in grp if c.src is not None and getattr(c.src, "p_path", None) is not None), None)
    th_p = None if carrier is None else P.provided(carrier)[1]
    provided = None if th_p is None else th_p[None]
    obj.reset(len(theta))
    s0 = obj.levels[0]["s"]
    nl = len(obj.levels)
    for lev in range(nl):
        L = obj.levels[lev]
        _sync()
        t = time.perf_counter()
        if sp.K != L["K"]:
            sp, theta = sp.refine(theta, L["K"])
        obj.set_level(lev, sp)
        if provided is not None and len(provided) and sp.K == provided.shape[1] // 6 + 1 + int(sp.pin_end):
            theta = torch.cat([theta, provided.to(theta)])
            obj.add_seeds(len(provided))
            prov.append("planner")
            provided = None
        sc = L["s"] / s0
        ecfg = {"layout": sp.layout, "n_samples": cfg["n_samples"], "alpha_pos": cfg["alpha_pos"] * sc,
                "alpha_rot": cfg["alpha_rot"] * sc, "tau": cfg["tau"], "elite_frac": cfg["elite_frac"]}
        theta = explore(cfg["explore"], obj, theta, cfg["n_samples"] * cfg["explore_iters"][lev], gen, ecfg)
        _sync()
        t1 = time.perf_counter()
        theta = exploit(cfg["exploit"], obj, theta, cfg["exploit_iters"][lev], {"lr": cfg["lr"]})
        obj.update_multipliers(theta)
        _sync()
        t2 = time.perf_counter()
        lr = {"lev": lev, "M": int(len(theta)), "t_explore": t1 - t, "t_exploit": t2 - t1}
        if lev < nl - 1:
            t3 = time.perf_counter()
            with torch.no_grad():
                J = obj(theta)
            order = torch.argsort(J)
            _sync()
            # live evaluates J here only to halve (more than one path left)
            lr["t_halve"] = time.perf_counter() - t3 if len(theta) > 1 else 0.0
            if certs:                                     # a cut after this level certifies these, in J order
                lr["cut"] = cut_certs(cert, obj, theta, order.tolist(), c0)
            if len(theta) > 1:
                t3 = time.perf_counter()
                keep = order[:max(1, len(theta) // 2)]
                theta = theta[keep]
                obj.select(keep)
                prov = [prov[i] for i in keep.tolist()]
                lr["t_halve"] += time.perf_counter() - t3
        rec["levels"].append(lr)
    t = time.perf_counter()
    with torch.no_grad():
        J = obj(theta)
    order = torch.argsort(J)
    obj.select(order)
    theta = theta[order].detach()
    prov = [prov[i] for i in order.tolist()]
    _sync()
    rec["t_final"] = time.perf_counter() - t
    rec["t_search"] = rec["t_seeds"] + rec["t_final"] + sum(
        lv["t_explore"] + lv["t_exploit"] + lv.get("t_halve", 0.0) for lv in rec["levels"])
    if certs:
        rec["final"] = [{"prov": prov[i], "J": float(J[order[i]]), "certs": cert.postures(obj, theta[i], grp)}
                        for i in range(len(theta))]
    return rec


def oracle_call(f, half, device, variants=(4, 2, 1)):
    req, resp0, snap = load_call(f)
    snap.exact = make_exact(snap, half)
    svc = S.TraceService({"device": device})
    calls = req.meta.get("callbacks", [])
    ik = RecordedIK(calls)
    arm = TimedArm(req, snap, snap.exact)
    st0 = resp0.stats
    row = {"file": f, "task": task_of(f), "id": req.request_id, "n_ends": len(req.ends), "seed": int(req.seed),
           "live": {"result": resp0.result, "stage": st0.get("stage"), "end_index": resp0.end_index,
                    "levels_run": st0.get("levels_run"), "budget_exhausted": st0.get("budget_exhausted"),
                    "solve_ms": st0.get("solve_ms"), "candidates_tried": st0.get("candidates_tried"),
                    "certify_ms": st0.get("certify_ms"), "n_ik": sum(k == "ik" for k, *_ in calls),
                    "n_arm": sum(k == "arm" for k, *_ in calls)}}
    _sync()
    t = time.perf_counter()
    P = S._Plan(svc, req, snap, arm, ik, t)
    status, cands = setup(P)
    _sync()
    row.update(t_setup=time.perf_counter() - t, status=status, ik_miss=ik.miss, n_kept=len(cands))
    if status:
        return row
    row["ranked"] = [int(c.index) for c in cands]                 # kept ends, best first (today's search order)
    row["seed_ends"] = [int(c.index) for c in cands if c.src is not None and getattr(c.src, "p_path", None) is not None]
    row["seed_extra"] = attach_seeds(cands)
    groups, index = [], {}
    for c in cands:
        k = pose_key(c)
        if k not in index:
            index[k] = len(groups)
            groups.append([])
        groups[index[k]].append(c)
    cert = Cert(P, arm)
    cold = search(P, cert, groups[0], 1, req.seed, certs=False)
    row["groups"] = []
    for gi, grp in enumerate(groups):
        g = {"rank": gi, "ends": [int(c.index) for c in grp], "size": len(grp)}
        obj, sp = P.objective(grp[0], P.levels[0]["K"])
        g["straight"] = cert.postures(obj, sp.straight_theta(), grp)
        g["seeds"], seen = [], set()
        for c in grp:
            e = c.src
            if e is None or getattr(e, "p_path", None) is None:
                continue
            key = path_key(e.q_path, e.p_path)
            if key in seen:
                continue
            seen.add(key)
            sp_p, th_p = P.provided(c)
            objp = Objective(c.program, snap, req.bodies, sp_p, P.start, c.end(), P.dev, P.cfg["n_eval"],
                             req.margins, flags=c.flags)
            g["seeds"].append({"key": key, **cert(objp, th_p, c)})
        g["search"] = {str(M): search(P, cert, grp, M, req.seed) for M in variants}
        row["groups"].append(g)
    warm = row["groups"][0]["search"].get("1")
    row["warm"] = {"t_cold": cold["t_search"], "t_warm": None if warm is None else warm["t_search"],
                   "cold_seeds": cold["t_seeds"], "warm_seeds": None if warm is None else warm["t_seeds"],
                   "cold_levels": [lv["t_explore"] + lv["t_exploit"] for lv in cold["levels"]],
                   "warm_levels": None if warm is None else [lv["t_explore"] + lv["t_exploit"]
                                                             for lv in warm["levels"]]}
    cmp = arm.cmp
    row["arm"] = {"n": arm.n, "t": arm.t, "matched": len(cmp),
                  "ok_agree": sum(x["live_ok"] == x["off_ok"] for x in cmp),
                  "live_ok_off_fail": sum(x["live_ok"] and not x["off_ok"] for x in cmp),
                  "live_fail_off_ok": sum((not x["live_ok"]) and x["off_ok"] for x in cmp),
                  "reason_agree": sum(x["live_reason"] == x["off_reason"] for x in cmp)}
    return row
