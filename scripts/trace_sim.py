#!/usr/bin/env python3
"""Policy simulator for the TRACE replay bench. Replays the oracle records of `trace_replay.py oracle` under a time
model and a search policy. It compares today's search with the planned one, at several budgets and seed counts.

**Time model.** Every TRACE time the oracle measured is multiplied by a scale: search levels, A*, certification,
setup and warmup.
- scale 1 = the bench machine, idle.
- scale 2 = live speed. Fitted on the eval's 1233 straight requests, a live dense check took 103 ms and a live arm
  check 502 ms, about twice the bench's medians (48 ms and 250 ms).

**Policies.**
- **today:** the code of 5f476d5.
  - The fast path checks the straight lines to the first 4 kept ends, with each end's own posture.
  - Then the search gets a fresh budget B and searches the kept ends one by one (duplicates too), with 4 seeds.
  - The clock is checked before each end (except end 0), before each level and after each level.
  - A cut end certifies the thetas of its last completed level.
  - Each end's own planner seed (the end it was attached to) is checked after that end's search.
- **planned:** revision 2, Steps 2-5.
  - **Straight request (Step 3):** the straight lines of the first 4 distinct poses, with posture retry. A pass
    certifies the call before any trace request.
  - **Trace request, one clock B for the whole call:**
    - setup;
    - seeds first (Step 4): each pose's distinct seeds get the dense check, then the arm check; a pass is returned
      at once (D4);
    - the one-time warmup, as its own phase;
    - one search per distinct pose with M seeds. A pose starts only if the previous pose's time (search plus
      certification, times `slack`) fits in what is left. The deadline stops a search inside its level; then the
      best path of the last completed level is certified.
    - **Certification:** the final paths in J order, with posture retry (at most 2 other postures) on the first
      path that passes the dense check.

usage: trace_sim.py ORACLE.jsonl [...] [--backfill ranked_backfill.json] [--out summary.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load(files, backfill=None):
    bf = json.load(open(backfill)) if backfill else {}
    rows = []
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["file"] in bf:
                r.update(bf[r["file"]])
            rows.append(r)
    seen, out = set(), []
    for r in rows:                      # a restarted shard may repeat a call: keep the first complete row
        if r["file"] in seen:
            continue
        seen.add(r["file"])
        out.append(r)
    return out


def live_ok(r):
    return r["live"]["result"] == "certified"


def searchable(r):
    return "error" not in r and not r.get("status") and r.get("groups")


def warmup(r):
    w = r.get("warm") or {}
    return max(0.0, w["t_cold"] - w["t_warm"]) if w.get("t_warm") is not None else 0.0


def _cost(c, s):
    return (c["t_dense"] + (c["t_arm"] if c["dense_ok"] else 0.0)) * s


# --------------------------------------------------------------------------------------------- policies
def sim_today(r, B, s):
    ranked, seed_ends = r["ranked"], set(r.get("seed_ends", []))
    g_of = {e: g for g in r["groups"] for e in g["ends"]}

    def mine(certs, e):            # the path with end e's posture (the group's dense result when posture 0 fails it)
        return next((c for c in certs if c["end"] == e), certs[0])

    t = r["t_setup"] * s
    for e in ranked[:4]:
        c = mine(g_of[e]["straight"], e)
        t += _cost(c, s)
        if c["ok"]:
            return "fast_path", t, 0
    deadline, tried = t + B, 0
    for k, e in enumerate(ranked):
        if k and t >= deadline:
            break
        g = g_of[e]
        S_ = g["search"]["4"]
        tried += 1
        t += S_["t_seeds"] * s
        done, cut = 0, False
        for lv in S_["levels"]:
            if t >= deadline:
                cut = True
                break
            t += (lv["t_explore"] + lv["t_exploit"] + lv.get("t_halve", 0.0)) * s
            done += 1
            if t >= deadline and done < len(S_["levels"]):
                cut = True
                break
        if not cut:
            t += S_["t_final"] * s
            for f in S_["final"]:
                c = mine(f["certs"], e)
                t += _cost(c, s)
                if c["ok"]:
                    return "search", t, tried
        elif done >= 1:
            for c in S_["levels"][done - 1].get("cut", []):
                t += _cost(c, s)
                if c["ok"]:
                    return "search", t, tried
        if e in seed_ends:
            for sd in g["seeds"]:
                t += _cost(sd, s)
                if sd["ok"]:
                    return "seed", t, tried
                break
    return "fail", t, tried


def sim_planned(r, M, B, s, slack=1.0, warm="explicit", seeds_first=True):
    groups = r["groups"]
    for g in groups[:4]:
        if any(c["ok"] for c in g["straight"]):
            return "straight", 0.0, 0
    t = r["t_setup"] * s
    if seeds_first:
        for g in groups:
            for sd in g["seeds"]:
                if t >= B:
                    return "fail", t, 0
                t += _cost(sd, s)
                if sd["ok"]:
                    return "seed", t, 0
    w = warmup(r) * s
    prev, tried = None, 0
    for k, g in enumerate(groups):
        S_ = g["search"][str(M)]
        if k == 0:
            t += w
        elif B - t < prev * slack:
            break
        t0 = t
        tried += 1
        t += S_["t_seeds"] * s
        done, cut = 0, False
        for lv in S_["levels"]:
            dt = (lv["t_explore"] + lv["t_exploit"] + lv.get("t_halve", 0.0)) * s
            if t + dt > B:
                cut, t = True, max(t, B)
                break
            t += dt
            done += 1
        if cut:
            if done >= 1 and S_["levels"][done - 1].get("cut"):
                c = S_["levels"][done - 1]["cut"][0]          # after the deadline: the pose's best path only
                t += _cost(c, s)
                if c["ok"]:
                    return "search_cut", t, tried
            return "fail", t, tried
        t += S_["t_final"] * s
        first = True
        for f in S_["final"]:
            c0 = f["certs"][0]
            t += c0["t_dense"] * s
            if not c0["dense_ok"]:
                continue
            if not first and t >= B:
                break
            t += c0["t_arm"] * s
            if c0["ok"]:
                return "search", t, tried
            if first:
                first = False
                for c in f["certs"][1:3]:
                    t += c["t_arm"] * s
                    if c["ok"]:
                        return "search", t, tried
        prev = t - t0 + (w if (k == 0 and warm == "cold") else 0.0)
    return "fail", t, tried


# --------------------------------------------------------------------------------------------- oracle facts
def any_ok(certs):
    return any(c["ok"] for c in certs)


def oracle_facts(r, M="4"):
    gs = r["groups"]
    st = [any_ok(g["straight"]) for g in gs]
    sd = [any(x["ok"] for x in g["seeds"]) for g in gs]
    se = {m: [any(any_ok(f["certs"]) for f in g["search"][m]["final"]) for g in gs] for m in gs[0]["search"]}
    ok = [a or b or c for a, b, c in zip(st, sd, se[M])]
    return {"straight": any(st), "seed": any(sd), "search": {m: any(v) for m, v in se.items()},
            "any": any(ok), "first_rank": next((i for i, v in enumerate(ok) if v), None),
            "search_rank": {m: next((i for i, x in enumerate(v) if x), None) for m, v in se.items()}}


def group_of(r, end):
    return next((g for g in r["groups"] if end in g["ends"]), None)


def first_cert(g, M="4"):
    for f in g["search"][M]["final"]:
        for c in f["certs"]:
            if c["ok"]:
                return f, c
    return None, None


def summarize(rows, budgets, scales, Ms):
    out = {}
    ok_rows = [r for r in rows if searchable(r)]
    fail = [r for r in ok_rows if not live_ok(r)]
    cert = [r for r in ok_rows if live_ok(r)]
    out["counts"] = {"rows": len(rows), "errors": sum("error" in r for r in rows),
                     "terminal": Counter(r.get("status") for r in rows if r.get("status")),
                     "searchable": len(ok_rows), "live_failed_searchable": len(fail),
                     "live_failed_total": sum(not live_ok(r) for r in rows if "error" not in r),
                     "live_certified_searchable": len(cert),
                     "ik_miss_rows": sum(1 for r in ok_rows if r.get("ik_miss")),
                     "seed_extra_rows": sum(1 for r in ok_rows if r.get("seed_extra"))}
    # headroom (the gate) and fidelity
    F = {r["file"]: oracle_facts(r) for r in ok_rows}
    H = [r for r in fail if F[r["file"]]["any"]]
    out["headroom"] = {
        "H": len(H), "of_live_failures": len(fail),
        "by_component": {"straight": sum(F[r["file"]]["straight"] for r in fail),
                         "seed": sum(F[r["file"]]["seed"] for r in fail),
                         **{f"search_M{m}": sum(F[r["file"]]["search"][m] for r in fail) for m in Ms}},
        "first_rank": Counter(F[r["file"]]["first_rank"] for r in H),
        "only_beyond_rank0": sum(1 for r in H if F[r["file"]]["first_rank"] and F[r["file"]]["first_rank"] > 0)}
    srch = [r for r in cert if r["live"]["stage"] == "search"]
    seedc = [r for r in cert if r["live"]["stage"] == "seed"]
    fid = {"live_certified": len(cert), "oracle_any": sum(F[r["file"]]["any"] for r in cert),
           "search_certified": len(srch), "seed_certified": len(seedc)}
    same = {m: 0 for m in Ms}
    same_p0 = {m: 0 for m in Ms}
    call = {m: 0 for m in Ms}
    for r in srch:
        g = group_of(r, r["live"]["end_index"])
        for m in Ms:
            if g is not None and any(any_ok(f["certs"]) for f in g["search"][m]["final"]):
                same[m] += 1
            if g is not None and any(next((c for c in f["certs"] if c["end"] == r["live"]["end_index"]),
                                          {"ok": False})["ok"] for f in g["search"][m]["final"]):
                same_p0[m] += 1
            call[m] += F[r["file"]]["search"][m]
    fid["seed_reproduced"] = sum(1 for r in seedc if (g := group_of(r, r["live"]["end_index"])) is not None
                                 and any(x["ok"] for x in g["seeds"]))
    out["fidelity"] = fid
    out["retention_163"] = {"same_pose_any_posture": same, "same_pose_live_posture": same_p0,
                            "any_pose": call, "n": len(srch)}
    # seed vs search on the search-certified calls (D4)
    ov, qual = 0, []
    for r in srch:
        sds = [x for g in r["groups"] for x in g["seeds"] if x["ok"]]
        if not sds:
            continue
        ov += 1
        g = group_of(r, r["live"]["end_index"])
        f, c = first_cert(g) if g is not None else (None, None)
        if c is not None and "q" in c and "q" in sds[0]:
            qual.append({k: (sds[0]["q"][k], c["q"][k]) for k in ("T", "length", "min_slack", "mean_speed")})
    q = {}
    for k in ("T", "length", "min_slack", "mean_speed"):
        a = np.array([x[k][0] for x in qual])
        b = np.array([x[k][1] for x in qual])
        if len(a):
            q[k] = {"seed_median": float(np.median(a)), "search_median": float(np.median(b)),
                    "median_ratio_seed_over_search": float(np.median(a / np.maximum(b, 1e-9))) if k != "min_slack"
                    else None, "seed_better_share": float(np.mean(a > b) if k in ("min_slack", "mean_speed")
                                                             else np.mean(a < b))}
    out["overlap_163"] = {"search_certified": len(srch), "with_passing_seed": ov, "quality_pairs": len(qual),
                          "quality": q}
    # warmup and pose 0 vs pose 1
    wu = np.array([warmup(r) for r in ok_rows])
    p01 = [(r["groups"][0]["search"]["4"]["t_search"], r["groups"][1]["search"]["4"]["t_search"])
           for r in ok_rows if len(r["groups"]) > 1]
    out["timing"] = {"warmup_s": {"median": float(np.median(wu)), "p90": float(np.percentile(wu, 90)),
                                  "max": float(wu.max())},
                     "pose0_vs_pose1_warm_M4": {"pose0_median": float(np.median([a for a, b in p01])),
                                                "pose1_median": float(np.median([b for a, b in p01]))},
                     "search_s_median": {m: float(np.median([g["search"][m]["t_search"] for r in ok_rows
                                                             for g in r["groups"]])) for m in Ms},
                     "setup_s_median": float(np.median([r["t_setup"] for r in ok_rows]))}
    # simulations
    sims = {}
    for s in scales:
        for B in budgets:
            key = f"s{s}_B{B}"
            res = {"today": [sim_today(r, B, s) for r in ok_rows]}
            for m in Ms:
                res[f"planned_M{m}"] = [sim_planned(r, m, B, s) for r in ok_rows]
                res[f"planned_M{m}_cold08"] = [sim_planned(r, m, B, s, slack=0.8, warm="cold") for r in ok_rows]
            sims[key] = {}
            for name, rs in res.items():
                okv = [x[0] != "fail" for x in rs]
                sims[key][name] = {
                    "certified": int(sum(okv)),
                    "rescued": int(sum(o for o, r in zip(okv, ok_rows) if not live_ok(r))),
                    "retained": int(sum(o for o, r in zip(okv, ok_rows) if live_ok(r))),
                    "stages": dict(Counter(x[0] for x in rs)),
                    "time_median": float(np.median([x[1] for x in rs])),
                    "time_p90": float(np.percentile([x[1] for x in rs], 90)),
                    "poses_searched_mean": float(np.mean([x[2] for x in rs]))}
    out["sims"] = sims
    # today against the live outcome, per call, at the live budget (2 s) and several speed scales (calibration)
    out["calibration_today_B2"] = {}
    for s_cal in (1.0, 1.5, 2.0, 2.5, 3.0):
        agree = Counter()
        for r in ok_rows:
            agree[(live_ok(r), sim_today(r, 2.0, s_cal)[0] != "fail")] += 1
        out["calibration_today_B2"][f"s{s_cal}"] = {f"live_{a}_sim_{b}": v for (a, b), v in sorted(agree.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--backfill", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budgets", default="1,2,3,4,5,6,8,10,12,15,20,30")
    ap.add_argument("--scales", default="1,2")
    a = ap.parse_args()
    rows = load(a.files, a.backfill)
    Ms = ["4", "2", "1"]
    res = summarize(rows, [float(b) for b in a.budgets.split(",")], [float(s) for s in a.scales.split(",")], Ms)
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt[:6000])


if __name__ == "__main__":
    main()
