#!/usr/bin/env python3
"""Lean M2 gates (plan Rev 6.6, written 2026-12-09 before any M2 data; user decisions of 2026-12-09 ~22:50 UTC).

M2 = v9 (F0-F5 + P1) seed 0 on the 20 M1 tasks, paired with the archived v8 seed 0 run: 20 pairs, not 60.
Input: the compare.json that `scripts/reham_metrics.py vs-baseline --treatment <run>` writes (all values come from there;
this script only applies the lean thresholds), plus the compare.json files of the two v9 F0-F5 runs (M1 and M1 rerun)
for the P1 ablation note.

Gates (all must pass):
  M2L.net         net wins over v8 >= +3 (the plan's 60-pair +8 scaled to 20 pairs: 8 / 3 = 2.67, rounded up)
  M2L.tokens      mean input tokens per request, M2 / v8 < 1.08 (plan §2.6 / §3; user condition for P1)
  M2L.collisions  own-transport-filtered official collisions per episode <= v8 + 0.20 (as M1, Rev 6.5)
  M2L.audit       every request audited, 0 failures, private_key_matches == 0 (user condition for P1)
Reported only:
  - McNemar and task permutation p (at 20 pairs one-sided p < 0.05 needs e.g. 5-0 or 7-1 discordant pairs);
  - user decision 2 (2026-12-09): raw counts of F0-scope premature closes and J5 deadlocks, no zero gate; each has a
    non-blocking watch line at 0.5 x v8 (v8 seed 0: 10 and 4 on these tasks);
  - the other M1 checks (gate4 drift, premature per close, standoff, TRACE, F2) with their M1 thresholds, for reference;
  - tokens per request against the M1 rerun (the same harness without P1).
P1 ablation (plan §3 M2 note, scaled): if M2's successes are more than 2 below the mean of the two v9 F0-F5 runs,
M3 would run F0-F5 without P1. This chooses a configuration; it is not a pass/fail gate, and M3 waits for the user.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NET_MIN = 3
TOKEN_RATIO_MAX = 1.08
COLLISION_MARGIN = 0.20
WATCH_FRACTION = 0.5
ABLATION_MARGIN = 2


def _check(d, gate_id):
    for item in d["gates"]["M2"]["checks"]:
        if item["id"] == gate_id:
            return item
    raise KeyError(gate_id)


def evaluate(m2: dict, m1_runs: list[dict]) -> dict:
    s, t, c = m2["success"], m2["treatment"], m2["control"]
    checks = []
    checks.append({"id": "M2L.net", "desc": "net wins over v8 seed 0 on the 20 pairs", "value": s["net"],
                   "threshold": f">= +{NET_MIN}", "pass": s["net"] >= NET_MIN})
    tok = _check(m2, "M2.tokens")
    checks.append({"id": "M2L.tokens", "desc": "mean input tokens per request, M2 / v8", "value": tok["value"],
                   "threshold": f"< {TOKEN_RATIO_MAX}", "pass": tok["value"] < TOKEN_RATIO_MAX})
    col = _check(m2, "M2.collisions")
    tv, cv = col["value"]
    checks.append({"id": "M2L.collisions", "desc": col["desc"], "value": col["value"],
                   "threshold": f"treatment <= control + {COLLISION_MARGIN:.2f}",
                   "pass": tv <= cv + COLLISION_MARGIN + 1e-12})
    aud = _check(m2, "M2.audit")
    checks.append({"id": "M2L.audit", "desc": aud["desc"], "value": aud["value"], "threshold": aud["threshold"],
                   "pass": bool(aud["pass"])})

    def watch(name, treat, ctrl):
        line = WATCH_FRACTION * ctrl
        return {"id": name, "value": treat, "v8": ctrl, "watch_line": line, "flag": treat > line}

    m1_success = [r["treatment"]["success"] for r in m1_runs]
    m1_mean = sum(m1_success) / len(m1_success) if m1_success else None
    m1_tokens = [r["treatment"]["model"]["input_tokens_per_request"] for r in m1_runs]
    reported = {
        "successes": [t["success"], c["success"]],
        "mcnemar_p_one_sided": s.get("mcnemar_p_one_sided"),
        "permutation_p_one_sided": m2["tasks"].get("permutation_p_one_sided"),
        "watch": [
            watch("premature_closes_f0_scope_probe", t["closes"]["premature_probe_f0_scope"],
                  c["closes"]["premature_probe_f0_scope"]),
            watch("j5_deadlock_incidents", t["j5"]["deadlock_incidents"], c["j5"]["deadlock_incidents"]),
        ],
        "m1_checks_for_reference": [dict(x, gate=False) for x in m2["gates"]["M1"]["checks"]
                                    if x["id"] not in ("M1.net", "M1.collisions")],
        "input_tokens_per_request": {"m2": t["model"]["input_tokens_per_request"],
                                     "v8": c["model"]["input_tokens_per_request"],
                                     "m1_runs": m1_tokens,
                                     "m2_over_m1_runs": [t["model"]["input_tokens_per_request"] / x
                                                         for x in m1_tokens]},
        "collisions_grasp_filtered_official_per_episode":
            m2["gates"]["M2"]["reported"].get("collisions_grasp_filtered_official_per_episode"),
    }
    ablation = {"m1_successes": m1_success, "m1_mean": m1_mean, "m2_successes": t["success"],
                "m3_without_p1": None if m1_mean is None else t["success"] < m1_mean - ABLATION_MARGIN,
                "rule": f"M2 successes < mean(M1 runs) - {ABLATION_MARGIN} -> M3 runs F0-F5 without P1"}
    return {"verdict": "pass" if all(x["pass"] for x in checks) else "fail",
            "scope": {"pairs": m2["pairs"], "tasks": m2["tasks"]["tasks"], "lean": True,
                      "scope_ok": m2["pairs"] == 20 and m2["tasks"]["tasks"] == 20},
            "checks": checks, "reported": reported, "ablation": ablation}


def to_md(r: dict) -> str:
    lines = ["# Lean M2 gates (plan Rev 6.6)", "", f"**Verdict: {r['verdict']}** (scope ok: {r['scope']['scope_ok']})",
             "", "| gate | value | threshold | pass |", "| --- | --- | --- | --- |"]
    for x in r["checks"]:
        lines.append(f"| {x['id']} | {x['value']} | {x['threshold']} | {'yes' if x['pass'] else '**no**'} |")
    rep = r["reported"]
    lines += ["", f"Successes M2 / v8: {rep['successes']}; McNemar p {rep['mcnemar_p_one_sided']}, "
                  f"permutation p {rep['permutation_p_one_sided']} (report only).", "",
              "| watch (report only) | M2 | v8 | watch line | flag |", "| --- | --- | --- | --- | --- |"]
    for w in rep["watch"]:
        lines.append(f"| {w['id']} | {w['value']} | {w['v8']} | > {w['watch_line']} | {'FLAG' if w['flag'] else '-'} |")
    lines += ["", "| M1 check (reference only) | value | M1 threshold | would pass |", "| --- | --- | --- | --- |"]
    for x in rep["m1_checks_for_reference"]:
        lines.append(f"| {x['id']} | {x['value']} | {x['threshold']} | {x['pass']} |")
    a = r["ablation"]
    lines += ["", f"Tokens per request: {rep['input_tokens_per_request']}", "",
              f"P1 ablation: M1 runs {a['m1_successes']} (mean {a['m1_mean']}), M2 {a['m2_successes']}: "
              f"m3_without_p1 = {a['m3_without_p1']} ({a['rule']})."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m2", type=Path, required=True, help="compare.json of reham_metrics.py vs-baseline for the treatment run")
    ap.add_argument("--m1", type=Path, nargs="+", required=True, help="compare.json of the v9 F0-F5 runs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    r = evaluate(json.loads(args.m2.read_text()), [json.loads(p.read_text()) for p in args.m1])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "m2_gates.json").write_text(json.dumps(r, indent=1) + "\n")
    (args.out / "m2_gates.md").write_text(to_md(r))
    print(to_md(r))


if __name__ == "__main__":
    main()
