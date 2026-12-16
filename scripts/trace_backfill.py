"""Backfill `ranked` and `seed_ends` for oracle rows written before those fields existed (setup replay only)."""
import json, sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_replay import RecordedIK, TimedArm, load_call, make_exact  # noqa: E402
from trace_oracle import setup  # noqa: E402
from traceplan import service as S  # noqa: E402
from reham_robolab import config  # noqa: E402
config.configure("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1"))   # the replayed run: `full` before T1
out = {}
for f in sys.argv[2:]:
    for line in open(f):
        r = json.loads(line)
        if "ranked" in r or r.get("status") or "error" in r:
            continue
        req, resp0, snap = load_call(r["file"])
        snap.exact = make_exact(snap, True)
        P = S._Plan(S.TraceService({"device": "cpu"}), req, snap, TimedArm(req, snap, snap.exact),
                    RecordedIK(req.meta.get("callbacks", [])), 0.0)
        _, cands = setup(P)
        out[r["file"]] = {"ranked": [int(c.index) for c in cands],
                          "seed_ends": [int(c.index) for c in cands
                                        if c.src is not None and getattr(c.src, "p_path", None) is not None]}
json.dump(out, open(sys.argv[1], "w"))
print(len(out), "rows backfilled")
