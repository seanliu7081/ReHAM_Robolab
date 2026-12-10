#!/usr/bin/env python3
"""M1 F2 approach-speed gate, plan Rev 6.4 ("Rev 6.4 变更摘要" item 5): F2 must not be slower than v8, measured on
PAIRED PER-MOVE speed ratios.

Speed set of an arm = its arrived empty-hand _contact moves, selected by scripts/reham_metrics.py's own code: the rows of
v9_metrics.contact_metrics (per episode, with the same HDF5 inputs as v9_metrics.episode_metrics) that
v9_metrics.summarize puts in arrived_empty (reason 'arrived', hand 'empty'), i.e. the moves behind its
"arrived _contact move median speed with an empty hand".

Per move: ratio = v_F2 / v_v8 on the same move. The arm's own law keeps its MEASURED speed (v9_metrics speed_cm_s);
only the other law is modelled, with the validated segment speed model (simulate(): 1-D joint PD kp 400, kd 80,
m_eff 1.2 at 15 Hz, re-anchored lead, arrival at ep <= 2 mm and er <= 0.04 rad on 2 consecutive loop tops, rotation
cap 0.025 rad where the minimum joint margin < 0.04 rad, else 0.1 rad) on the per-step K3 / L_free / L_contact
profile reconstructed from the HDF5 joint angles (move_steps()):
  F2 move (law 'f2'):              v_F2 = measured, v_v8 = measured * model_v8 / model_F2
  v8 move without band growth:     v_v8 = measured, v_F2 = measured * model_F2 / model_v8
  v8 move with band-grown steps:   v_v8 = measured, v_F2 = model_F2 (no growth, no touch: an upper bound)
model_v8 = constant 5 mm free lead; model_F2 = the L_free(K3) profile vs the remaining distance, or L_contact(K3)
for chords < 10 mm. 'Grown' = v8's 5 -> 9 mm contact-law lead growth (classify_step). The row's ratio is computed as
model_F2 / model_v8 (or model_F2 / measured for grown moves), which equals v_F2 / v_v8 up to float rounding and is
exactly 1.0 when both laws give the same lead (F2 at its 5 mm floor).

Gate statistic (Rev 6.4.1, fixed before any M1 result was read): the MEAN over the treatment (v9) arm's moves of
the per-move TIME ratio ratio_time = T_v8 / T_v9 on the same move, T_v9 = the move's measured steps and T_v8 = the
v8 law's modelled steps on that move's geometry; the gate passes at >= 1.0 (not slower than v8). Why not the ratio
above: on an F2 move it reduces to model_F2 / model_v8, so the measured speed cancels, and L_free >= v8's 5 mm makes
it >= 1.0 by construction except on short chords; it scores the geometry of the moves, not how F2 ran (the Rev 6.3
smoke's Keyboard 273-345 took 72 steps with 15 touch steps, v8's law is modelled at 48, and it scored 1.195). Time,
not cm/s: the model's path is the chord, the measured path is the grip site's path length, so a speed ratio would
mix two path definitions; on the same move (same start and target) the speed ratio is the inverse time ratio. The
model times v8's own moves without growth to within 0.03% on average (archived v8, 20 M1 tasks: 49 moves, mean
modelled / measured steps 0.9997). The control (v8) arm's moves enter the report, not the gate: ratio_time =
T_v8 measured / T_F2 modelled there, and the F2 law it models never touches, so those rows say what F2's law would
do on v8's moves (known before M1), not how v9 ran. Reported beside the gate: the per-arm and union time-ratio
statistics, pooled time ratios, and the scaled ratio above (the Rev 6.4 first construction).

Ported from the validated M0 diagnosis diagnostics/v9_m0_20261208/smoke_diag/f2_speed (common.py, seg_table.py,
classify.py, speed_model.py, counterfactual.py; method and numbers in its notes.md sections 4 and 7) with unchanged
numerics; nothing is imported from diagnostics/. Conventions (common.py): event step s = HDF5 row s - 1 (the state
after env step s); a segment of n actions ending at event step s covers rows s-n-1 (entry) .. s-1; actions[r] is the
joint target of the env step that produced row r. Simulator truth is not used: joints, ee pose and actions only.

  python scripts/contact_speed_eval.py --treatment RUN --control RUN --tasks T1 T2 ... [--episodes 0 1 2] [--out DIR]
"""
from __future__ import annotations

import os

if __name__ == "__main__":  # CPU-only analysis
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_key, "1")

import argparse
from collections import Counter
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from reham_robolab import config, contact_leash  # noqa: E402

LAWS = ("f2", "v8")
GATE_MIN = 1.0  # mean over the v9 arm's moves of T_v8 modelled / T_v9 measured (plan Rev 6.4 item 5, Rev 6.4.1)
GATE_STATISTIC = ("mean over the treatment (v9) arm's arrived empty-hand contact moves of T_v8 / T_v9 on the same "
                  "move: v9's measured steps against the v8 law's modelled steps (> 1 = v9 faster)")

# ---- segment speed model (speed_model.py) ----
KP, KD, DT, M_EFF = 400.0, 80.0, 1.0 / 15.0, 1.2  # joint PD; m_eff fitted to the measured first step 0.84 x cruise
TOL_P_M, TOL_R_RAD, STABLE_TOPS = 0.002, 0.04, 2  # arrival: ep <= 2 mm and er <= 0.04 rad on 2 consecutive loop tops
MAX_STEPS = 600
ROT_CAP_RAD, ROT_CAP_NEAR_LIMIT_RAD, NEAR_LIMIT_MARGIN_RAD = 0.1, 0.025, 0.04
V8_LEAD_M = 0.005  # v8's free lead
CHORD_GATE_M = 0.010  # F2 (config.P_CONTACT_LEASH.chord_gate_m): shorter moves use the contact leash from the first step

# ---- reconstruction (seg_table.py) and classification (classify.py) ----
HAND_TO_SITE = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
ROT_CAPS = (ROT_CAP_RAD, ROT_CAP_NEAR_LIMIT_RAD)
FINGER = 0.04  # finger value for FK / Jacobian (common.py site_fk, jac)

BASIS_F2 = "obs F2 / model ratio"
BASIS_V8 = "obs v8 x model ratio"
BASIS_V8_GROWN = "obs v8 (grown {}) / model F2 (no growth, no touch)"

_VM = None
_PHI = {}


# =============================================================================================== v9_metrics
def metrics_module():
    """scripts/reham_metrics.py, whose code selects the speed set. Imported lazily (v9_metrics may import this module):
    the running script if it is reham_metrics.py, else the imported module, else loaded from scripts/."""
    global _VM
    if _VM is None:
        main = sys.modules.get("__main__")
        main_file = getattr(main, "__file__", None)
        if main_file and Path(main_file).resolve() == (SCRIPTS / "reham_metrics.py").resolve():
            _VM = main
        elif "reham_metrics" in sys.modules:
            _VM = sys.modules["reham_metrics"]
        else:
            spec = importlib.util.spec_from_file_location("reham_metrics", SCRIPTS / "reham_metrics.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules["reham_metrics"] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop("reham_metrics", None)
                raise
            _VM = module
    return _VM


def speed_set(contact_rows):
    """The M1 speed set from v9_metrics.contact_metrics rows: v9_metrics.summarize's arrived_empty
    (reason 'arrived', then hand 'empty'), in order."""
    arrived = [r for r in contact_rows if r["reason"] == "arrived"]
    return [r for r in arrived if r.get("hand") == "empty"]


# =============================================================================================== speed model
def phi(m):
    """Discrete 15 Hz transition of the 1-D joint-PD error state (e, v) for effective mass m."""
    if m not in _PHI:
        _PHI[m] = expm(np.array([[0.0, 1.0], [-KP / m, -KD / m]]) * DT)
    return _PHI[m]


def simulate(D, er0, Lfun, rot_cap=ROT_CAP_RAD, m=M_EFF, mr=M_EFF, tol_p=TOL_P_M, tol_r=TOL_R_RAD,
             max_steps=MAX_STEPS, first_v=0.0):
    """Re-anchored lead law on a chord D (m) with an initial rotation er0 (rad). Lfun(ep) = the lead length at the
    remaining distance ep; rot_cap = a number or a function of ep. Per step: arrival check at the loop top
    (ep <= tol_p and er <= tol_r on 2 consecutive tops), shared fraction min(1, L/ep, rot_cap/er), command =
    fraction * (ep, er), one plant step for translation and rotation. Returns (steps, path = D - final ep)."""
    rc_fun = rot_cap if callable(rot_cap) else (lambda ep, _rc=rot_cap: _rc)
    P, Pr = phi(m), phi(mr)
    x, v, r, w = 0.0, first_v, 0.0, 0.0
    stable, n = 0, 0
    while n < max_steps:
        ep, er = max(D - x, 0.0), max(er0 - r, 0.0)
        stable = stable + 1 if (ep <= tol_p and er <= tol_r) else 0
        if stable >= STABLE_TOPS:
            break
        L = Lfun(ep)
        rc = rc_fun(ep)
        frac = min(1.0, L / ep if ep > 1e-12 else 1.0, rc / er if er > 1e-12 else np.inf)
        c, cr = frac * ep, frac * er
        e1, v1 = P @ np.array([-c, v])
        x, v = x + c + e1, v1
        e1, w1 = Pr @ np.array([-cr, w])
        r, w = r + cr + e1, w1
        n += 1
    return n, D - max(D - x, 0.0)


def speed(D, er0, Lfun, **kw):
    """Modelled segment speed in cm/s (grip-site path * 15 / steps, as v9_metrics), steps, path."""
    n, path = simulate(D, er0, Lfun, **kw)
    return 100.0 * 15.0 * path / max(n, 1), n, path


def const(L):
    return lambda ep: L


def rotcap_from_steps(steps):
    """Rotation cap vs the remaining distance: 0.025 rad where the step's min joint margin < 0.04 rad, else 0.1."""
    eps = np.array([s["ep"] for s in steps])
    rc = np.array([ROT_CAP_NEAR_LIMIT_RAD if s["jmargin"] < NEAR_LIMIT_MARGIN_RAD else ROT_CAP_RAD for s in steps])
    order = np.argsort(eps)
    eps, rc = eps[order], rc[order]
    return lambda ep: float(rc[min(np.searchsorted(eps, ep), len(eps) - 1)])


def profile_from_steps(steps, key="Lf"):
    """Lead length (step field `key`: 'Lf' = L_free, 'Lc' = L_contact) vs the remaining distance, interpolated."""
    eps = np.array([s["ep"] for s in steps])
    Ls = np.array([s[key] for s in steps])
    order = np.argsort(eps)
    eps, Ls = eps[order], Ls[order]
    return lambda ep: float(np.interp(ep, eps, Ls))


def move_models(steps, chord, rot0):
    """(model_F2 cm/s, steps, model_v8 cm/s, steps) on one move's geometry (counterfactual.py models())."""
    rc = rotcap_from_steps(steps)
    f2_fun = profile_from_steps(steps, "Lc" if chord < CHORD_GATE_M else "Lf")
    vf, nf, _ = speed(chord, rot0, f2_fun, rot_cap=rc)
    v8, n8, _ = speed(chord, rot0, const(V8_LEAD_M), rot_cap=rc)
    return vf, nf, v8, n8


# =============================================================================================== classification
def classify_step(st, law):
    """Class of one step's commanded lead (reconstructed from the HDF5 actions). F2: settle / free / contact / rotcap /
    other; v8: settle / free5 / grown (lead > 5.2 mm: the band-grown contact law) / rotcap / other."""
    lead, ep, Lf, Lc, rot = st["lead"], st["ep"], st["Lf"], st["Lc"], st["lead_rot"]

    def tol(x):
        return max(1e-4, 0.04 * x)

    rotcap = any(abs(rot - c) <= 0.03 * c for c in ROT_CAPS)
    if law == "f2":
        if abs(lead - ep) <= max(5e-5, 0.03 * ep) and ep <= Lf * 1.03:
            return "settle"
        if abs(lead - Lf) <= tol(Lf):
            return "free"
        if abs(lead - Lc) <= tol(Lc) and lead < ep:
            return "contact"
        if rotcap and lead < min(Lf, ep):
            return "rotcap"
        return "other"
    if abs(lead - ep) <= max(5e-5, 0.03 * ep) and ep <= 0.00515:
        return "settle"
    if abs(lead - 0.005) <= 2e-4:
        return "free5"
    if lead > 0.0052:
        return "grown"
    if rotcap and lead < min(0.005, ep):
        return "rotcap"
    return "other"


# =============================================================================================== episode data
def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


@lru_cache(maxsize=8)
def _results_cached(run):
    path = Path(run) / "merged" / "episode_results.jsonl"
    return tuple(_read_jsonl(path)) if path.exists() else ()


def _results(run):
    return _results_cached(str(Path(run).resolve()))


def _ep_dir(slot, ep):
    d = slot / f"reham_ep{ep}"
    return d if d.exists() else slot / f"v3_trace_ep{ep}"


def episodes_of(run, task):
    """Episode indices of `task` in a run: merged/episode_results.jsonl, else the slots' episode folders."""
    eps = sorted({int(r["episode"]) for r in _results(run) if r.get("env_name") == task})
    if eps:
        return eps
    slot = Path(run) / "slots" / task / task
    found = set()
    for prefix in ("reham_ep", "v3_trace_ep"):
        for p in slot.glob(f"{prefix}*"):
            if p.is_dir() and p.name[len(prefix):].isdigit():
                found.add(int(p.name[len(prefix):]))
    return sorted(found)


def load_episode(run, task, ep=0):
    """events.jsonl, HDF5 joints / ee pose / actions / initial joints (merged/<task>/run_<ep>.hdf5, else the slot's
    copy) of one episode; demo index = the results row's env_id (0 if absent), as reham_metrics.episode_metrics."""
    import h5py

    run = Path(run)
    events = _read_jsonl(_ep_dir(run / "slots" / task / task, ep) / "events.jsonl")
    h5 = run / "merged" / task / f"run_{ep}.hdf5"
    if not h5.exists():
        h5 = run / "slots" / task / task / f"run_{ep}.hdf5"
    env_id = next((int(r.get("env_id", 0)) for r in _results(run)
                   if r.get("env_name") == task and int(r["episode"]) == int(ep)), 0)
    with h5py.File(h5, "r") as fh:
        d = fh[f"data/demo_{env_id}"]
        out = dict(joints=d["states/articulation/robot/joint_position"][:],
                   position=d["ee_pose/position"][:], orientation=d["ee_pose/orientation"][:],
                   actions=d["actions"][:], init_q=d["initial_state/articulation/robot/joint_position"][0])
    out.update(task=task, episode=int(ep), events=events, hdf5=str(h5))
    return out


def episode_speed_set(vm, data):
    """(speed-set rows, segments) of one episode with v9_metrics' code and inputs (episode_metrics: site_step_lengths
    from the HDF5 ee pose; open_at = finger opening at HDF5 row step - 1). Each speed-set row is matched to its
    segment record and v3_segment_end event by (end step, actions)."""
    events = data["events"]
    step_len = vm.site_step_lengths(data["position"], data["orientation"])
    model = vm.robot_model()
    fq = data["joints"][:, 7]

    def opening_mm(theta):
        return 1000.0 * np.asarray(model.opening_from_theta(theta), float)

    def open_at(step):  # v9_metrics.episode_metrics.open_at
        return float(opening_mm(fq[min(max(int(step) - 1, 0), len(fq) - 1)])) if len(fq) else None

    rows = speed_set(vm.contact_metrics(events, step_len, open_at)["rows"])
    if not rows:
        return [], []
    records = vm.segment_records(events, open_at)
    ends = [e for e in events if e["event"] == "v3_segment_end"]
    if len(records) != len(ends):
        raise ValueError(f"{data['task']} ep {data['episode']}: {len(records)} segment records vs {len(ends)} ends")
    index = {}
    for rec, end in zip(records, ends):
        if rec["actions"] > 0:
            index.setdefault((rec["end"], rec["actions"]), []).append((rec, end))
    segs = []
    for row in rows:
        hits = index.get((row["step"], row["steps"]), [])
        if len(hits) != 1:
            raise ValueError(f"{data['task']} ep {data['episode']}: speed-set row end {row['step']} "
                             f"({row['steps']} actions) matches {len(hits)} segments")
        segs.append(hits[0])
    return rows, segs


def episode_geometry(data, rm):
    """FK / Jacobian over the whole episode (seg_table.py). Array index i = HDF5 row i - 1; index 0 = the initial
    state (before env step 1). ps/Rs: grip-site pose of the measured joints; pc/Rc: of the commanded joint targets."""
    joints = np.asarray(data["joints"]).astype(float)
    actions = np.asarray(data["actions"]).astype(float)
    J = np.vstack([np.asarray(data["init_q"]).astype(float)[None], joints])
    A = np.vstack([np.full((1, actions.shape[1]), np.nan), actions])

    def site_fk(q7):
        q7 = np.atleast_2d(np.asarray(q7, float))[:, :7]
        return rm.site_pose(rm.full_q(q7, FINGER))

    Rs, ps = site_fk(J[:, :7])
    Rc, pc = site_fk(np.nan_to_num(A[:, :7]))
    Jall = rm.jacobian(rm.full_q(np.atleast_2d(J[:, :7]), FINGER))
    return dict(J=J, Rs=Rs, ps=ps, Rc=Rc, pc=pc, Jall=Jall, lim=rm.limits[:7], nrow=len(data["position"]))


def _quat_mat(q):
    w, x, y, z = q
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _rotvec(Rt, Rc):
    return Rotation.from_matrix(Rt @ Rc.T).as_rotvec()


def move_steps(geom, start, end, cand):
    """Per-step reconstruction of one move (seg_table.py): action rows r = start .. end-1, the state before at index r.
    Target = the chosen candidate's xyz (relative to the start site for move_relative / approach) and orientation
    (quaternion_wxyz @ HAND_TO_SITE; none = keep). Per step: remaining distance ep and rotation er, commanded lead
    |FK_site(actions[r]) - site| and rotation, K3 / L_free / L_contact along the unit remaining chord, min joint
    margin. Returns (steps, chord m, rotation rad)."""
    ps, Rs, pc, Rc, Jall, J, lim = (geom[k] for k in ("ps", "Rs", "pc", "Rc", "Jall", "J", "lim"))
    p0, R0 = ps[start], Rs[start]
    tgt = np.asarray(cand["xyz_m"], float) if cand.get("xyz_m") is not None else p0.copy()
    if cand.get("skill") in ("move_relative", "approach") and cand.get("xyz_m") is not None:
        tgt = p0 + tgt
    Rg = R0 if cand.get("quaternion_wxyz") is None else _quat_mat(cand["quaternion_wxyz"]) @ HAND_TO_SITE
    chord = float(np.linalg.norm(tgt - p0))
    rot0 = float(np.linalg.norm(_rotvec(Rg, R0)))
    steps = []
    for r in range(start, end):
        p, Rcur = ps[r], Rs[r]
        dp = tgt - p
        epv = float(np.linalg.norm(dp))
        u = dp / epv if epv > 1e-9 else (tgt - p0) / max(chord, 1e-9)
        Lf, Lc = contact_leash.leash_lengths(Jall[r], u)
        steps.append(dict(r=r, ep=epv, er=float(np.linalg.norm(_rotvec(Rg, Rcur))),
                          lead=float(np.linalg.norm(pc[r + 1] - p)),
                          lead_rot=float(np.linalg.norm(_rotvec(Rc[r + 1], Rcur))),
                          move=float(np.linalg.norm(ps[r + 1] - ps[r])), K3=contact_leash.k_force(Jall[r], u),
                          Lf=Lf, Lc=Lc,
                          jmargin=float(np.min(np.minimum(J[r, :7] - lim[:, 0], lim[:, 1] - J[r, :7])))))
    return steps, chord, rot0


# =============================================================================================== rows
def move_row(law, measured, steps, chord, rot0, n_measured=None):
    """Per-move speeds under both laws and the ratio (counterfactual.py run()); see the module docstring.
    n_measured = the move's measured steps (default len(steps)); ratio_time = T_v8 / T_F2 with the arm's own law
    measured and the other law modelled (Rev 6.4.1 gate); 1.0 when the laws coincide (no modelled path)."""
    vf, nf, v8, n8 = move_models(steps, chord, rot0)
    n_meas = max(int(len(steps) if n_measured is None else n_measured), 1)
    cls = dict(Counter(classify_step(x, law) for x in steps))
    grown = cls.get("grown", 0) if law == "v8" else 0
    degenerate = vf == 0.0 and v8 == 0.0  # zero modelled path under both laws (no chord): the laws coincide
    if law == "f2":
        v_f2, v_v8 = measured, (measured if degenerate else measured * v8 / vf)
        ratio, basis, kind = (1.0 if degenerate else vf / v8), BASIS_F2, "f2"
    elif grown:
        v_v8, v_f2 = measured, vf
        ratio, basis, kind = vf / measured, BASIS_V8_GROWN.format(grown), "v8_grown"
    else:
        v_v8, v_f2 = measured, (measured if degenerate else measured * vf / v8)
        ratio, basis, kind = (1.0 if degenerate else vf / v8), BASIS_V8, "v8"
    t_other = n_meas if degenerate else (n8 if law == "f2" else nf)  # the other law's modelled steps
    ratio_time = 1.0 if degenerate else (t_other / n_meas if law == "f2" else n_meas / t_other)
    return dict(chord_mm=1e3 * chord, rot=rot0, n_steps=len(steps), n_measured=n_meas, t_other_model=int(t_other),
                ratio_time=float(ratio_time), model_capped=bool(max(nf, n8) >= MAX_STEPS),
                K3_med=float(np.median([x["K3"] for x in steps])),
                Lf_med_mm=1e3 * float(np.median([x["Lf"] for x in steps])),
                model_f2=float(vf), model_v8=float(v8), model_ratio=(1.0 if degenerate else float(vf / v8)),
                n_f2=int(nf), n_v8=int(n8), measured=float(measured), v_f2=float(v_f2), v_v8=float(v_v8),
                ratio=float(ratio), basis=basis, kind=kind, grown_steps=int(grown), short=bool(chord < CHORD_GATE_M),
                zero_chord=bool(degenerate), cls=cls)


def episode_rows(run, task, law, ep=0, metrics=None):
    """One row per move of the episode's speed set (v9_metrics' arrived empty-hand _contact moves). metrics = the
    v9_metrics module to use (default metrics_module())."""
    if law not in LAWS:
        raise ValueError(f"law must be one of {LAWS}, got {law!r}")
    vm = metrics if metrics is not None else metrics_module()
    data = load_episode(run, task, ep)
    rows, segs = episode_speed_set(vm, data)
    if not rows:
        return []
    geom = episode_geometry(data, vm.robot_model())
    out = []
    for row, (rec, end_event) in zip(rows, segs):
        start, end = int(rec["start"]), int(rec["end"])
        if start < 0 or end > geom["nrow"] or end <= start:
            raise ValueError(f"{task} ep {ep}: move {start}-{end} outside the HDF5 rows (0..{geom['nrow']})")
        cand = vm.chosen_candidate(end_event)
        steps, chord, rot0 = move_steps(geom, start, end, cand)
        r = dict(run=str(run), task=task, episode=int(ep), law=law, start=start, end=end, n=int(row["steps"]),
                 aligned=end - start == int(row["steps"]), skill=row.get("skill"),
                 f2_logged=row.get("f2_L_free_mm") is not None, f2_short=row.get("f2_short"))
        r.update(move_row(law, float(row["speed_cm_s"]), steps, chord, rot0, n_measured=int(row["steps"])))
        out.append(r)
    return out


def arm_rows(run_root, tasks, law, episodes=(0,), metrics=None):
    """Rows of one arm: every move in the M1 speed set of the given tasks and episodes (None = every episode of the
    task in the run), with the arm's law ('f2' for v9 F2 runs, 'v8' for v8 runs) measured and the other modelled.
    metrics = the v9_metrics module to use (default metrics_module(); pass it when calling from v9_metrics)."""
    if law not in LAWS:
        raise ValueError(f"law must be one of {LAWS}, got {law!r}")
    out = []
    for task in tasks:
        for ep in (episodes_of(run_root, task) if episodes is None else episodes):
            out += episode_rows(run_root, task, law, int(ep), metrics)
    return out


# =============================================================================================== summary
def _stats(ratios):
    a = np.asarray(list(ratios), float)
    if a.size == 0:
        return dict(n=0, mean=None, median=None, p10=None, p90=None, share_below_1=None)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)), p10=float(np.percentile(a, 10)),
                p90=float(np.percentile(a, 90)), share_below_1=float(np.mean(a < 1.0)))


def _arm_detail(rows):
    out = _stats(r["ratio"] for r in rows)
    if rows:
        f2 = np.array([r["v_f2"] for r in rows])
        v8 = np.array([r["v_v8"] for r in rows])
        out.update(median_v_f2=float(np.median(f2)), median_v_v8=float(np.median(v8)),
                   ratio_of_medians=float(np.median(f2) / np.median(v8)), pooled_ratio=float(f2.mean() / v8.mean()))
    out.update(tasks=len({r["task"] for r in rows}), episodes=len({(r["run"], r["task"], r["episode"]) for r in rows}),
               kinds=dict(Counter(r["kind"] for r in rows)),
               grown=sum(r["grown_steps"] > 0 for r in rows), short=sum(r["short"] for r in rows),
               zero_chord=sum(r["zero_chord"] for r in rows), misaligned=sum(not r.get("aligned", True) for r in rows),
               f2_not_logged=sum(r["law"] == "f2" and not r["f2_logged"] for r in rows))
    return out


def _time_detail(rows, law):
    """Per-move time-ratio statistics of one arm (or both: law None), plus the pooled time ratio: total T_v8 / total
    T_F2 with each move's own law measured and the other modelled."""
    out = _stats(r["ratio_time"] for r in rows)
    if rows:
        f2 = sum(r["n_measured"] if r["law"] == "f2" else r["t_other_model"] for r in rows)
        v8 = sum(r["t_other_model"] if r["law"] == "f2" else r["n_measured"] for r in rows)
        out.update(pooled_time_ratio=float(v8 / f2) if f2 else None, steps_f2=int(f2), steps_v8=int(v8))
    out.update(model_capped=sum(bool(r.get("model_capped")) for r in rows), law=law)
    return out


def summarize(treatment_rows, control_rows):
    """Gate summary (Rev 6.4.1): gate_value = mean over the treatment arm's moves of ratio_time (T_v8 modelled /
    T_v9 measured), gate_pass = gate_value >= 1.0 (False without any treatment move). 'time' gives the time-ratio
    statistics per arm and over the union; 'scaled' the Rev 6.4 first construction (per-move model_F2 / model_v8
    with the measured speed cancelled, union of both arms; report-only); 'arms' per-arm detail of that ratio:
    percentiles, medians of v_F2 and v_v8 and their ratio, pooled ratio (mean v_F2 / mean v_v8), counts."""
    t, c = _stats(r["ratio"] for r in treatment_rows), _stats(r["ratio"] for r in control_rows)
    u = _stats([r["ratio"] for r in treatment_rows] + [r["ratio"] for r in control_rows])
    tt = _time_detail(treatment_rows, "f2")
    return dict(statistic=GATE_STATISTIC, threshold=GATE_MIN, gate_value=tt["mean"],
                gate_pass=bool(tt["mean"] is not None and tt["mean"] >= GATE_MIN),
                n_treatment=t["n"], n_control=c["n"],
                time=dict(treatment=tt, control=_time_detail(control_rows, "v8"),
                          union=_time_detail(list(treatment_rows) + list(control_rows), None)),
                scaled=dict(mean_ratio=u["mean"], median_ratio=u["median"], p10=u["p10"], p90=u["p90"],
                            share_below_1=u["share_below_1"], n=u["n"], treatment_mean=t["mean"],
                            treatment_median=t["median"], control_mean=c["mean"], control_median=c["median"],
                            note="Rev 6.4 first construction, report-only: per-move model_F2 / model_v8 (measured "
                                 "speed cancelled; model_F2 / measured for band-grown v8 moves), union of both arms"),
                arms=dict(treatment=_arm_detail(treatment_rows), control=_arm_detail(control_rows)),
                f2_params={k: getattr(config.P_CONTACT_LEASH, k) for k in
                           ("kp", "lam", "L_cap_m", "L_floor_m", "F_impact_N", "L_contact_cap_m", "F_steady_N",
                            "chord_gate_m")})


# =============================================================================================== CLI
def _f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def format_summary(s):
    tt, ct, ut, sc = s["time"]["treatment"], s["time"]["control"], s["time"]["union"], s["scaled"]
    lines = [f"M1 F2 speed gate (Rev 6.4.1): mean over the v9 arm's {s['n_treatment']} moves of T_v8 model / T_v9 "
             f"measured = {_f(s['gate_value'], 4)} (>= {s['threshold']:.2f}: {'PASS' if s['gate_pass'] else 'FAIL'})"]
    for name, x in (("treatment", tt), ("control", ct), ("union", ut)):
        lines.append(f"  time ratio, {name}: n {x['n']}, mean {_f(x['mean'], 4)}, median {_f(x['median'], 4)}, p10 "
                     f"{_f(x['p10'], 4)}, p90 {_f(x['p90'], 4)}, share < 1.0 {_f(x['share_below_1'], 4)}, pooled "
                     f"{_f(x.get('pooled_time_ratio'), 4)}, model capped {x['model_capped']}")
    lines.append(f"  scaled ratio (Rev 6.4 first construction, report-only): union mean {_f(sc['mean_ratio'], 4)} "
                 f"(n {sc['n']}), median {_f(sc['median_ratio'], 4)}, p10 {_f(sc['p10'], 4)}, p90 {_f(sc['p90'], 4)}, "
                 f"share < 1.0 {_f(sc['share_below_1'], 4)}")
    for arm in ("treatment", "control"):
        a = s["arms"][arm]
        lines.append(f"  scaled, {arm}: n {a['n']} in {a['tasks']} tasks / {a['episodes']} episodes; mean "
                     f"{_f(a['mean'], 4)}, "
                     f"median {_f(a['median'], 4)}, p10 {_f(a['p10'], 4)}, p90 {_f(a['p90'], 4)}, share < 1.0 "
                     f"{_f(a['share_below_1'], 4)}; medians v_F2 {_f(a.get('median_v_f2'))} / v_v8 "
                     f"{_f(a.get('median_v_v8'))} = {_f(a.get('ratio_of_medians'), 4)}; pooled "
                     f"{_f(a.get('pooled_ratio'), 4)}; grown {a['grown']}, short {a['short']}, zero chord "
                     f"{a['zero_chord']}, F2 not logged {a['f2_not_logged']}, start != end - steps {a['misaligned']}")
    return "\n".join(lines)


def format_rows(rows):
    out = []
    for r in sorted(rows, key=lambda r: (r["ratio_time"], r["task"], r["episode"], r["start"])):
        out.append(f"  {r['task'][:12]:12s} ep{r['episode']} {r['start']:5d}-{r['end']:<5d} chord {r['chord_mm']:5.1f} "
                   f"rot {r['rot']:4.2f} K3 {r['K3_med']:6.0f} Lf {r['Lf_med_mm']:4.2f} F2 {r['v_f2']:5.3f} "
                   f"v8 {r['v_v8']:5.3f} ratio {r['ratio']:5.3f} (model {r['model_ratio']:.3f}, n {r['n_f2']}/"
                   f"{r['n_v8']}) time {r['ratio_time']:5.3f} (measured {r['n_measured']}) {r['basis']} {r['cls']}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--treatment", nargs="*", default=[], help="v9 F2 run directories (law f2)")
    ap.add_argument("--control", nargs="*", default=[], help="v8 run directories (law v8)")
    ap.add_argument("--tasks", nargs="*", default=None, help="task names (default: v9_metrics.M1_TASKS)")
    ap.add_argument("--episodes", nargs="*", default=["0"], help="episode indices, or 'all' (default: 0)")
    ap.add_argument("--out", default=None, help="directory for summary.json and rows.json")
    ap.add_argument("--rows", action="store_true", help="also print every per-move row")
    a = ap.parse_args(argv)
    if not a.treatment and not a.control:
        ap.error("give --treatment and/or --control")
    tasks = list(a.tasks) if a.tasks else list(metrics_module().M1_TASKS)
    episodes = None if [e.lower() for e in a.episodes] == ["all"] else tuple(int(e) for e in a.episodes)
    treat = [r for run in a.treatment for r in arm_rows(run, tasks, "f2", episodes)]
    ctrl = [r for run in a.control for r in arm_rows(run, tasks, "v8", episodes)]
    s = summarize(treat, ctrl)
    print(format_summary(s))
    if a.rows:
        for name, rows in (("treatment", treat), ("control", ctrl)):
            print(f"== {name} rows (ascending ratio)")
            print(format_rows(rows))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        inputs = dict(treatment=a.treatment, control=a.control, tasks=tasks,
                      episodes=None if episodes is None else list(episodes))
        (out / "summary.json").write_text(json.dumps(dict(inputs=inputs, summary=s), indent=1))
        (out / "rows.json").write_text(json.dumps(dict(inputs=inputs, treatment=treat, control=ctrl), indent=1))
        print("wrote", out / "summary.json", out / "rows.json")
    return s


if __name__ == "__main__":
    main()
