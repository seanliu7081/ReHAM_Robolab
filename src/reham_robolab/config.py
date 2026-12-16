"""ReHAM RoboLab execution harness modes, feature switches, and frozen physical parameters.

One process-wide configuration. `eval_robolab.py` calls `configure()` once per simulator process
before building the harness; unit tests call `configure()` directly and `tests/conftest.py` resets
it after every test.

Preset modes (`--mode`):
  - `baseline`: base ReHAM + TRACE execution harness (all optional feature switches off).
  - `execution`: enables all six execution & perception upgrades (`close_gate`, `self_clearance`,
    `contact_leash`, `standoff_relay`, `thin_attach`, `limit_escape`) with byte-identical prompt
    and request schema to `baseline`.
  - `full`: enables all execution upgrades plus `protocol_feedback`, `finish_review` and `trace_search`.
    `trace_search` (T1) joined `full` on 2026-12-11, after its live check (runs/robolab22_t1_seed0), and
    `finish_review` (P2) joined it after Stage 2 (2026-12-11); runs of `full` made before those dates (e.g.
    runs/robolab120_full_seed0) are the `--features` sets without them.

Switches outside every preset until their live checks pass (`--features` only): `limit_escape_v2` (F6),
`trace_margins` (T2), `self_collision_escape` (F7), `zone_guard_align` (F8) and `limit_pin_escape` (F9). Their
parameters enter params() only when they are on, so the hash of every preset and of every earlier `--features` set is
unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

# Canonical internal feature keys (kept for params_hash & archived manifest compatibility)
FLAGS = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1", "WO", "WP", "WR", "T2", "F7", "F8", "F9")
FEATURE_NAMES = {
    "F0": "close_gate",
    "F1": "self_clearance",
    "F2": "contact_leash",
    "F3": "standoff_relay",
    "F4": "thin_attach",
    "F5": "limit_escape",
    "F6": "limit_escape_v2",
    "P1": "protocol_feedback",
    "P2": "finish_review",
    "T1": "trace_search",
    "WO": "observe_wrist_load",
    "WP": "persistent_wrist_load",
    "WR": "adaptive_wrist_load",
    "T2": "trace_margins",
    "F7": "self_collision_escape",
    "F8": "zone_guard_align",
    "F9": "limit_pin_escape",
}
FEATURES = tuple(FEATURE_NAMES[f] for f in FLAGS)
_FLAG_ALIASES = {
    **{k.lower(): k for k in FLAGS},
    **{name.lower(): k for k, name in FEATURE_NAMES.items()},
}
MODES = {
    "baseline": ("v8", ()),
    "execution": ("v9", ("F0", "F1", "F2", "F3", "F4", "F5")),
    # T1 joined full after its live check (2026-12-11); P2 joined after Stage 2 and the P2-2/P2-3/P2-4 fixes (user
    # approval 2026-12-11). The full runs before each are the --features set without it (hashes befbab08 before P2).
    "full": ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1", "P2", "T1")),
}
IMPLEMENTED = frozenset(FLAGS)
VERSIONS = ("v8", "v9")


@dataclass(frozen=True)
class CloseGateParams:
    """Parameters for `close_gate` (anti-premature close back-off and lift probe)."""
    dg_move_m: float = 0.0015
    n_detect: int = 6
    n_relief: int = 10
    clearance_m: float = 0.002
    lag_steps: int = 3
    retreat_lead_m: float = 0.005
    probe_rise_m: float = 0.002
    probe_drop_m: float = 0.0015
    rise_cap_m: float = 0.020


@dataclass(frozen=True)
class SelfClearanceParams:
    """Parameters for `self_clearance` (self-occlusion prior fix, base exemption, joint-speed retiming)."""
    offtable_occ_dz_m: float = 0.02
    free_ray_dz_m: float = 0.15
    r_mount_m: float = 0.40
    qd_max: tuple = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)


@dataclass(frozen=True)
class ContactLeashParams:
    """Parameters for `contact_leash` (stiffness-bounded empty-hand contact approach and kinematic touch)."""
    kp: float = 400.0
    lam: float = 0.025
    tau_lead_s: float = 0.20
    v_free: float = 0.08
    a_dec: float = 0.25
    L_cap_m: float = 0.006
    L_floor_m: float = 0.005
    F_impact_N: float = 40.0
    touch_ratio: float = 0.5
    touch_min_pred_m: float = 0.0005
    chord_gate_m: float = 0.010
    constrained_steps: int = 2
    L_contact_cap_m: float = 0.005
    F_steady_N: float = 22.0
    lateral_cap_m: float = 0.004
    physics_substeps: int = 8


@dataclass(frozen=True)
class StandoffRelayParams:
    """Parameters for `standoff_relay` (bounded axial contact relay after a certified TRACE standoff)."""
    max_span_m: float = 0.08
    eps_relay_m: float = 0.005


@dataclass(frozen=True)
class ThinAttachParams:
    """Parameters for `thin_attach` (proprioceptive thin-object grasp certification and handover)."""
    thin_gap_m: float = 0.002
    hold_deficit_rad: float = 1.0e-5
    lift_m: float = 0.010
    release_deficit_rad: float = 1.0e-5
    release_readings: int = 5


@dataclass(frozen=True)
class LimitEscapeParams:
    """Parameters for `limit_escape` (unidirectional joint-limit release, inward escape, upright-first wrist)."""
    near_limit_rad: float = 0.002
    release_floor_rad: float = 1e-4
    other_joint_margin_rad: float = 0.010
    brake_target_offset_rad: float = 0.002
    bias_trigger_rad: float = 5e-4
    inward_bias_rad: float = 0.008
    trace_start_relief_rad: float = 5e-4


@dataclass(frozen=True)
class ProtocolFeedbackParams:
    """Parameters for `protocol_feedback` (native ranging, anchors, structured feedback, compaction)."""
    anchors_max: int = 8
    anchor_decimals: int = 3
    measure_decimals: int = 4
    direction_decimals: int = 2
    grow_radius_m: float = 0.12
    grow_min_height_m: float = 0.004


@dataclass(frozen=True)
class TraceSearchParams:
    """Parameters for `trace_search` (TRACE search budget: one search per distinct end pose, planner seeds first,
    one clock for the whole trace request; analysis/reham_search_budget_20261210/PLAN.md, Steps 2-6)."""
    budget_ms: float = 10000.0      # the trace request's whole call: setup, straight lines, seeds, search, certificate
    seeds: int = 2                  # search seeds per pose: the straight line and one A* corridor
    posture_retry: int = 2          # more postures arm-checked on a pose's first path that passes the dense check
    start_slack: float = 0.8        # a pose starts only if start_slack x the previous pose's time is left


@dataclass(frozen=True)
class FinishReviewParams:
    """Parameters for `finish_review` (P2: whole-object held height, clear-view retract before the settle review,
    structured finish checklist, lift clearance for lifted / held end states). Analysis: analysis/reham_p1p2_20261211
    (premature finishes of the T1 full run; Stage-1 verification fixes B2-B4 in stage1/verify/VERIFY.md)."""
    lift_clear_m: float = 0.12          # protocol guidance: a lifted object's whole lowest point above its support
    cluster_link_m: float = 0.012       # whole-object RGB-D cluster: linking distance (pad component: 8 mm)
    cluster_seed_margin_m: float = 0.012  # ... and seed margin around the pads (pad component: 8 mm)
    retract_m: float = 0.11             # clear-view rise of an open hand on a tentative finish (straight up)
    retract_low_m: float = 0.20         # the hand counts as low below this grip-site height above the visual table
    retract_near_m: float = 0.06        # ... and as near when observed non-robot surface is this close to the fingers
    retract_open_min_m: float = 0.075   # rise only with the fingers at least this open (nothing wedged between them)
    retract_steps_left: int = 90        # rise only when this many steps remain beyond the settle hold (Stage-1b
                                        # verification P2-2: the live rise took 65 steps; 60 could cut the hold)
    slab_margin_m: float = 0.004        # no rise while observed surface lies between the open pads: the slab between
    slab_face_inset_m: float = 0.003    # the pads' inner faces (inset), widened by the margin across and along the
    slab_min_points: int = 5            # pads, holding at least this many 4 mm voxels (a wedged object would rise)
    closed_empty_gap_m: float = 0.002   # held_object_lowest only for a real hold: fingers stopped above v8's shut gap


@dataclass(frozen=True)
class LimitEscapeV2Params:
    """Parameters for `limit_escape_v2` (F6: the 2-15 mrad joint-limit dead zone of F5, orientation release of
    move_relative with a null quaternion, de-stacked TRACE joint margin with a monotonic retreat, payload cache across
    camera occlusion)."""
    band_rad: float = 0.015             # brake posture: joints this close to a limit ask to move inward (F5: 2 mrad)
    inward_step_rad: float = 0.002      # ... by this much per step (F5's brake offset, v8's 10-22 mrad recentring)
    recenter_rad: float = 0.020         # ... up to this margin
    release_band_rad: float = 0.015     # orientation release: a joint this close that the nominal step drives closer
    release_step_rad: float = 0.001     # ... is turned inward by this much per step through the hand's rotation
    release_rot_max_rad: float = 0.30   # ... while the hand stays within this of the segment-entry orientation
    rollout_limit_margin_rad: float = 0.010  # TRACE rollout clip margin (v8: 0.02)
    at_limit_rad: float = 0.004         # certificate margin above the clip (v8: 0.01): 14 mrad in all (v8: 30 mrad)
    retreat_gain_rad: float = 0.003     # a retreat may end inside 14 mrad when each such joint gains this much


@dataclass(frozen=True)
class TraceMarginsParams:
    """Parameters for `trace_margins` (T2: one near-miss retry of a failed TRACE planning flow at tier 2; the first
    attempt keeps every live value). Tier 2 = the guard / plane / perception / tube0 ladder, payload cover and limits
    below; the rest of the ladder (tube_k, v_min, tube_w, w_min, the other plane distances) stays live. Calibration:
    analysis/reham_p1p2_20261211/t2_replay/RECOMMENDATION.md (offline replay of T1's 548 transit requests)."""
    guard_arm_m: float = 0.006          # guard distances per body group (live: arm .010, palm .008, finger .005,
    guard_palm_m: float = 0.005         # link .010, payload .005)
    guard_finger_m: float = 0.004
    guard_link_m: float = 0.006
    guard_payload_m: float = 0.0025
    plane_arm_m: float = 0.009          # table-plane guard distances (live .015 each)
    plane_link_m: float = 0.009
    perception_m: float = 0.003         # live .005
    tube0_m: float = 0.004              # tracking tube at rest (live .008); the retried path executes in this tube
    payload_voxel_m: float = 0.012      # payload cover voxel (live .015) ...
    payload_min_radius_m: float = 0.005  # ... and minimum sphere radius (live .009)
    v_max: float = 0.20                 # retried paths, holding or not (live holding values: they keep the end
    a_max: float = 0.25                 # overshoot inside the 4 mm tube)


@dataclass(frozen=True)
class SelfCollisionEscapeParams:
    """Parameters for `self_collision_escape` (F7: directional release of the self-collision band, one-step look-ahead
    with scale-or-stop, gated null-space relief (built, off by default), TRACE self term, escape feedback). Distances
    are the guard's d12 (12 mm samples; `d12 < band_m` is `DroidSelfCollisionCheck.check()`) unless named fine (the
    calibrated 3 mm metric, `fine_distance`). Calibration: analysis/reham_chassis_20261211/design (PLAN.md rev 2 step
    1, F7_DESIGN.md 2.2, DECISIONS.md D1 revised and D27: inside the zone a step is allowed iff its d12 stays >= the
    segment-entry d12 - noise_m and >= floor_m, or is no worse than the plain coast within eps_m)."""
    band_m: float = 0.004               # the existing self-collision band (check()'s 4 mm)
    zone_m: float = 0.0055              # protected zone = band + 1.5 mm (preview error + one coast step)
    eps_m: float = 1e-4                 # "decreasing / better than coasting" tolerance
    min_scale: float = 0.25             # scale-or-stop: a step scaled below 25 % is stopped
    scale_iters: int = 5                # bisection on the step fraction (1/32)
    fine_spacing_m: float = 0.003       # fine metric: 3 mm samples (calibrated sampler, rng 7 per body)
    fine_slack_m: float = 0.0045        # fine pair rule: sphere lower bound < d12 + slack
    dir_eps_m: float = 2e-5             # directional value g . (q_pred - q_plain): logged only since D27
    dir_pair_window_m: float = 0.001    # ... on every refined pair within 1 mm of the fine minimum
    dip_m: float = 0.0005               # (pre-D27 fine reference allowance; no contact rule uses it since D27)
    noise_m: float = 0.0003             # preview / measurement noise: entry clearance minus noise (D27.3)
    floor_m: float = 0.001              # the user's hard floor on d12 (unless the plain coast goes there)
    relief_rad: float = 0.0             # null-space relief inside the zone, moving skills only: built, off by
                                        # default (DECISIONS D1 revised); > 0 enables it
    relief_cap_m: float = 0.001         # relief-induced arm-sample motion per step
    relief_patience: int = 8            # ReliefRatchet: relieved steps without fine progress before relief stops
    relief_scene_tol_m: float = 0.0005  # relief gate scene clause (= _contact_obstacle's tolerance)
    relief_joint_band_rad: float = 0.015  # relief gate joint clause (= the zero-gap brake trigger)
    resid_alpha: float = 0.3            # EMA weight of the holding-hand wrist residual
    resid_joints: tuple = (5, 6, 7)     # joints (1-based) whose load compensation is clipped
    sweep_n: int = 5                    # finger openings checked from the current to the reachable target
    trace_need_m: float = 0.0045        # TRACE mid-path self need (band + 0.5 mm)
    trace_end_m: float = 0.0055         # TRACE final-sample self need (= zone_m)
    trace_dip_m: float = 0.0005         # TRACE start-relief ratchet allowance on the fine metric
    trace_relief_max: int = 32          # (pre-D33 fine subsample size; no longer read: since DECISIONS D33 every
                                        # relief sample gets the fine metric)
    trace_cap_m: float = 0.006          # distance_many cap of the TRACE self term
    ik_prefer: bool = True              # make_ik_check: self-clear (>= trace_end_m) IK solutions first, stable order


@dataclass(frozen=True)
class ZoneGuardAlignParams:
    """Parameters for `zone_guard_align` (F8: StepGuard's zone floors follow the certified plan with a tracking
    allowance; look_rule skips the held entity; the arm end floor holds the destination). Analysis:
    analysis/reham_chassis_20261211/design (PLAN.md rev 2 step 2, F8_DESIGN.md 2.2-2.4, DECISIONS.md D3-D5, D21).
    In a zone, need = min(Zc, max(P - a, Zc - b)) with P the certified plan's clearance over samples k1-W..k1+W
    (F8_DESIGN 2.2 exactly). The positive-anchor floor is disabled (None, DECISIONS D46); only an explicit value v
    adds need >= min(Zc, v) when the zone anchor's clearance is > 0."""
    tracking_allowance_m: float = 0.002   # a: below the certified plan's clearance near the current path index (D4)
    max_relax_m: float = 0.004            # b: never more than this below the zone contract (= SAFETY_SIGMA + a)
    window: int = 1                       # W: planned samples k1-W..k1+W (run_timed's tube window)
    arm_end_floor_final_only: bool = True  # F8.3 (D5): the arm end floor on the final sample and on end-zone samples
                                          # outside the start zone (body.py and StepGuard's arm Zc); False: v8's arm
                                          # rule in both places (F8.1 hand groups and F8.2 stay on)
    positive_anchor_floor_m: float | None = None  # physics m8 floor, disabled (D46: it overrides the user's F8 test 1
                                          # for anchors in (0, 4 mm)); an explicit v: anchor clearance > 0 =>
                                          # need >= min(Zc, v)
    out_of_map: str = "no_deeper"         # D21: F8.3's arm need for an arm point outside the map box only if it is no
                                          # deeper outside than the start's deepest arm point + map_excursion_tol_m
                                          # ("no_deeper"); "in_map_only": inside the box only; "as_designed": anywhere
    map_excursion_tol_m: float = 0.005    # half a map voxel (res 0.01 m)


@dataclass(frozen=True)
class LimitPinEscapeParams:
    """Parameters for `limit_pin_escape` (F9: PE-12, a pinned-start transit gets a short breakaway grace from
    StepGuard's joint rule; PE-13, a contact segment whose wrist joint is held at its limit by the load gets an inward
    command bias of 30, 60, 90 mrad, previewed against the scene and the arm itself, and a decaying hold after it
    frees). Analysis: analysis/reham_chassis_20261211/design (PLAN.md rev 2 step 3, F9_DESIGN.md 2.2-2.7, DECISIONS.md
    D7, D8, D11). The rationale of each value (measured on the v8 / Stage-2 logs) is in PLAN step 3's params table.

    Effort-limit premise (PLAN O6, physics M1 (e)): RoboLab's DROID config lists effort_limit 12 N*m on J5-J7 with
    kp 400 N*m/rad (30 mrad of offset), yet the logged steady sags of 45-75 mrad show that more torque is delivered
    in this sim. The 60 and 90 mrad levels rely on that; on hardware (Franka J5-J7 12 N*m) the levels must stay at or
    below 12 N*m / kp = 30 mrad."""
    grace_steps: int = 4                  # PE-12 checks of breakaway grace (plan reaches >= 60 mrad by k <= 3 in 18/24)
    grace_start_margin_rad: float = 0.010  # pinned-start set: start margin < 10 mrad (= GUARD joint_margin)
    pin_slack_rad: float = 0.0006         # floor = min(m0, 0) - 0.6 mrad (deepest -0.486 mrad + noise); O1 plan tol
    pinned_rad: float = 0.001             # "at the limit": v8's moving post-step stop and the DLS 1 mrad clip
    wrist_joints: tuple = (5, 6, 7)       # 1-based; compensation capped at 15 mrad only on J5-J7 (6 N*m)
    trigger_margin_rad: float = 0.010     # D7: sags included (8 of T1's 14 J5 stops in 477-553 are sags)
    load_demand_rad: float = 0.002        # evidence: applied target >= 2 mrad inward (a clip-hold applies 1.3 mrad)
    moved_rad: float = 1e-4               # "moved inward": gain > 0.1 mrad (= F5 release floor)
    noise_rad: float = 1e-4               # "does not decrease" tolerance
    intent_tol_rad: float = 0.005         # decline when the command drives j into its limit by > 5 mrad/step
    levels_rad: tuple = (0.030, 0.060, 0.090)  # the user's ladder, one step each (sim premise O6; hardware <= 0.030)
    hold_gain: float = 0.1                # 1/step: F9_DESIGN 2.5's hold law (only with hold_residual False): the
                                          # clamped integral clip(b + 0.1 v_j, 0, L) of the commanded rate at the
                                          # freeing level L (|lambda| 0.86/step)
    hold_residual: bool = True            # DECISIONS D47: the hold integrates the load residual of the step sent with
                                          # the bias, r = inward(q_pred_nobias - q_meas) (the contact predictor of that
                                          # step's command without F9's bias vs the encoder after it; travel cancels),
                                          # b <- clip(b + k r, 0, levels_rad[-1]); False: the hold_gain law above
    hold_residual_gain: float = 1.0       # D47 k from F9_DESIGN 2.2's two-state criterion for that integrand: poles
                                          # 0.717 and 1 - 0.283 k; k = 1 is the double root, the smallest k at the
                                          # fastest non-oscillating decay (|lambda| 0.717; k = 0.1 gives 0.972)
    release_bias_rad: float = 0.001       # the hold ends below 1 mrad
    max_episodes: int = 2                 # per segment: bounds the re-pin saw-tooth
    nonmoving_waiver_steps: int = 30      # wait / set_gripper static waiver (gripper_to max_steps)
    settle_steps: int = 15                # G2 settle rollout (settle_drift: k15 == k90 within 0.2 mm)
    settle_samples: tuple = (5, 15)       # rollout steps judged by G2
    self_band_m: float = 0.014            # self gate: 4 mm guard + 10 mm (pins sit at 23.4-30.5 mm)
    self_tol_m: float = 0.0003            # 12 mm-sample noise 0.2-0.4 mm
    self_cap_m: float = 0.030             # DroidSelfCollisionCheck.distance cap
    payload_self_need_m: float = 0.005    # O5: held payload points vs the 12 mm samples of links 0-5 (= payload guard)
    scene_needs_m: tuple = (("arm", 0.005), ("palm", 0.003), ("finger", 0.005), ("payload", 0.005),
                            ("plane_arm", 0.008), ("plane_palm", 0.005), ("plane_finger", 0.005),
                            ("plane_payload", 0.005))   # contact thresholds and the LADDER finger/payload guard (O2:
                                          # also judged with unknown space counted as occupied)
    scene_tol_m: float = 0.0005           # _contact_obstacle's 0.5 mm
    prompt_addendum: bool = False         # D2: the addendum text exists but is appended only after user approval


# Backward-compatible class aliases
F0Params = CloseGateParams
F1Params = SelfClearanceParams
F2Params = ContactLeashParams
F3Params = StandoffRelayParams
F4Params = ThinAttachParams
F5Params = LimitEscapeParams
P1Params = ProtocolFeedbackParams
T1Params = TraceSearchParams
P2Params = FinishReviewParams
F6Params = LimitEscapeV2Params
T2Params = TraceMarginsParams
F7Params = SelfCollisionEscapeParams
F8Params = ZoneGuardAlignParams
F9Params = LimitPinEscapeParams

P_CLOSE_GATE = P_F0 = CloseGateParams()
P_SELF_CLEARANCE = P_F1 = SelfClearanceParams()
P_CONTACT_LEASH = P_F2 = ContactLeashParams()
P_STANDOFF_RELAY = P_F3 = StandoffRelayParams()
P_THIN_ATTACH = P_F4 = ThinAttachParams()
P_LIMIT_ESCAPE = P_F5 = LimitEscapeParams()
P_PROTOCOL_FEEDBACK = P_P1 = ProtocolFeedbackParams()
P_TRACE_SEARCH = P_T1 = TraceSearchParams()
P_FINISH_REVIEW = P_P2 = FinishReviewParams()
P_LIMIT_ESCAPE_V2 = P_F6 = LimitEscapeV2Params()
P_TRACE_MARGINS = P_T2 = TraceMarginsParams()
P_SELF_COLLISION_ESCAPE = P_F7 = SelfCollisionEscapeParams()
P_ZONE_GUARD_ALIGN = P_F8 = ZoneGuardAlignParams()
P_LIMIT_PIN_ESCAPE = P_F9 = LimitPinEscapeParams()

_version = "v8"
_flags: frozenset = frozenset()


def parse_flags(spec) -> frozenset:
    """Accept readable feature names ('close_gate,contact_leash') or legacy codes ('F0,F2')."""
    if spec is None:
        return frozenset()
    parts = spec.split(",") if isinstance(spec, str) else [x for s in spec for x in str(s).split(",")]
    raw = [x.strip() for x in parts if x.strip()]
    unknown = sorted({x for x in raw if x.lower() not in _FLAG_ALIASES})
    if unknown:
        raise ValueError(
            f"unknown feature switch {unknown}; expected a subset of {','.join(FEATURES)} (legacy: {','.join(FLAGS)})"
        )
    names = [_FLAG_ALIASES[x.lower()] for x in raw]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate feature switch in {spec!r}")
    pending = sorted(set(names) - IMPLEMENTED)
    if pending:
        raise ValueError(f"feature switch {pending} is not implemented yet")
    return frozenset(names)


def validate(version: str = "v8", flags=()) -> frozenset:
    """Check a (version/mode, flags) pair without mutating the process configuration."""
    if version in MODES:
        m_ver, m_flags = MODES[version]
        if flags:
            raise ValueError(f"cannot pass feature switches alongside preset mode {version!r}")
        return frozenset(m_flags)
    if version not in VERSIONS:
        raise ValueError(f"unknown harness mode/version {version!r}; expected one of {tuple(MODES)} or {VERSIONS}")
    parsed = parse_flags(flags)
    if version == "v8" and parsed:
        raise ValueError("--v9-flags needs --harness-version v9 (or use --features)")
    if version == "v9" and not parsed:
        raise ValueError("--harness-version v9 needs at least one switch in --v9-flags")
    if parsed & {"WO", "WP", "WR"}:
        if not {"F7", "F9"} <= parsed:
            raise ValueError("wrist load observation and recovery require F7 and F9")
        if "WO" in parsed and parsed & {"WP", "WR"}:
            raise ValueError("observe_wrist_load cannot be combined with active wrist load recovery")
    return parsed


def resolve_cli(mode=None, features="", harness_version=None, v9_flags="") -> tuple[str, frozenset]:
    """Resolve readable CLI (--mode / --features) or legacy CLI (--harness-version / --v9-flags)."""
    has_new = mode is not None or bool(str(features or "").strip())
    has_legacy = harness_version is not None or bool(str(v9_flags or "").strip())
    if has_new and has_legacy:
        raise ValueError("cannot combine --mode/--features with legacy --harness-version/--v9-flags")
    if mode is not None and bool(str(features or "").strip()):
        raise ValueError("cannot combine --mode with --features; use --mode for a preset or --features for a custom set")
    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {tuple(MODES)}")
        ver, preset = MODES[mode]
        return ver, validate(ver, preset)
    if has_new:
        return "v9", validate("v9", features)
    ver = "v8" if harness_version is None else harness_version
    return ver, validate(ver, v9_flags)


def feature_names(flag_set=None) -> tuple[str, ...]:
    """Return active readable feature names in canonical order."""
    active = _flags if flag_set is None else parse_flags(flag_set)
    return tuple(FEATURE_NAMES[f] for f in FLAGS if f in active)


def mode_name(ver=None, flag_set=None) -> str:
    """Return 'baseline', 'execution', 'full', or 'custom'."""
    v = _version if ver is None else ver
    active = _flags if flag_set is None else parse_flags(flag_set)
    for name, (m_ver, m_flags) in MODES.items():
        if v == m_ver and active == frozenset(m_flags):
            return name
    return "custom"


def configure(version: str = "baseline", flags=()) -> None:
    """Set the process-wide mode/version and enabled feature switches."""
    global _version, _flags
    if version in MODES:
        if flags:
            raise ValueError(f"cannot pass feature switches alongside preset mode {version!r}")
        m_ver, m_flags = MODES[version]
        _flags = frozenset(m_flags)
        _version = m_ver
        return
    _flags = validate(version, flags)
    _version = version


def reset() -> None:
    configure("baseline")


def on(flag: str) -> bool:
    key = _FLAG_ALIASES.get(flag.lower()) if isinstance(flag, str) else None
    if key is None:
        raise KeyError(f"unknown feature switch {flag!r}")
    return key in _flags


def version() -> str:
    return _version


def flags() -> tuple:
    return tuple(sorted(_flags))


def wrist_mode() -> str:
    """Independent observer-only, persistence and response experiments outside every preset."""
    if "WO" in _flags:
        return "observe"
    return ("P" if "WP" in _flags else "") + ("R" if "WR" in _flags else "")


def params() -> dict:
    """Frozen parameters of F0-F5 and P1; those of T1, P2, F6, T2, F7, F8 and F9 only when they are on (T1 and P2 are
    in the `full` preset; F6, T2, F7, F8 and F9 are `--features` only), so the hash of every earlier setting is
    unchanged."""
    out = {name: asdict(p) for name, p in (
        ("F0", P_CLOSE_GATE),
        ("F1", P_SELF_CLEARANCE),
        ("F2", P_CONTACT_LEASH),
        ("F3", P_STANDOFF_RELAY),
        ("F4", P_THIN_ATTACH),
        ("F5", P_LIMIT_ESCAPE),
        ("P1", P_PROTOCOL_FEEDBACK),
    )}
    if "T1" in _flags:
        out["T1"] = asdict(P_TRACE_SEARCH)
    for code, p in (("P2", P_FINISH_REVIEW), ("F6", P_LIMIT_ESCAPE_V2), ("T2", P_TRACE_MARGINS),
                    ("F7", P_SELF_COLLISION_ESCAPE), ("F8", P_ZONE_GUARD_ALIGN), ("F9", P_LIMIT_PIN_ESCAPE)):
        if code in _flags:
            out[code] = asdict(p)
    if mode := wrist_mode():
        from .wrist_control import WRIST_PARAMS, CHECKS
        out["wrist_load"] = dict(version=1, mode=mode, observer=asdict(WRIST_PARAMS), checks=asdict(CHECKS))
    return out


def params_hash() -> str:
    return hashlib.sha256(json.dumps(params(), sort_keys=True).encode()).hexdigest()


def describe() -> dict:
    return {
        "mode": mode_name(),
        "features": list(feature_names()),
        "harness_version": _version,
        "v9_flags": list(flags()),
        "params_sha256": params_hash(),
        "params": params(),
    }
