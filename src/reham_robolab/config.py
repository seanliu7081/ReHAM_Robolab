"""ReHAM RoboLab execution harness modes, feature switches, and frozen physical parameters.

One process-wide configuration. `eval_robolab.py` calls `configure()` once per simulator process
before building the harness; unit tests call `configure()` directly and `tests/conftest.py` resets
it after every test.

Preset modes (`--mode`):
  - `baseline`: base ReHAM + TRACE execution harness (all optional feature switches off).
  - `execution`: enables all six execution & perception upgrades (`close_gate`, `self_clearance`,
    `contact_leash`, `standoff_relay`, `thin_attach`, `limit_escape`) with byte-identical prompt
    and request schema to `baseline`.
  - `full`: enables all execution upgrades plus `protocol_feedback`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

# Canonical internal feature keys (kept for params_hash & archived manifest compatibility)
FLAGS = ("F0", "F1", "F2", "F3", "F4", "F5", "P1")
FEATURE_NAMES = {
    "F0": "close_gate",
    "F1": "self_clearance",
    "F2": "contact_leash",
    "F3": "standoff_relay",
    "F4": "thin_attach",
    "F5": "limit_escape",
    "P1": "protocol_feedback",
}
FEATURES = tuple(FEATURE_NAMES[f] for f in FLAGS)
_FLAG_ALIASES = {
    **{k.lower(): k for k in FLAGS},
    **{name.lower(): k for k, name in FEATURE_NAMES.items()},
}
MODES = {
    "baseline": ("v8", ()),
    "execution": ("v9", ("F0", "F1", "F2", "F3", "F4", "F5")),
    "full": ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1")),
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


# Backward-compatible class aliases
F0Params = CloseGateParams
F1Params = SelfClearanceParams
F2Params = ContactLeashParams
F3Params = StandoffRelayParams
F4Params = ThinAttachParams
F5Params = LimitEscapeParams
P1Params = ProtocolFeedbackParams

P_CLOSE_GATE = P_F0 = CloseGateParams()
P_SELF_CLEARANCE = P_F1 = SelfClearanceParams()
P_CONTACT_LEASH = P_F2 = ContactLeashParams()
P_STANDOFF_RELAY = P_F3 = StandoffRelayParams()
P_THIN_ATTACH = P_F4 = ThinAttachParams()
P_LIMIT_ESCAPE = P_F5 = LimitEscapeParams()
P_PROTOCOL_FEEDBACK = P_P1 = ProtocolFeedbackParams()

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


def params() -> dict:
    return {name: asdict(p) for name, p in (
        ("F0", P_CLOSE_GATE),
        ("F1", P_SELF_CLEARANCE),
        ("F2", P_CONTACT_LEASH),
        ("F3", P_STANDOFF_RELAY),
        ("F4", P_THIN_ATTACH),
        ("F5", P_LIMIT_ESCAPE),
        ("P1", P_PROTOCOL_FEEDBACK),
    )}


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
