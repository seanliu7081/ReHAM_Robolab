"""ReHAM batch contract for RoboLab DROID (Franka + Robotiq 2F-85, 3 calibrated RGB-D views)."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import json
import math
from numbers import Real

import numpy as np

from .droid_sim import ALL_CAMERAS, CONTROL_HZ, LEFT_CAMERA, RIGHT_CAMERA, ROBOLAB_CAMERA_MAP, WRIST_CAMERA
from . import config
from .geometry import mat_to_quat_wxyz, quat_wxyz_to_mat
from .llm import image_part, text_part

FORMAT_NAME = "reham_vision_harness_contract"
GEOMETRY_VERSION = "reham-robolab-droid-camera-v1"
HISTORY_CONTRACTS = 6

CONTEXT_KEYS = frozenset({
    "task_prompt",
    "step",
    "max_steps",
    "steps_remaining",
    "frame_id",
    "current_segment",
    "queue_remaining",
    "segment_history",
    "feedback",
    "gripper_command",
    "obstacle_map",
    "tool_results",
    "capabilities",
    "timing",
    "measured_anchors",  # v9 P1 only (plan §2.6 item 2); v8 never sends it
})

_PRIVATE_KEYS = frozenset({
    "task_success",
    "robolab_success",
    "libero_success",
    "libero_success_observed",
    "reward",
    "oracle",
    "evaluator",
    "physical_truth",
    "ground_truth",
    "answer_key",
    "bddl",
    "task_bddl",
    "simulator_contacts",
    "scene_object_poses",
    "object_truth",
    "success_predicates",
    "subtask_scores",
})

_HEAVY_KEYS = frozenset({
    "scene_points",
    "scene_point_object_ids",
    "points_world",
    "point_cloud",
    "mask",
    "masks",
    "arrays",
    "rgb",
    "images",
    "image_url",
    "backend_provenance",
})

MOTION_SKILLS = ("move_to_pose", "move_relative", "approach")
SKILLS = (*MOTION_SKILLS, "set_gripper", "wait")
MIN_GRIPPER_STEPS = {"close": 12, "open": 8}
MAX_SEGMENT_STEPS = 120

PROFILES = {
    "transit": {"target_translation_m": 1.0, "target_rotation_rad": 3.15},
    "contact": {
        "target_translation_m": 0.08,
        "target_rotation_rad": 0.5,
        "action_translation_m": 0.005,
        "position_tolerance_m": 0.002,
        "rotation_tolerance_rad": 0.04,
    },
}

_IMAGE_CONSTANTS = {
    "pixel_axes": "u_right_v_down",
    "pixel_centers": "integer",
    "source_transform": "isaacsim_upright_rgb_2x_box_downsample_no_crop",
}

# Fixed hand->site rotation matching Panda V3 convention:
# hand +Z = approach axis (+Z_site), hand +Y = jaw opening axis (+X_site), hand +X = -pad_width (-Y_site)
HAND_TO_SITE = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)

DROID_GRIPPER_METADATA = {
    "model": "Robotiq_2F_85",
    "position_reference": "droid_grip_site",
    "orientation_reference": "droid_right_hand",
    "flange_to_open_grip_site_m": [0.0, 0.0, 0.1301],
    "approach_axis_hand": [0.0, 0.0, 1.0],
    "jaw_axis_hand": [0.0, 1.0, 0.0],
    "pad_full_size_m": [0.022, 0.006, 0.038],
    "nominal_open_inner_gap_m": 0.0847,
    "nominal_empty_closed_inner_gap_m": 0.00155,
    "open_tip_ahead_of_grip_site_m": 0.0190,
    "closed_pad_midpoint_shift_along_approach_m": 0.0135,
    "max_tip_ahead_of_grip_site_during_closing_m": 0.0327,
}

EXECUTION_CLOCK = (
    "Only executed 15 Hz arm control steps count toward the episode timeout. "
    "Read step, max_steps, steps_remaining and timing.execution_remaining_s on each observation. "
    "The simulation clock is paused during model reasoning, optional SAM/RGB-D measurements "
    "and local TRACE planning. wall_s, model_s and tool_s do not consume steps_remaining. "
    "There is no model-call penalty. Budget moves and recovery against steps_remaining. "
    "Use transit for long free-space moves and reserve enough steps for placement and release before zero."
)

INSTRUCTIONS = """Control the robot from the task sentence, CURRENT upright external_left / external_right / wrist
RGB, public camera/robot calibration, proprioception and measured execution feedback.
You choose object identity, contact strategy, grip-site positions, hand orientations,
gripper commands and obstacle estimates. There is no second semantic planner and no
required vision-model geometry. Historical plans are intentions, not observations.

""" + EXECUTION_CLOCK + """

Return ALL fields: status, why, obstacle_map, segments, measurements. status=execute
has 1-24 segments and measurements=[]; status=measure has 1-8 measurements,
segments=[] and obstacle_map=null. finish/blocked have empty arrays and null map.
finish requires visible task relations and required release; no outside system
will place or release for you. blocked means no useful recovery remains. Explain
only the decisive observation in why. If protocol_repair is reported, correct the
specific rejected response; none of its proposed actions has executed.

Batch a useful manipulation into measured local actions. Each segment has object
(stable descriptive name or null), checkpoint and 1-3 alternatives for the SAME
local action. Do not call Astra for every waypoint or insert arbitrary waits.
Candidates: move_to_pose uses absolute WORLD grip_site xyz_m; move_relative and
approach use WORLD displacement from measured segment entry. xyz_m is always
required and cannot be null. quaternion_wxyz is absolute right_hand orientation
(hand +Z = approach direction, hand +Y = jaw opening axis);
null retains segment-entry orientation. profile is transit or contact; approach
requires contact. Transit target envelope is 1.0 m / 3.15 rad; contact .08 m / .5 rad.
Motion keeps the actual gripper state. open/close candidates contain only skill;
wait contains skill and steps (1-120). The native transit120, contact80, open16 and close20 labels do not cap
physical duration. A transit follows its planned route, contact tracks measured
pose arrival, and open/close require stable measured finger spacing after
their minimum settling steps. A physical interruption returns control.
Wait holds for exactly the requested steps unless interrupted. Alternatives cannot mix motion, gripper
or wait semantics or switch between open and close.

checkpoint is null or {state:observe|held|released,object:descriptive_name|null}.
Every explicit checkpoint pauses the queue for a CURRENT RGB review by you.
Remaining segments are supplied as context so you can continue or revise them.
Local arrival and stable finger gap mean only the requested motion completed;
they NEVER prove a grasp, supported placement, release or task success. Place
checkpoints where uncertain physical outcomes change what should happen next.
Choose any lift, opening and retreat explicitly in the batch; the executor does
not invent verification movements. Keep carried objects upright by choosing
appropriate orientations rather than assuming an implicit payload controller.

obstacle_map=null reuses your prior map. An object replaces it with avoid_boxes
(0-4 boxes, each lower_xyz_m/upper_xyz_m in WORLD metres) and clearance_m (0-.20).
Empty avoid_boxes clears it. These are your estimates, not measured occupancy.
TRACE routes transit through a persistent ray-carved RGB-D voxel map, checking
the whole arm and attached payload. Your avoid_boxes are optional additional
transit obstacles. Contact motions do not plan detours: fingertips and any held
payload may make compliant contact (yielding laterally along constrained arcs or rails
under external force, and relaxing singular wrist axes near full arm extension), while
the arm and palm housing stop on approaching observed scene obstacles, or return kinematic_reach_limit at full arm extension.

Robotiq 2F-85 linkage note: open inner jaw gap is 84.7 mm with 38x22 mm pads centered at
grip_site (distal tips +19 mm ahead when open). As the parallel 4-bar jaws close, the pads
sweep +13.5 mm further along +approach (distal tips up to +32.7 mm ahead of grip_site);
leave >= 35 mm vertical clearance above hard tabletops/shelves when closing from above.

Use optional measurements only for an uncertainty that changes your next decision.
They add a tool/model roundtrip; ordinary RGB reasoning and motion need none.
Each measurement has id, kind:segment|point|surface, query,
view:external_left|external_right|wrist,
region:null or [x0,y0,x1,y1] on the CURRENT 640x360 image (right/bottom exclusive),
and pixel:null or [u,v]. point requires a material pixel; segment requires a short
query and pixel=null. For point/surface, query=null uses calibrated RGB-D depth without
querying SAM: supply the selected pixel or image region. A surface requires at least
one of query, region or pixel. region can isolate the intended instance. The
harness binds the request frame.
SAM 3.1 supplies masks and calibrated RGB-D supplies measured geometry; results
return to YOU and never silently change a goal or become an obstacle veto. Check
their source frame, age, ambiguity and validity against current RGB. A mask center
or partial surface center is not a grasp point; scores are not probabilities.
Unavailable, stale or contradictory measurements are not proof of free space or
task impossibility. Choose a supported RGB plan, another useful observation or
blocked; do not repeat the same uninformative query indefinitely.
Perspective foreshortening in a single oblique RGB view can hide fore-aft support offset or millimeter-scale closure gaps; cross-check external_left, external_right and wrist or request calibrated RGB-D measurements when seating alignment or grasp alignment is ambiguous.
"""

# Appended to INSTRUCTIONS only when `protocol_feedback` is enabled. Pure field and mechanism documentation
# of the harness's fixed settings (no task hints and no undisclosed thresholds).
FEEDBACK_ADDENDUM = """
REHAM FEEDBACK FIELDS (fixed harness settings; mechanism notes, not advice):
close from open: if the fingers stall while the fingertips may rest on a support, the hand
backs off along -approach (<=20 mm) while closing, then keeps rising as a probe. close_check:
object_stop_confirmed = gap changed <1.5 mm over a 2 mm rise (something between the pads stops
the fingers; a secure hold is not proven); closed_to_thin_range = gap <=2 mm;
fingers_unmoved_unverified = fingers did not move after the back-off (they may already rest on a
wide object or be blocked: neither held nor empty is established); no_object_stop = fingers kept
closing while the hand rose; probe_blocked = the hand could not rise; unresolved = another stop
ended the close. hand_backed_off_mm is the back-off.
thin_check (closed at <=2 mm, where the gap cannot tell empty from a thin object):
fingers_off_closed_stop=true means something between the pads resists the fingers (a thin
object, or tips pressing a surface); certified_hold=true after a >=10 mm hand rise with the
fingers off the stop throughout, or when a wider grip collapsed to <=2 mm with the fingers still
off the stop; the next transit carries a certified thin hold as payload.
grip_lost means the fingers are back at their closed stop.
joint_limit: joint (1-7), limit upper|lower, margin_rad, hand_motion_toward_limit: at the
current configuration, translating along translation_dir or rotating about rotation_axis
(right-hand rule, WORLD) drives that joint further into its limit; use the opposite sense or
another hand orientation.
After a transit stops short of its goal along -approach (position_error_m), the next contact
move_to_pose may exceed the .08 m envelope by that shortfall + 5 mm along approach, lateral <=15 mm.
segment_history adds target_xyz_m and, when interrupted, stop details. measured_anchors = your
latest 8 point measurements. A point result adds local_geometry of the depth-continuous visible
patch at the pixel (not the whole object; yaw is arbitrary when the spans are similar). finish_settle_review adds held_heights_above_table_m
when closed and last_release when the latest open did not settle.
"""
P1_ADDENDUM = FEEDBACK_ADDENDUM

# Appended only when `finish_review` (P2) is enabled: the harness's fixed finish-review mechanism and general physical
# completion checks (no task hints; the numbers are the harness's own settings, config.P_FINISH_REVIEW, and a physical
# lift clearance that applies only to lifted or held end states: Stage-1 verification B2).
def _finish_review_addendum(P):
    return f"""
FINISH REVIEW (finish_review; fixed harness settings):
On a tentative status=finish with the gripper open and empty, when the grip site is below {P.retract_low_m:.2f} m above the table or
the grip site or a fingertip is within {P.retract_near_m:.2f} m of observed surfaces, the hand first rises straight up, orientation
kept, by up to {P.retract_m:.2f} m as one contact move (its guards may stop it earlier; it is skipped when the latest open did not
settle, the fingers are not fully open, observed surface lies between the open pads or few steps remain), then holds
for settling; clear_view_retract reports rise_m, steps and result, or skipped. The review views are taken after the
rise.
With the gripper closed on an object (an attached payload, a certified thin hold, or fingers stopped above their closed
stop), held_object_lowest_z_above_table_m is the lowest measured point of the held object above the table: its payload
model at the current pose and the RGB-D surface connected to the pads. The underside of a hanging object is mostly
hidden from the cameras, so the true lowest point can be lower.
Lift clearance applies when the task's end state has an object lifted or held up (picked up, lifted, held): raise it
until its whole lowest point is clearly above the support it left (>= {P.lift_clear_m:.2f} m above that support, which is not the
table for an object taken from a shelf or another raised support); a grip-site height alone does not show it. A lift
that only carries an object to another place needs only the clearance of its route. Start lifting a new grasp with a
contact move, and lift faster or higher only after the result shows the object rising with the fingers.
Confirm finish only when every checklist item holds in the current views: inventory (no object the task names or
matches remains outside its goal, or, when the task gives a number, that many are in it; count one seen earlier
that no view shows now), full seating (each placed object
rests fully in or on its goal support, not on a rim or wall, not overhanging a plate or edge, not stacked on an
unrelated object), clearance and release (an object the task leaves lifted or held has its whole lowest point
>= {P.lift_clear_m:.2f} m above the support it left; a placed object is released with the open gripper clear).
"""


FINISH_REVIEW_ADDENDUM = _finish_review_addendum(config.P_FINISH_REVIEW)

# Appended only when `limit_escape_v2` (F6) is enabled: mechanism notes of what F6 changes in the agent's results.
LIMIT_ESCAPE_V2_ADDENDUM = """
JOINT LIMITS AND HIDDEN PAYLOADS (limit_escape_v2; fixed harness settings):
A contact move_relative with quaternion_wxyz=null may turn the hand (at most 0.30 rad from its entry orientation)
when the move would drive a joint within 0.015 rad of its limit closer to it; its result then reports
orientation_released_rad. Give quaternion_wxyz when the orientation matters. During contact steps, joints within
0.015 rad of a limit are also steered inward through the arm's redundancy.
When no camera sees a held payload at a transit start, the transit uses the payload model built earlier for the same
grip or, for a certified thin hold, the slab between the pads; the unseen rest of the object is then not
collision-checked, so give it clearance in obstacle_map.
"""

# v9 F9 limit_pin_escape (F9_DESIGN 2.7): mechanism notes, built from the switch's parameters. Appended by
# instructions() only when F9 is on AND P_LIMIT_PIN_ESCAPE.prompt_addendum is True (DECISIONS D2: no prompt change
# until the user approves the text; the default is False).
def _limit_pin_escape_addendum(P):
    levels = ", then ".join(f"{L:.3f}" for L in P.levels_rad)
    wrist = f"{min(P.wrist_joints)}-{max(P.wrist_joints)}"
    return f"""
WRIST JOINTS HELD AT A LIMIT BY THE LOAD (limit_pin_escape; fixed harness settings):
pin = "joint N pinned": arm joint N ({wrist}) is at, or within {P.trigger_margin_rad:.3f} rad of, its limit while its drive pushes it inward,
i.e. the load on the hand holds it there. During a contact move whose own hand motion does not drive that joint
further into its limit, the harness adds an inward command offset to that joint of {levels} rad
(one step each) until it moves. Each such step is previewed first (arm, palm, fingers and held object against
observed surfaces; the arm against itself) and is not taken if it would bring any of them closer than the guard
distances. A freed joint keeps a decaying offset until that move ends. pin_escape: freed, not_freed ({P.levels_rad[-1]:.3f} rad did not
move it), refused (pin_refused_by names the preview), declined (the commanded hand motion drives the joint into its
limit, see hand_motion_toward_limit), waived (a wait or gripper command ran while the joint stayed at its limit). At a
transit start a pinned joint may stay at its limit for up to {P.grace_steps} steps while the path's own motion moves it;
pin_escape=still_pinned when the transit stopped with it there.
"""


LIMIT_PIN_ESCAPE_ADDENDUM = _limit_pin_escape_addendum(config.P_LIMIT_PIN_ESCAPE)

# v9 chassis switches (PLAN rev 2, 1.7): documentation of the agent-visible result fields they add, field ->
# (switch, type, meaning). instructions() never reads it: no prompt text changes (DECISIONS D2). F7's contact fields
# are flat at the top level of a robot_self_collision result (the reason is unchanged), so P1's _stop_details keeps
# them in segment_history; directions are in the world frame of xyz_m. Every value comes from joint encoders, the
# harness's robot model or its own command preview.
CHASSIS_FEEDBACK_FIELDS = {
    "self_stop": ("self_collision_escape", "str",
                  "which F7 rule stopped: preview_enter_zone, worse_than_coast, floor, hold_worse, entered_band, "
                  "measured_worse, sweep_enter, sweep_worse (inside the zone a step is refused when its predicted or "
                  "measured self clearance falls below the segment-entry clearance minus 0.3 mm or below 1 mm and below "
                  "what coasting gives)"),
    "self_pair": ("self_collision_escape", "str", "robot bodies of the closest self pair (fine witness), e.g. "
                                                  "panda_link1-panda_link5"),
    "self_clearance_m": ("self_collision_escape", "float", "self clearance now (the guard's 12 mm metric; band 0.004)"),
    "self_predicted_clearance_m": ("self_collision_escape", "float",
                                   "self clearance predicted for the refused step (preview stops only)"),
    "hand_escape_translation_dir": ("self_collision_escape", "list[3] | null",
                                    "unit grip-site translation measured on the robot model (D26 line search over the "
                                    "gradient direction and the six base axes, 1 mm steps up to 10 mm) whose self "
                                    "clearance never decreases and ends highest; null when none stays non-decreasing "
                                    "for 5 mm"),
    "hand_escape_rotation_axis": ("self_collision_escape", "list[3] | null",
                                  "unit grip-site rotation axis, measured the same way (0.02 rad steps up to 0.1 rad); "
                                  "null when none stays non-decreasing for 0.04 rad"),
    "hand_escape_valid_mm": ("self_collision_escape", "float | null",
                             "length (mm) along hand_escape_translation_dir up to which the self clearance never "
                             "decreased"),
    "hand_escape_gain_mm": ("self_collision_escape", "float | null",
                            "measured self-clearance gain (mm) at hand_escape_valid_mm"),
    "hand_escape_valid_rad": ("self_collision_escape", "float | null",
                              "angle (rad) about hand_escape_rotation_axis up to which the self clearance never "
                              "decreased"),
    "hand_escape_rot_gain_mm": ("self_collision_escape", "float | null",
                                "measured self-clearance gain (mm) at hand_escape_valid_rad"),
    "hand_escape_mm_per_cm": ("self_collision_escape", "float | null",
                              "measured self-clearance gain (mm) of 1 cm along hand_escape_translation_dir; only when "
                              "the valid length is the full 10 mm"),
    "hand_escape_mm_per_0p1_rad": ("self_collision_escape", "float | null",
                                   "measured self-clearance gain (mm) of 0.1 rad about hand_escape_rotation_axis; only "
                                   "when the valid angle is the full 0.1 rad"),
    "self_escalated_reason": ("self_collision_escape", "str",
                              "after a 0-action self refusal the other candidates ran and failed in place; the last "
                              "one's reason (e.g. no_path, or robot_self_collision when every one was refused for self "
                              "collision too; the result is still the first self refusal)"),
    "self_escalated_candidates": ("self_collision_escape", "list[{candidate, reason, self_stop}]",
                                  "every candidate that ran after the self refusal, in order: its index, its reason "
                                  "and its self_stop (null unless it was a self refusal too)"),
    "detail (TRACE arm self term)": ("self_collision_escape", "dict {pair, d, need, relief}",
                                     "TRACE arm check reason self_collision: closest self pair, its distance (m), the "
                                     "need (m) and whether the start relief applied; reaches the agent through the "
                                     "transit's trace reason"),
    # v9 F8 zone_guard_align: nested in a transit's guard_stop info (evidence.detail.detail), only for a stop inside a
    # start/end zone; the robot model, the certified plan and the snapshot's observed geometry
    "zone": ("zone_guard_align", "str", "guard_stop inside the path's start, end or both zones (5 cm of the ends)"),
    "need_v8": ("zone_guard_align", "float", "the clearance (m) the v8 guard would have required at this step"),
    "plan_clearance": ("zone_guard_align", "float",
                       "the certified plan's clearance (m) of the stopping check near the current path index"),
    "allowance": ("zone_guard_align", "float",
                  "tracking allowance (m): an in-zone step may be this much below the certified plan's clearance"),
    # v9 F9 limit_pin_escape: top level of a contact result in which F9 engaged (any reason), and of a transit result
    # that stopped with a pinned-start joint (promoted from the run detail, PLAN 1.6); joint encoders, model limits,
    # the harness's own commands and gate geometry
    "pin": ("limit_pin_escape", "str", "\"joint N pinned\": arm joint N held at (or within 0.010 rad of) its limit by "
                                       "the load while its drive pushed it inward"),
    "pinned_joint": ("limit_pin_escape", "int", "the pinned arm joint (1-7)"),
    "pinned_limit": ("limit_pin_escape", "str", "upper or lower: the limit the joint is at"),
    "pinned_margin_rad": ("limit_pin_escape", "float", "the joint's margin to that limit at the last reading (rad)"),
    "pin_escape": ("limit_pin_escape", "str",
                   "freed, not_freed (the last inward offset level did not move it), refused (a preview refused the "
                   "offset step), declined (the commanded hand motion drives the joint into its limit), waived (a "
                   "wait or gripper command ran while the joint stayed at its limit), still_pinned (transit)"),
    "pin_max_bias_rad": ("limit_pin_escape", "float", "largest inward command offset sent to the joint (rad)"),
    "pin_refused_by": ("limit_pin_escape", "str",
                       "the preview that refused the offset step: self_clearance, arm, palm, finger, payload, plane_*, "
                       "unknown_payload / unknown_finger / unknown_palm (deeper into unobserved space), payload_self "
                       "(held object against the arm), joint_preview, obstacle, f7"),
    "pinned_start": ("limit_pin_escape", "bool", "transit joint_limit stop of a joint that started pinned"),
    "start_margin_rad": ("limit_pin_escape", "float", "that joint's start margin min(plan start, measured start)"),
    "pin_reason": ("limit_pin_escape", "str",
                   "why the start grace ended: grace_expired, below_floor, outside_start_zone, self_clearance"),
    "joint": ("limit_pin_escape", "int", "transit joint_limit stop: the binding joint (1-7)"),
}


STATE_DECIMALS = P1_STATE_DECIMALS = 6  # 1 um / 1 urad: below the sensors' float32 resolution at these magnitudes


def _round_p1(value, decimals):
    """Round every float in a JSON-like value; -0.0 becomes 0.0."""
    if isinstance(value, dict):
        return {k: _round_p1(v, decimals) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_p1(v, decimals) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), decimals) + 0.0
    return value


def compact_state_fields(fields):
    """Round calibration, measured pose, and joint velocities to STATE_DECIMALS (joint_position_rad stays exact)."""
    out = dict(fields)
    for key in ("robot_pose_wxyz", "joint_velocity_rad_s", "geometry"):
        out[key] = _round_p1(fields[key], STATE_DECIMALS)
    return out


p1_compact_fields = compact_state_fields


def instructions():
    """Return INSTRUCTIONS plus FEEDBACK_ADDENDUM when `protocol_feedback` is enabled, FINISH_REVIEW_ADDENDUM when
    `finish_review` is and LIMIT_ESCAPE_V2_ADDENDUM when `limit_escape_v2` is (each only behind its own switch, so
    every earlier setting's prompt is unchanged)."""
    text = INSTRUCTIONS + FEEDBACK_ADDENDUM if config.on("protocol_feedback") else INSTRUCTIONS
    if config.on("finish_review"):
        text += FINISH_REVIEW_ADDENDUM
    if config.on("limit_escape_v2"):
        text += LIMIT_ESCAPE_V2_ADDENDUM
    if config.on("limit_pin_escape") and config.P_LIMIT_PIN_ESCAPE.prompt_addendum:
        text += _limit_pin_escape_addendum(config.P_LIMIT_PIN_ESCAPE)   # v9 F9: only after the user approves (D2)
    return text


class ProtocolRepairError(ValueError):
    def __init__(self, message, raw_plan=None):
        super().__init__(message)
        draft = "" if raw_plan is None else json.dumps(raw_plan, ensure_ascii=False, default=str)
        self.evidence = {
            "reason": str(message),
            "source": "rejected_model_proposal",
            "draft_json": draft[:12000],
            "draft_truncated": len(draft) > 12000,
            "no_candidate_executed": True,
        }


class TransitObstacleMap:
    def __init__(self):
        self._route = {"avoid_boxes": [], "clearance_m": 0.0}
        self.revision = 0
        self.updated_at_step = None

    def update(self, value, step):
        if value is None:
            return
        self._route = deepcopy({"avoid_boxes": value["avoid_boxes"], "clearance_m": value["clearance_m"]})
        self.revision += 1
        self.updated_at_step = int(step)

    def snapshot(self):
        return {
            **deepcopy(self._route),
            "revision": self.revision,
            "updated_at_step": self.updated_at_step,
            "source": "model_estimate" if self.revision else "uninitialized",
        }


def _jsonable(value):
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _public(value, path="context"):
    if isinstance(value, Mapping):
        forbidden = set(value) & _PRIVATE_KEYS
        if forbidden:
            raise ValueError(f"private evaluator fields at {path}: {sorted(forbidden)}")
        result = {
            str(key): _public(item, f"{path}.{key}")
            for key, item in value.items()
            if key not in _HEAVY_KEYS and key != "mask_candidates"
        }
        candidates = value.get("mask_candidates")
        if isinstance(candidates, (list, tuple)):
            result["mask_candidates"] = _public(candidates[:3], f"{path}.mask_candidates")
            result["mask_candidate_count"] = value.get("mask_candidate_count", len(candidates))
            result["mask_candidates_omitted"] = max(0, len(candidates) - 3)
        return result
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"array_omitted": True, "shape": list(value.shape)}
        return _public(value.tolist(), path)
    if isinstance(value, (tuple, list)):
        return [_public(item, f"{path}[{i}]") for i, item in enumerate(value)]
    return _jsonable(value)


def _object(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def _string(limit=64):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def _vector(size):
    return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}


def harness_schema():
    motion = _object({
        "skill": {"type": "string", "enum": ["move_to_pose", "move_relative", "approach"]},
        "xyz_m": _vector(3),
        "quaternion_wxyz": _nullable(_vector(4)),
        "profile": {"type": "string", "enum": ["transit", "contact"]},
    })
    grip = _object({"skill": {"type": "string", "enum": ["open", "close"]}})
    wait = _object({
        "skill": {"type": "string", "enum": ["wait"]},
        "steps": {"type": "integer", "minimum": 1, "maximum": 120},
    })
    checkpoint = _nullable(_object({
        "state": {"type": "string", "enum": ["observe", "held", "released"]},
        "object": _nullable(_string(64)),
    }))
    segment = _object({
        "object": _nullable(_string(64)),
        "checkpoint": checkpoint,
        "candidates": {
            "type": "array",
            "items": {"anyOf": [motion, grip, wait]},
            "minItems": 1,
            "maxItems": 3,
        },
    })
    measurement = _object({
        "id": _string(64),
        "kind": {"type": "string", "enum": ["segment", "point", "surface"]},
        "query": _nullable(_string(160)),
        "view": {"type": "string", "enum": list(ALL_CAMERAS)},
        "region": _nullable(_vector(4)),
        "pixel": _nullable(_vector(2)),
    })
    box = _object({"lower_xyz_m": _vector(3), "upper_xyz_m": _vector(3)})
    route = _nullable(_object({
        "avoid_boxes": {"type": "array", "items": box, "minItems": 0, "maxItems": 4},
        "clearance_m": {"type": "number", "minimum": 0, "maximum": 0.20},
    }))
    return _object({
        "status": {"type": "string", "enum": ["execute", "measure", "finish", "blocked"]},
        "why": _string(500),
        "obstacle_map": route,
        "segments": {"type": "array", "items": segment, "minItems": 0, "maxItems": 24},
        "measurements": {"type": "array", "items": measurement, "minItems": 0, "maxItems": 8},
    })


def _finite_vector(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != size or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not math.isfinite(float(v)) for v in value
    ):
        raise ValueError(f"{name} must contain {size} finite real numbers")
    return [float(v) for v in value]


def _norm(vector):
    return math.hypot(*(float(v) for v in vector))


def validate_route(route):
    if route is None:
        return None
    if not isinstance(route, Mapping) or set(route) != {"avoid_boxes", "clearance_m"}:
        raise ValueError("route requires avoid_boxes and clearance_m")
    margin = route["clearance_m"]
    if isinstance(margin, (bool, np.bool_)) or not isinstance(margin, Real) or not 0 <= margin <= 0.20:
        raise ValueError("route.clearance_m must be finite and in 0..0.20 m")
    boxes = route["avoid_boxes"]
    if not isinstance(boxes, (list, tuple)) or not 0 <= len(boxes) <= 4:
        raise ValueError("route.avoid_boxes requires 0..4 boxes")
    normalized = []
    for box in boxes:
        if not isinstance(box, Mapping) or set(box) != {"lower_xyz_m", "upper_xyz_m"}:
            raise ValueError("route box requires lower_xyz_m and upper_xyz_m")
        lower = _finite_vector(box["lower_xyz_m"], 3, "route.lower_xyz_m")
        upper = _finite_vector(box["upper_xyz_m"], 3, "route.upper_xyz_m")
        if any(a >= b for a, b in zip(lower, upper)):
            raise ValueError("route box lower coordinates must be below upper coordinates")
        normalized.append({"lower_xyz_m": lower, "upper_xyz_m": upper})
    return {"avoid_boxes": normalized, "clearance_m": float(margin)}


def _normalize_candidate(raw: dict) -> dict:
    segment = deepcopy(dict(raw))
    segment["route"] = validate_route(segment.get("route"))
    skill, profile, grip = segment["skill"], segment["profile"], segment["gripper"]
    if skill not in SKILLS:
        raise ValueError(f"unsupported skill: {skill}")
    if profile not in PROFILES:
        raise ValueError(f"invalid profile: {profile}")
    if grip not in ("keep", "open", "close"):
        raise ValueError(f"invalid gripper: {grip}")
    if type(segment["max_steps"]) is not int or not 1 <= segment["max_steps"] <= MAX_SEGMENT_STEPS:
        raise ValueError("invalid max_steps")
    if segment["xyz_m"] is not None:
        segment["xyz_m"] = _finite_vector(segment["xyz_m"], 3, "xyz_m")
    if segment["quaternion_wxyz"] is not None:
        q = np.asarray(_finite_vector(segment["quaternion_wxyz"], 4, "quaternion_wxyz"))
        scale = float(np.max(np.abs(q)))
        if scale == 0:
            raise ValueError("quaternion_wxyz must be nonzero")
        q = q / scale
        segment["quaternion_wxyz"] = (q / _norm(q)).tolist()
    if skill in MOTION_SKILLS:
        if segment["xyz_m"] is None or grip != "keep":
            raise ValueError("arm motion requires xyz_m and gripper keep")
        if skill == "approach" and profile != "contact":
            raise ValueError("approach requires profile contact")
        if skill != "move_to_pose" and _norm(segment["xyz_m"]) > PROFILES[profile]["target_translation_m"] + 1e-12:
            raise ValueError(f"relative translation exceeds the {profile} envelope")
    else:
        if segment["xyz_m"] is not None or segment["quaternion_wxyz"] is not None:
            raise ValueError(f"{skill} requires null xyz_m and quaternion_wxyz")
        if skill == "set_gripper":
            if grip not in MIN_GRIPPER_STEPS:
                raise ValueError("set_gripper requires open or close")
        elif grip != "keep":
            raise ValueError("wait requires gripper keep")
    return segment


def _conform(value, schema, path="response"):
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                _conform(value, option, path)
                return
            except ValueError:
                pass
        raise ValueError(f"invalid {path}")
    kind = schema["type"]
    valid = {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str) and bool(value.strip()),
        "number": lambda: type(value) in (int, float) and math.isfinite(value),
        "integer": lambda: type(value) is int,
        "null": lambda: value is None,
    }[kind]()
    if not valid or ("enum" in schema and value not in schema["enum"]):
        raise ValueError(f"invalid {path}")
    if kind == "object":
        if set(value) != set(schema["properties"]):
            raise ValueError(f"missing or unexpected fields in {path}")
        for key, item in value.items():
            _conform(item, schema["properties"][key], f"{path}.{key}")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 100):
            raise ValueError(f"invalid length of {path}")
        for index, item in enumerate(value):
            _conform(item, schema["items"], f"{path}[{index}]")
    elif kind == "string":
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
            raise ValueError(f"invalid length of {path}")
    elif kind in ("number", "integer"):
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError(f"invalid range for {path}")


def validate_contract(data, *, frame_id=None, image_shape=None):
    try:
        _conform(data, harness_schema())
        result = deepcopy(data)
        status = result["status"]
        if (status == "execute") != bool(result["segments"]):
            raise ValueError("only execute has a nonempty segment queue")
        if (status == "measure") != bool(result["measurements"]):
            raise ValueError("only measure has nonempty measurements")
        if status != "execute" and result["obstacle_map"] is not None:
            raise ValueError("obstacle_map updates belong to execute responses")
        result["obstacle_map"] = validate_route(result["obstacle_map"])
        for index, segment in enumerate(result["segments"]):
            segment["id"] = f"segment_{index + 1:02d}"
            check = segment["checkpoint"]
            segment["checkpoint"] = "none" if check is None else check["state"]
            segment["checkpoint_object"] = None if check is None else check["object"]
            families, grippers = set(), set()
            for number, compact in enumerate(segment["candidates"]):
                skill = compact["skill"]
                if skill in ("open", "close"):
                    candidate = {
                        "skill": "set_gripper",
                        "xyz_m": None,
                        "quaternion_wxyz": None,
                        "gripper": skill,
                        "profile": "contact",
                        "max_steps": 16 if skill == "open" else 20,
                    }
                elif skill == "wait":
                    candidate = {
                        "skill": "wait",
                        "xyz_m": None,
                        "quaternion_wxyz": None,
                        "gripper": "keep",
                        "profile": "contact",
                        "max_steps": compact["steps"],
                    }
                else:
                    candidate = {
                        **compact,
                        "gripper": "keep",
                        "max_steps": 120 if compact["profile"] == "transit" else 80,
                    }
                candidate.update(observation_after=False, route=None)
                normalized = _normalize_candidate(candidate)
                segment["candidates"][number] = normalized
                families.add(normalized["skill"] if normalized["skill"] in ("set_gripper", "wait") else "motion")
                grippers.add(normalized["gripper"])
            if len(families) != 1 or len(grippers) != 1:
                raise ValueError("alternatives must preserve motion/gripper/wait and open/close semantics")
        ids = [item["id"] for item in result["measurements"]]
        if len(ids) != len(set(ids)):
            raise ValueError("measurement ids must be unique within a response")
        if ids and (type(frame_id) is not int or frame_id < 0):
            raise ValueError("measurements require the current nonnegative frame_id")
        for item in result["measurements"]:
            if item["kind"] == "segment" and item["query"] is None:
                raise ValueError("segment measurement requires a query")
            if item["kind"] == "surface" and all(item[key] is None for key in ("query", "region", "pixel")):
                raise ValueError("surface measurement requires query, region or pixel")
            if item["kind"] == "point" and item["pixel"] is None:
                raise ValueError("point measurement requires an explicit pixel")
            if item["kind"] == "segment" and item["pixel"] is not None:
                raise ValueError("segment measurement uses a region, not a point pixel")
            region, pixel = item["region"], item["pixel"]
            if region is not None:
                x0, y0, x1, y1 = region
                if not (0 <= x0 < x1 and 0 <= y0 < y1):
                    raise ValueError("measurement region must be an ordered positive image box")
                if image_shape is not None and (x1 > image_shape[1] or y1 > image_shape[0]):
                    raise ValueError("measurement region extends outside the source image")
            if pixel is not None:
                if min(pixel) < 0 or (
                    image_shape is not None and not (pixel[0] <= image_shape[1] - 1 and pixel[1] <= image_shape[0] - 1)
                ):
                    raise ValueError("measurement pixel extends outside the source image")
                if region is not None and not (region[0] <= pixel[0] < region[2] and region[1] <= pixel[1] < region[3]):
                    raise ValueError("measurement pixel is outside its requested region")
            item["frame_id"] = frame_id
        return result
    except ProtocolRepairError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ProtocolRepairError(f"V3 contract: {exc}", data) from None


def validate_droid_geometry_metadata(value: dict) -> dict:
    if set(value) != {"schema_version", "frame", "image", "gripper", "cameras"}:
        raise ValueError("geometry metadata keys mismatch")
    img = value["image"]
    w, h = int(img["width"]), int(img["height"])
    if w <= 0 or h <= 0:
        raise ValueError("invalid image dimensions")
    cameras = {}
    for label in ALL_CAMERAS:
        cam = value["cameras"][label]
        rot = np.asarray(cam["rotation_world_from_camera"], dtype=float)
        if rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5) or not math.isclose(
            float(np.linalg.det(rot)), 1.0, abs_tol=1e-5
        ):
            raise ValueError(f"camera {label} rotation must be proper orthonormal")
        cameras[label] = {
            "sensor_name": str(cam["sensor_name"]),
            "pose_source": str(cam["pose_source"]),
            "fovy_deg": float(cam["fovy_deg"]),
            "focal_length_px": [float(x) for x in cam["focal_length_px"]],
            "principal_point_px": [float(x) for x in cam["principal_point_px"]],
            "position_world_m": [float(x) for x in cam["position_world_m"]],
            "rotation_world_from_camera": rot.tolist(),
        }
    return {
        "schema_version": GEOMETRY_VERSION,
        "frame": "simulation_world",
        "image": {"width": w, "height": h, **_IMAGE_CONSTANTS},
        "gripper": deepcopy(DROID_GRIPPER_METADATA),
        "cameras": cameras,
    }


class ReHAMProtocol:
    """One instance per episode. All sensor fields reference the rendered 3-camera observation."""

    def __init__(self, harness):
        self.h = harness
        self.rb = harness.rb
        self.model = self.rb.model
        self.hand_to_site = HAND_TO_SITE.copy()
        self._last_hand_q = None
        self.history = deque(maxlen=HISTORY_CONTRACTS)
        harness.log(
            "v3_frame_bridge",
            hand_to_site=self.hand_to_site.tolist(),
            gripper_model=DROID_GRIPPER_METADATA["model"],
        )

    def site_rotation(self, hand_quaternion_wxyz):
        return quat_wxyz_to_mat(hand_quaternion_wxyz) @ self.hand_to_site

    def measured_pose(self, q=None):
        q = self.rb.q() if q is None else q
        site, position = self.model.site_pose(q[None])
        hand_q = mat_to_quat_wxyz(site[0] @ self.hand_to_site.T)
        if self._last_hand_q is not None and hand_q @ self._last_hand_q < 0:
            hand_q *= -1.0
        self._last_hand_q = hand_q
        f_eff = 0.5 * (q[7] - q[8])
        gap = 2.0 * (f_eff + self.model._pad_offset)
        closure = float(np.clip(1.0 - (gap - float(self.model.pad_gaps[-1])) / (float(self.model.pad_gaps[0]) - float(self.model.pad_gaps[-1])), 0.0, 1.0))
        return np.r_[position[0], hand_q, closure].tolist()

    def _calibration(self, left_fr, right_fr, wrist_fr):
        H, W, _ = left_fr.rgb.shape
        cameras = {}
        for label, frame in ((LEFT_CAMERA, left_fr), (RIGHT_CAMERA, right_fr), (WRIST_CAMERA, wrist_fr)):
            if frame.rgb.shape != (H, W, 3):
                raise ValueError(f"{label} RGB shape mismatch: {frame.rgb.shape} vs {(H, W, 3)}")
            if label == WRIST_CAMERA:
                rotations, positions = self.model.wrist_camera_pose(frame.q[None], convention="opengl")
                rotation, position = rotations[0], positions[0]
                source = "observed_robot_pose_fixed_mount"
            else:
                # OpenCV (+X right, +Y down, +Z forward) -> OpenGL (+X right, +Y up, -Z forward)
                rotation = frame.T_wc[:3, :3] @ np.diag([1.0, -1.0, -1.0])
                position = frame.T_wc[:3, 3]
                source = "fixed_world_camera"
            fx, fy = float(frame.K[0, 0]), float(frame.K[1, 1])
            fovy_deg = float(np.degrees(2.0 * np.arctan((0.5 * H) / fy)))
            # Integer pixel centers: edge principal point K[0,2] - 0.5, K[1,2] - 0.5
            cx = float(frame.K[0, 2] - 0.5)
            cy = float(frame.K[1, 2] - 0.5)
            cameras[label] = {
                "sensor_name": ROBOLAB_CAMERA_MAP[label],
                "pose_source": source,
                "fovy_deg": fovy_deg,
                "focal_length_px": [fx, fy],
                "principal_point_px": [cx, cy],
                "position_world_m": position.tolist(),
                "rotation_world_from_camera": rotation.tolist(),
            }
        return validate_droid_geometry_metadata({
            "schema_version": GEOMETRY_VERSION,
            "frame": "simulation_world",
            "image": {"width": W, "height": H, **_IMAGE_CONSTANTS},
            "gripper": DROID_GRIPPER_METADATA,
            "cameras": cameras,
        })

    def _capabilities(self):
        from .measure import VISION_CAPABILITIES

        caps = {
            "control_hz": CONTROL_HZ,
            "execution_clock": EXECUTION_CLOCK,
            "skills": list(SKILLS),
            "profiles": deepcopy(PROFILES),
            "minimum_gripper_steps": deepcopy(MIN_GRIPPER_STEPS),
            "vision": VISION_CAPABILITIES,
            "batch_execution": "measured motion arrival or finger-gap settling; native duration labels are not step caps; wait takes its specified steps unless interrupted; visual checkpoints return to Astra",
            "grasp_evidence": "finger gap and RGB; stable gap does not establish holding",
            "environment_constraints": "TRACE whole-arm and attached payload on RGB-D voxels (optional extra transit boxes); contact guards arm and palm against observed RGB-D obstacles",
            "robot_constraints": "known DROID joints and sampled self geometry",
        }
        if config.on("protocol_feedback"):
            from .levels import GOAL_TOL  # F3's lateral limit is levels.GOAL_TOL[0] (plan §2.3)

            # P1 (plan §2.6): the contact profile as v9 executes it (F2 empty-hand law, F3 standoff relay)
            caps["profiles"]["contact"].update(
                empty_hand_setpoint_speed_m_s=config.P_CONTACT_LEASH.v_free,
                empty_hand_lead_m=[config.P_CONTACT_LEASH.L_floor_m, config.P_CONTACT_LEASH.L_cap_m],
                standoff_relay_m={"axial_extra": config.P_STANDOFF_RELAY.eps_relay_m, "lateral_max": GOAL_TOL[0]},
            )
        return caps

    def execution_timing(self, step):
        step = int(step)
        max_steps = getattr(self.rb, "max_steps", None)
        max_steps = int(max_steps) if max_steps is not None else None
        steps_remaining = max(0, max_steps - step) if max_steps is not None else None
        return {
            "control_hz": CONTROL_HZ,
            "executed_steps": step,
            "max_steps": max_steps,
            "steps_remaining": steps_remaining,
            "executed_s": round(step / CONTROL_HZ, 3),
            "execution_budget_s": round(max_steps / CONTROL_HZ, 3) if max_steps is not None else None,
            "execution_remaining_s": round(steps_remaining / CONTROL_HZ, 3) if steps_remaining is not None else None,
        }

    def request(self, left_fr, right_fr, wrist_fr, context):
        if not (
            left_fr.step == right_fr.step == wrist_fr.step == self.rb.steps
            and np.array_equal(left_fr.q, right_fr.q)
            and np.array_equal(left_fr.q, wrist_fr.q)
        ):
            raise ValueError("V3 RGB views and proprioception must refer to one robot state")
        if set(context) - CONTEXT_KEYS:
            raise ValueError(f"unexpected V3 context keys: {set(context) - CONTEXT_KEYS}")
        step = int(left_fr.step)
        timing = {**context.get("timing", {}), **self.execution_timing(step)}
        max_steps, steps_remaining = timing["max_steps"], timing["steps_remaining"]
        current = _public({
            **context,
            "task_prompt": self.h.instruction,
            "step": step,
            "max_steps": max_steps,
            "steps_remaining": steps_remaining,
            "timing": timing,
            "frame_id": step,
            "gripper_command": "close" if self.rb.grip_cmd > 0 else "open",
            "capabilities": self._capabilities(),
        })
        fields = {
            "request": "harness",
            "task": self.h.instruction,
            "step": step,
            "max_steps": max_steps,
            "steps_remaining": steps_remaining,
            "frame_id": step,
            "robot_pose_wxyz": self.measured_pose(left_fr.q),
            "measured_gap_mm": round(1000.0 * self.rb.finger_opening(), 2),
            "finger_joint_rad": round(self.rb.finger_joint_rad(), 5),
            "joint_position_rad": left_fr.q[:7].tolist(),
            "joint_velocity_rad_s": self.rb.joint_vel()[:7].tolist(),
            "geometry": self._calibration(left_fr, right_fr, wrist_fr),
            "context": current,
        }
        if config.on("protocol_feedback"):
            fields = p1_compact_fields(fields)
        content = [text_part(json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":")))]
        for label, frame in (
            ("External left (over_shoulder_left_camera)", left_fr),
            ("External right (over_shoulder_right_camera)", right_fr),
            ("Wrist (wrist_cam)", wrist_fr),
        ):
            content.extend((
                text_part(f"{label} upright RGB, frame {step}, observation step {step}"),
                image_part(frame.rgb),
            ))
        self.h.log(
            "v3_request",
            frame_id=step,
            history_contracts=len(self.history),
            calibration=GEOMETRY_VERSION,
            wrist_pose_source=fields["geometry"]["cameras"][WRIST_CAMERA]["pose_source"],
            robot_pose_wxyz=fields["robot_pose_wxyz"],
            measured_gap_mm=fields["measured_gap_mm"],
        )
        raw, _ = self.h.astra.call(
            FORMAT_NAME,
            instructions(),
            content,
            harness_schema(),
            effort=self.h.astra.effort,
            history=list(self.history),
        )
        answer = validate_contract(raw, frame_id=step, image_shape=left_fr.rgb.shape[:2])
        summary = {
            "historical_contract_frame": step,
            "steps_remaining": steps_remaining,
            "status": answer["status"],
            "why": answer["why"][:240],
            "segments": [
                {k: s[k] for k in ("id", "object", "checkpoint")}
                | {"skill": s["candidates"][0]["skill"], "candidate_count": len(s["candidates"])}
                for s in answer["segments"]
            ],
            "measurement_intents": [
                {k: m[k] for k in ("id", "kind", "query", "view", "frame_id")}
                for m in answer["measurements"]
            ],
        }
        self.history.append({"role": "assistant", "content": json.dumps(summary, ensure_ascii=False)})
        return answer
