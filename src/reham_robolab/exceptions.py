"""Shared lightweight constants and exceptions for reham_robolab."""
from __future__ import annotations

TRANSIT = {
    "arm": 0.02,
    "palm": 0.02,
    "finger": 0.015,
    "payload": 0.015,
    "plane_arm": 0.03,
    "plane_palm": 0.02,
    "plane_finger": 0.015,
    "plane_payload": 0.012,
}
NEAR = {
    "arm": 0.008,
    "palm": 0.008,
    "finger": 0.004,
    "payload": 0.004,
    "plane_arm": 0.015,
    "plane_palm": 0.008,
    "plane_finger": 0.002,
    "plane_payload": 0.001,
}


class StageFailure(Exception):
    def __init__(self, reason, **info):
        super().__init__(reason)
        self.reason = reason
        self.info = info


class EpisodeStopped(BaseException):
    """Unwind a policy waiting for acknowledgement of its final published action.

    Raised by eval_client.ReHAMInferenceClient when RoboLab ends the episode. Inside the harness it can only come out
    of a robot step (the publish of an action): the official loop stepped the environment with that action before it
    stopped, so the environment has taken one action more than rb.steps counts (rb.steps grows on acknowledgement)."""
