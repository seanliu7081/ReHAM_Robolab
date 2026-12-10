"""ReHAM execution harness for RoboLab-120 (DROID Franka + Robotiq 2F-85, TRACE planner)."""
from importlib import import_module

# The launcher and output validators run before Kit startup, when importing
# simulator-dependent policy modules can initialize CUDA prematurely.
_EXPORTS = {
    "ALL_CAMERAS": ".droid_sim",
    "LEFT_CAMERA": ".droid_sim",
    "RIGHT_CAMERA": ".droid_sim",
    "WRIST_CAMERA": ".droid_sim",
    "DroidControllerModel": ".droid_model",
    "DroidRobotModel": ".droid_model",
    "DroidSelfCollisionCheck": ".droid_model",
    "DroidSimRobot": ".droid_sim",
    "Frame": ".droid_sim",
    "ReHAMHarness": ".reham",
    "ReHAMMotion": ".reham",
    "ReHAMProtocol": ".protocol",
    "run_reham": ".reham",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
