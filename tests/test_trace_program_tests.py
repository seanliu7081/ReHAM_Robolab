"""TRACE program tests: a flat harness term in open air is not a finding (rev 6.6.1 defect fix).

M2 PutTwoMugsOnShelfTask crashed at step 1424: a carry at z ~ 1 m put the palm, finger and payload spheres above the
map's top, where the field is the constant open-air value, so the harness's known_* (unknown-space) require terms had
zero gradient, the theta-dependence test flagged them and tracemotion.drop() raised. The test still vets agent-authored
(language) terms, and its random draws do not depend on a term's source."""
import numpy as np
import torch

from traceplan.contract import GROUPS, Entity, SceneSnapshot, Spheres, Term
from traceplan.program import Program, run_program_tests
from traceplan.spline import SE3Spline


def _snap():
    n, res = (20, 20, 10), 0.04                       # 0.8 x 0.8 x 0.4 m, top at z = 0.4
    occ = np.zeros(n, bool)
    unknown = np.zeros(n, bool)
    unknown[8:12, 8:12, 0:3] = True                   # a patch of unseen space near the floor
    labels = np.zeros(n, np.int32)
    shadow = np.zeros(n, np.int32)
    ent = Entity("box", 1, np.array([[0.4, 0.4, 0.05], [0.42, 0.42, 0.07]]), np.eye(3) * 1e-6)
    return SceneSnapshot(1, np.zeros(3), res, occ, unknown, labels, shadow, 0.0, {"box": ent})


def _bodies():
    c = np.array([[0.0, 0.0, -0.02], [0.0, 0.0, 0.02]])
    return Spheres(c, np.full(2, 0.01), np.full(2, GROUPS.index("palm")))


def _known(src):
    return Term("known_palm", "clearance", {"body": "palm", "field": {"exclude": [], "only": None, "unknown": True},
                                            "margin": 0.01, "zone": 0.05},
                "ineq", "require", src=src, sigma=0.002, param="margin", unit="m")


def _run(z, src, seed=0):
    snap = _snap()
    R = np.eye(3)
    p0, pg = np.array([0.40, 0.40, z]), np.array([0.45, 0.35, z + 0.03])
    prog = Program([_known(src)], None, ())
    rng = np.random.default_rng(seed)
    found = run_program_tests(prog, snap, lambda: SE3Spline(R, p0, R, pg, 4, False, device="cpu",
                                                            dtype=torch.float64), _bodies(), rng)
    return found, rng.bit_generator.state


def test_harness_term_in_open_air_is_not_a_finding():
    found, _ = _run(0.9, "perception")
    assert [f for f in found if f["test"] == "theta_dependence"] == []


def test_language_term_in_open_air_is_still_flagged():
    found, _ = _run(0.9, "language")
    assert [f["term"] for f in found if f["test"] == "theta_dependence"] == ["known_palm"]


def test_term_below_the_top_has_a_gradient_either_way():
    for src in ("perception", "language"):
        found, _ = _run(0.25, src)
        assert [f for f in found if f["test"] == "theta_dependence"] == []


def test_random_draws_do_not_depend_on_the_term_source():
    for z in (0.25, 0.9):
        assert _run(z, "perception")[1] == _run(z, "language")[1]
