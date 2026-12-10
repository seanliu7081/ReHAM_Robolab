"""Regression coverage for measured background rays and reversible out-of-view headroom."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab.droid_sim import Frame
from reham_robolab.perception import FREE, OCC, UNKNOWN, SceneMap


def camera_frame(depth):
    # Optical axis coincides with world +z. The central object has a clean three-pixel border.
    K = np.array([[20., 0., 4.5], [0., 20., 4.5], [0., 0., 1.]])
    return Frame("external_left", np.zeros((*depth.shape, 3), np.uint8), depth, K, np.eye(4),
                 np.zeros(depth.shape, bool), 0, np.zeros(9))


@pytest.mark.parametrize("background", [np.inf, 10.0, 12.5])
def test_background_removes_departed_surface_and_occupancy(background):
    scene = SceneMap([-.15, -.15, 0], [.15, .15, .70], res=.01)
    depth = np.full((9, 9), np.inf)
    depth[2:7, 2:7] = .40
    scene.integrate(camera_frame(depth))
    scene.finalize()
    assert len(scene.cloud) == 25
    occupied = tuple(scene.index(scene.cloud).T)
    # A missing reading or foreground occlusion cannot establish that an old surface has gone.
    for invalid in (np.nan, 0.0, .02):
        scene.integrate(camera_frame(np.full_like(depth, invalid)))
    occluded = camera_frame(np.full_like(depth, .20))
    occluded.robot_mask.fill(True)
    scene.integrate(occluded)
    scene.finalize()
    assert len(scene.cloud) == 25
    assert np.all(scene.state[occupied] == OCC)
    scene.integrate(camera_frame(np.full_like(depth, background)))
    scene.finalize()
    assert len(scene.cloud) == 0
    assert np.all(scene.state[occupied] == FREE)


def column_camera(x_min, x_max, depth, hits=()):
    """An orthographic frustum covering a slice in x. Optical depth is world z."""
    def project(points):
        inside = (points[:, 0] >= x_min) & (points[:, 0] < x_max)
        return np.column_stack((np.where(inside, 1., -1.), np.ones(len(points)))), points[:, 2]

    points = np.asarray(hits, float).reshape(-1, 3)
    return SimpleNamespace(depth=np.full((3, 3), depth), robot_mask=np.zeros((3, 3), bool),
                           project=project,
                           backproject=lambda mask: (points, np.ones((len(points), 2), int)))


def test_sky_prior_retracts_for_new_frustum_and_nearby_shelf_across_batches():
    scene = SceneMap([0., 0., 0.], [.8, .12, .8], res=.02, table_z=0.)
    scene.out_of_view_free_z = .12

    def voxel(x, z=.67):
        return tuple(scene.index([x, .05, z]))

    scene.integrate(column_camera(.0, .20, .25))
    scene.finalize()
    assert scene.seen[voxel(.11)] and scene.state[voxel(.11)] == UNKNOWN
    assert scene.prior_free[voxel(.29)] and scene.prior_free[voxel(.43)]

    # A second view puts a former sky cell in the occluded region behind its first return.
    scene.integrate(column_camera(.26, .32, .23))
    scene.integrate(column_camera(.50, .52, .43, [[.51, .05, .43]]))
    scene.finalize()
    assert scene.seen[voxel(.29)] and scene.state[voxel(.29)] == UNKNOWN
    assert not scene.seen[voxel(.43)] and scene.state[voxel(.43)] == UNKNOWN
    assert not scene.seen[voxel(.41)] and scene.state[voxel(.41)] == UNKNOWN  # exactly 0.10 m from the shelf
    assert scene.prior_free[voxel(.39)]  # 0.12 m from the shelf
    assert scene.state[voxel(.51, .43)] == OCC
    assert scene.state[voxel(.25)] == FREE and scene.prior_free[voxel(.25)]
    assert scene.state[voxel(.25, .07)] == UNKNOWN

    # Actual free-space evidence persists beside the shelf where the sky prior is forbidden.
    scene.integrate(column_camera(.42, .44, np.inf))
    scene.finalize()
    scene.integrate(column_camera(.70, .74, .18))
    scene.finalize()
    assert scene.state[voxel(.43)] == FREE and not scene.prior_free[voxel(.43)]
    assert scene.state[voxel(.45)] == UNKNOWN
    assert scene.state[voxel(.51, .43)] == OCC


def test_base_prior_preserves_measured_and_inferred_solids_and_sweep_evidence():
    scene = SceneMap([0., 0., 0.], [.35, .35, .6], res=.01, table_z=0.)
    scene.robot_zone = (.15, .15, .14, .0, .45)
    hit = tuple(scene.index([.175, .175, .195]))
    inferred = tuple(scene.index([.175, .175, .085]))
    swept = np.array([[.075, .145, .155]])
    cell = tuple(scene.index(swept[0]))
    scene.state[hit] = OCC
    scene.finalize()
    assert scene.state[hit] == OCC
    assert scene.inferred[inferred] and scene.state[inferred] == UNKNOWN
    assert scene.state[cell] == FREE and scene.prior_free[cell]
    scene.carve_points(swept, radius=0.0)
    scene.robot_zone = None
    scene.finalize()
    assert scene.state[cell] == FREE and not scene.prior_free[cell]
    assert scene.state[hit] == OCC


def test_off_table_low_surface_retracts_only_unseen_headroom():
    scene = SceneMap([0., 0., 0.], [.9, .3, .75], res=.01, table_z=0.,
                     table_xy=(.05, .40, .04, .26))
    scene.out_of_view_free_z = .12
    cell = lambda x, z: tuple(scene.index([x, .155, z]))
    scene.finalize()
    assert scene.prior_free[cell(.625, .685)]

    # A side-looking camera observes the opening but cannot see its ceiling.
    f = column_camera(.0, .90, np.inf)
    f.project = lambda p: (np.column_stack((np.where(p[:, 2] < .48, 1., -1.), np.ones(len(p)))), p[:, 0])
    scene.integrate(f)
    scene.add_surface(np.array([[.255, .155, .105], [.425, .155, .105], [.625, .155, .105]]))
    scene.finalize()
    assert scene.state[cell(.625, .105)] == OCC
    assert scene.seen[cell(.625, .35)] and scene.state[cell(.625, .35)] == FREE
    assert not scene.seen[cell(.625, .685)] and scene.state[cell(.625, .685)] == UNKNOWN
    assert scene.state[cell(.525, .685)] == UNKNOWN     # exactly 10 cm from the structure
    assert scene.prior_free[cell(.515, .685)]           # just beyond its buffer
    assert scene.prior_free[cell(.255, .685)] and scene.prior_free[cell(.425, .685)]
