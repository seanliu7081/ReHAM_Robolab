"""Rule out static tactile hypotheses inside the robot at a measured encoder pose."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class MeasuredRobotSweep:
    """Look up proven solid interiors in link coordinates, without filling CAD concavities."""

    def __init__(self, model, pitch=.003):
        self.model, self.pitch = model, pitch
        self.interiors = {}
        self.bounds = {}
        for body, meshes in enumerate(model.body_meshes):
            if meshes:
                vertices = np.concatenate([v for v, _ in meshes])
                self.bounds[body] = (vertices.min(0), vertices.max(0))

    def _interior(self, body):
        import trimesh

        shells = []
        for vertices, faces in self.model.body_meshes[body]:
            mesh = trimesh.Trimesh(vertices, faces, process=True)
            shells.extend(part for part in mesh.split(only_watertight=False, repair=False)
                          if part.is_watertight and part.is_winding_consistent and len(part.faces) >= 4
                          and abs(part.volume) > 1e-12)
        if not shells:
            return None
        solid = trimesh.util.concatenate(shells)
        # Subtriangle edges are shorter than a voxel. Every original face lies within
        # one cell of a sampled vertex on every axis. Exclude this entire boundary band.
        voxels = solid.voxelized(self.pitch, max_iter=None, edge_factor=1.5)
        offset = np.rint(voxels.translation / self.pitch).astype(int) - 2
        boundary = ndimage.binary_dilation(np.pad(voxels.matrix, 2), structure=np.ones((3, 3, 3), bool))
        regions, count = ndimage.label(~boundary)
        inside = np.zeros(count + 1, bool)
        ids, representatives = [], []
        outside = regions[0, 0, 0]
        for region, bounds in enumerate(ndimage.find_objects(regions), 1):
            if region != outside:
                start = np.array([s.start for s in bounds])
                cell = start + np.argwhere(regions[bounds] == region)[0]
                representatives.append((offset + cell) * self.pitch)
                ids.append(region)
        if ids:
            # Dilation can close a narrow opening. Classify each disconnected region
            # against the original watertight triangles, even when surrounded by voxels.
            inside[ids] = solid.contains(np.asarray(representatives))
        return offset, inside[regions], boundary, solid

    def contains(self, points, poses):
        """A positive answer requires an actual measured pose and a certified interior cell."""
        rotation, position = poses
        points = np.asarray(points)
        hit = np.zeros(len(points), bool)
        for body, (low, high) in self.bounds.items():
            remaining = np.flatnonzero(~hit)
            if not len(remaining):
                break
            for start in range(0, len(rotation), 64):
                t = slice(start, start + 64)
                local = (points[remaining] - position[t, body, None]) @ rotation[t, body]
                time_ids, point_ids = np.where(np.all((local >= low) & (local <= high), axis=2))
                if not len(time_ids):
                    continue
                if body not in self.interiors:
                    self.interiors[body] = self._interior(body)
                grid = self.interiors[body]
                if grid is None:
                    break
                offset, interior, boundary, solid = grid
                index = np.rint(local[time_ids, point_ids] / self.pitch).astype(int) - offset
                # Bounds for the original body can include open mesh decorations.
                valid = np.all((index >= 0) & (index < interior.shape), axis=1)
                index = tuple(index[valid].T)
                ids = remaining[point_ids[valid]]
                hit[ids[interior[index]]] = True
                # Cells touching the original surface carry no coarse sign. Check
                # their actual (unrounded) local positions against the closed faces.
                uncertain = np.flatnonzero(boundary[index] & ~hit[ids])
                if len(uncertain):
                    local_valid = local[time_ids[valid], point_ids[valid]]
                    for batch in np.array_split(uncertain, (len(uncertain)+95)//96):
                        batch = batch[~hit[ids[batch]]]
                        if not len(batch):
                            continue
                        xyz, inverse = np.unique(local_valid[batch], axis=0, return_inverse=True)
                        contained = solid.contains(xyz)
                        if contained.any():
                            distances = solid.nearest.on_surface(xyz[contained])[1]
                            contained[contained] = distances > .0005
                            hit[ids[batch][contained[inverse]]] = True
                remaining = remaining[~hit[remaining]]
                if not len(remaining):
                    break
        return hit
