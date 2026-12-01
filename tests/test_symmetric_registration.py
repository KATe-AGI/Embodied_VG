from __future__ import annotations

import math
import unittest

import numpy as np

from plug_vg.symmetric_registration import (
    build_profile_grid,
    canonical_rotation_from_axis,
    register_symmetric_points,
)


def _synthetic_stepped_plug() -> tuple[np.ndarray, np.ndarray]:
    """Build an asymmetric stepped cylinder (radius jumps distinguish head from tail)."""
    pts, nrms = [], []
    angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    for x in np.linspace(-0.08, 0.09, 60):
        r = 0.030 if 0.02 <= x <= 0.055 else (0.016 if x < -0.04 else 0.022)
        for th in angles:
            cy, sz = math.cos(th), math.sin(th)
            pts.append([x, r * cy, r * sz])
            nrms.append([0.0, cy, sz])
    return np.asarray(pts, dtype=np.float64), np.asarray(nrms, dtype=np.float64)


class SymmetricRegistrationTests(unittest.TestCase):
    def test_canonical_rotation_preserves_directed_axis(self) -> None:
        axis = np.asarray([0.2, -0.3, 0.9], dtype=np.float64)
        axis /= np.linalg.norm(axis)

        rotation = canonical_rotation_from_axis(axis)

        np.testing.assert_allclose(rotation[:, 0], axis, atol=1e-12)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0)

    def test_profile_grid_is_invariant_to_roll_about_x(self) -> None:
        x = np.linspace(-0.05, 0.08, 20)
        angle = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        points = np.asarray(
            [[item, 0.03 * np.cos(theta), 0.03 * np.sin(theta)] for item in x for theta in angle]
        )
        rolled = points.copy()
        rolled[:, 1] = points[:, 2]
        rolled[:, 2] = -points[:, 1]

        first = build_profile_grid(points)
        second = build_profile_grid(rolled)

        np.testing.assert_array_equal(first.distances_m, second.distances_m)
        self.assertEqual(first.axial_min_m, second.axial_min_m)
        self.assertEqual(first.radial_max_m, second.radial_max_m)

    def test_end_to_end_registration_recovers_pose_and_respects_up_prior(self) -> None:
        model_pts, model_nrms = _synthetic_stepped_plug()
        camera = {
            "fx": 1000.0,
            "fy": 1000.0,
            "cx": 320.0,
            "cy": 240.0,
            "depth_scale": 0.001,
            "image_width": 640,
            "image_height": 480,
        }
        gt_axis = np.asarray([0.85, -0.45, 0.27], dtype=np.float64)
        gt_axis /= np.linalg.norm(gt_axis)
        gt_rot = canonical_rotation_from_axis(gt_axis)
        gt_origin = np.asarray([0.02, -0.01, 0.72], dtype=np.float64)

        pts_cam = model_pts @ gt_rot.T + gt_origin
        nrms_cam = model_nrms @ gt_rot.T
        front = nrms_cam[:, 2] < -0.15
        vis_pts = pts_cam[front]

        depth = np.zeros((480, 640), dtype=np.uint16)
        mask = np.zeros((480, 640), dtype=bool)
        u = np.rint(camera["fx"] * vis_pts[:, 0] / vis_pts[:, 2] + camera["cx"]).astype(int)
        v = np.rint(camera["fy"] * vis_pts[:, 1] / vis_pts[:, 2] + camera["cy"]).astype(int)
        ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
        for px, py, pz in zip(u[ok], v[ok], vis_pts[ok, 2]):
            val = int(round(pz * 1000.0))
            if depth[py, px] == 0 or val < depth[py, px]:
                depth[py, px] = val
            mask[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3] = True

        status, t_pred, quality = register_symmetric_points(
            model_pts,
            vis_pts[::2],
            mask,
            depth,
            camera,
            device="cpu",
            model_normals=model_nrms,
            voxel_size_m=0.004,
            axis_up_camera=gt_axis,
        )
        self.assertEqual(status, "ok")
        self.assertIsNotNone(t_pred)
        assert t_pred is not None
        ep_mm = float(np.linalg.norm(t_pred[:3, 3] - gt_origin) * 1000.0)
        ea_deg = math.degrees(math.acos(float(np.clip(np.dot(t_pred[:3, 0], gt_axis), -1.0, 1.0))))
        self.assertLess(ep_mm, 3.0)
        self.assertLess(ea_deg, 3.0)
        self.assertEqual(quality["registration_strategy"], "coarse_profile_robust_p2pl_icp_rgbd_verify")


if __name__ == "__main__":
    unittest.main()
