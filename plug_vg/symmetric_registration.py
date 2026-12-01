"""Mainstream 3D CAD registration:
1. Cached GPU 5-DoF profile proposal + Pose NMS
2. Parallel Multi-scale Open3D Robust Point-to-Plane ICP (with backface culling)
3. Hole-free Occlusion-aware RGB-D verification & multiscale local refinement
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .robot_transform import round_list


@dataclass(frozen=True)
class ProfileGrid:
    distances_m: np.ndarray
    axial_min_m: float
    axial_max_m: float
    radial_min_m: float
    radial_max_m: float


@dataclass
class _ModelCacheEntry:
    profile: ProfileGrid
    points_icp: np.ndarray
    normals_icp: np.ndarray
    points_render_f32: np.ndarray
    grid_tensors: dict[str, Any]


@dataclass(frozen=True)
class _DepthROI:
    x0: int
    y0: int
    stride: int
    target_sub: np.ndarray
    scene_sub: np.ndarray
    obs_valid: np.ndarray
    supported: np.ndarray
    n_supported: int


_MODEL_CACHE: dict[tuple[int, tuple[int, ...], float, float, bool], _ModelCacheEntry] = {}
_K3 = np.ones((3, 3), dtype=np.uint8)


def canonical_rotation_from_axis(axis_camera: np.ndarray) -> np.ndarray:
    """Return a deterministic right-handed rotation whose X column is ``axis_camera``."""

    x_axis = np.asarray(axis_camera, dtype=np.float64)
    x_axis = x_axis / np.linalg.norm(x_axis)
    seed = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(seed, x_axis))) > 0.9:
        seed = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    y_axis = seed - float(np.dot(seed, x_axis)) * x_axis
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def build_profile_grid(model_points: np.ndarray, resolution_m: float = 0.0005) -> ProfileGrid:
    """Build an unsigned axial/radial surface-distance grid from a grasp-X CAD cloud."""

    from scipy.ndimage import binary_dilation, distance_transform_edt

    pts = np.asarray(model_points, dtype=np.float64)
    axial = pts[:, 0]
    radial = np.linalg.norm(pts[:, 1:3], axis=1)
    axial_min = float(axial.min() - 0.01)
    axial_max = float(axial.max() + 0.01)
    radial_max = float(radial.max() + 0.01)
    width = int(np.ceil((axial_max - axial_min) / resolution_m)) + 1
    height = int(np.ceil(radial_max / resolution_m)) + 1
    occupied = np.zeros((height, width), dtype=bool)
    ax_idx = np.clip(np.round((axial - axial_min) / resolution_m).astype(np.int64), 0, width - 1)
    rad_idx = np.clip(np.round(radial / resolution_m).astype(np.int64), 0, height - 1)
    occupied[rad_idx, ax_idx] = True
    occupied = binary_dilation(occupied, iterations=1)
    distances = distance_transform_edt(~occupied) * float(resolution_m)
    return ProfileGrid(
        distances_m=np.asarray(distances, dtype=np.float32),
        axial_min_m=axial_min,
        axial_max_m=axial_max,
        radial_min_m=0.0,
        radial_max_m=radial_max,
    )


def _estimate_outward_normals(points: np.ndarray) -> np.ndarray:
    """Estimate outward surface normals for CAD clouds without precomputed normals."""

    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.006, 0.05 * extent), max_nn=30)
    )
    normals = np.asarray(pcd.normals, dtype=np.float64)
    radial = points - np.column_stack([points[:, 0], np.zeros(len(points)), np.zeros(len(points))])
    radial_norm = np.linalg.norm(radial, axis=1, keepdims=True)
    ref = np.where(radial_norm > 1e-4, radial, points - points.mean(axis=0))
    flip = np.sum(normals * ref, axis=1) < 0.0
    normals[flip] *= -1.0
    return normals / np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)


def _cached_model_assets(
    model_points: np.ndarray,
    model_normals: np.ndarray | None,
) -> _ModelCacheEntry:
    pts = np.asarray(model_points, dtype=np.float64)
    has_n = model_normals is not None and len(model_normals) == len(pts)
    key = (id(model_points), pts.shape, float(pts[0, 0]), float(pts[-1, 0]), has_n)
    entry = _MODEL_CACHE.get(key)
    if entry is not None:
        return entry

    profile = build_profile_grid(pts)
    if len(pts) > 10000:
        idx = np.linspace(0, len(pts) - 1, 10000, dtype=np.int64)
        pts_icp = np.ascontiguousarray(pts[idx], dtype=np.float64)
        nrm_icp = np.ascontiguousarray(model_normals[idx], dtype=np.float64) if has_n else _estimate_outward_normals(pts_icp)
    else:
        pts_icp = np.ascontiguousarray(pts, dtype=np.float64)
        nrm_icp = np.ascontiguousarray(model_normals, dtype=np.float64) if has_n else _estimate_outward_normals(pts_icp)

    if len(pts) > 12000:
        ridx = np.linspace(0, len(pts) - 1, 12000, dtype=np.int64)
        pts_render_f32 = np.ascontiguousarray(pts[ridx], dtype=np.float32)
    else:
        pts_render_f32 = np.ascontiguousarray(pts_icp, dtype=np.float32)

    entry = _ModelCacheEntry(
        profile=profile,
        points_icp=pts_icp,
        normals_icp=nrm_icp,
        points_render_f32=pts_render_f32,
        grid_tensors={},
    )
    if len(_MODEL_CACHE) > 8:
        _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = entry
    return entry


def _fibonacci_directions(count: int) -> np.ndarray:
    idx = np.arange(int(count), dtype=np.float64)
    phi = (1.0 + np.sqrt(5.0)) * 0.5
    z = 1.0 - 2.0 * (idx + 0.5) / float(count)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = 2.0 * np.pi * idx / phi
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])


def _torch_device(device: Any):
    import torch

    val = "" if device is None else str(device).strip().lower()
    if val == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if val.startswith("cuda:"):
        return torch.device(val)
    if val and val.split(",", 1)[0].isdigit():
        return torch.device(f"cuda:{val.split(',', 1)[0]}")
    return torch.device("cuda:0")


def _pose_matrix(axis_camera: np.ndarray, origin_camera_m: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = canonical_rotation_from_axis(axis_camera)
    t[:3, 3] = origin_camera_m
    return t


def _build_depth_roi(
    target_mask: np.ndarray,
    depth_raw: np.ndarray,
    depth_scale: float,
    bbox: tuple[int, int, int, int],
    stride: int = 3,
) -> _DepthROI:
    """Pre-slice a padded stride-subsampled ROI once per frame for fast repeated RGB-D scoring."""

    h, w = target_mask.shape
    tx0, ty0, tx1, ty1 = bbox
    pad = max(60, int(0.35 * max(tx1 - tx0, ty1 - ty0)))
    x0, y0 = max(0, tx0 - pad), max(0, ty0 - pad)
    x1, y1 = min(w, tx1 + pad), min(h, ty1 + pad)
    target_sub = np.ascontiguousarray(target_mask[y0:y1:stride, x0:x1:stride], dtype=bool)
    scene_sub = np.ascontiguousarray(
        depth_raw[y0:y1:stride, x0:x1:stride].astype(np.float32) * np.float32(depth_scale)
    )
    obs_valid = np.isfinite(scene_sub) & (scene_sub > np.float32(0.10)) & (scene_sub < np.float32(1.35))
    supported = target_sub & obs_valid
    return _DepthROI(
        x0=x0,
        y0=y0,
        stride=stride,
        target_sub=target_sub,
        scene_sub=scene_sub,
        obs_valid=obs_valid,
        supported=supported,
        n_supported=int(np.count_nonzero(supported)),
    )


def _propose_coarse_candidates(
    model_points: np.ndarray,
    scene_points: np.ndarray,
    cache: _ModelCacheEntry,
    mask_roi: np.ndarray,
    camera: dict[str, Any],
    device: Any = None,
    voxel_size_m: float = 0.004,
) -> list[dict[str, Any]]:
    """Fast GPU multi-start 5-DoF profile optimization using cached distance field."""

    import torch
    import torch.nn.functional as F

    pts = np.asarray(scene_points, dtype=np.float64)
    if len(pts) > 500:
        pts = pts[np.linspace(0, len(pts) - 1, 500, dtype=np.int64)]

    centered = pts - pts.mean(axis=0)
    _, evecs = np.linalg.eigh(np.cov(centered.T))
    seed_blocks = [_fibonacci_directions(32), evecs.T, -evecs.T, np.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])]

    ys_m, xs_m = np.nonzero(mask_roi[::2, ::2])
    if len(xs_m) >= 16:
        xy = np.column_stack([xs_m / float(camera["fx"]), ys_m / float(camera["fy"])])
        _, e2 = np.linalg.eigh(np.cov(xy.T))
        img_axis = e2[:, -1]
        tilts = np.asarray([-1.0, -0.45, 0.0, 0.45, 1.0], dtype=np.float64)
        img_dirs = np.column_stack([np.tile(img_axis, (len(tilts), 1)), tilts])
        img_dirs /= np.linalg.norm(img_dirs, axis=1, keepdims=True)
        seed_blocks.extend([img_dirs, -img_dirs])
    directions = np.vstack(seed_blocks)

    anchors = np.linspace(float(model_points[:, 0].min()), float(model_points[:, 0].max()), 4)
    init_axes = np.repeat(directions, len(anchors), axis=0)
    init_origins = np.median(pts, axis=0) - init_axes * np.tile(anchors, len(directions))[:, None]

    dev = _torch_device(device)
    dev_key = str(dev)
    grid_t = cache.grid_tensors.get(dev_key)
    if grid_t is None:
        grid_t = torch.as_tensor(cache.profile.distances_m, dtype=torch.float32, device=dev)[None, None]
        cache.grid_tensors[dev_key] = grid_t

    profile = cache.profile
    inv_ax = 2.0 / (profile.axial_max_m - profile.axial_min_m)
    inv_rad = 2.0 / profile.radial_max_m
    pts_t = torch.as_tensor(pts, dtype=torch.float32, device=dev)
    axes = torch.tensor(init_axes, dtype=torch.float32, device=dev, requires_grad=True)
    origins = torch.tensor(init_origins, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([axes, origins], lr=0.010)
    scale = float(voxel_size_m) if voxel_size_m > 0 else 0.004
    grid_exp = grid_t.expand(len(axes), -1, -1, -1)

    for step in range(45):
        opt.zero_grad(set_to_none=True)
        u = axes / torch.linalg.norm(axes, dim=1, keepdim=True).clamp_min(1e-9)
        delta = pts_t[None] - origins[:, None]
        ax = (delta * u[:, None]).sum(dim=2)
        rad = torch.sqrt(torch.clamp((delta * delta).sum(dim=2) - ax * ax, min=1e-10))
        gx = (ax - profile.axial_min_m) * inv_ax - 1.0
        gy = rad * inv_rad - 1.0
        dist = F.grid_sample(
            grid_exp,
            torch.stack([gx, gy], dim=-1)[:, None],
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0, 0, :]
        outside = (
            torch.relu(profile.axial_min_m - ax)
            + torch.relu(ax - profile.axial_max_m)
            + torch.relu(rad - profile.radial_max_m)
        )
        losses = torch.log1p(torch.square((dist + outside) / scale)).mean(dim=1)
        losses.mean().backward()
        opt.step()
        if step in (22, 35):
            for group in opt.param_groups:
                group["lr"] *= 0.5

    with torch.no_grad():
        u = axes / torch.linalg.norm(axes, dim=1, keepdim=True).clamp_min(1e-9)
        delta = pts_t[None] - origins[:, None]
        ax = (delta * u[:, None]).sum(dim=2)
        rad = torch.sqrt(torch.clamp((delta * delta).sum(dim=2) - ax * ax, min=1e-10))
        gx = (ax - profile.axial_min_m) * inv_ax - 1.0
        gy = rad * inv_rad - 1.0
        dist = F.grid_sample(
            grid_exp,
            torch.stack([gx, gy], dim=-1)[:, None],
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0, 0, :]
        outside = (
            torch.relu(profile.axial_min_m - ax)
            + torch.relu(ax - profile.axial_max_m)
            + torch.relu(rad - profile.radial_max_m)
        )
        losses = torch.log1p(torch.square((dist + outside) / scale)).mean(dim=1)
        axes_np = u.cpu().numpy().astype(np.float64)
        origins_np = origins.cpu().numpy().astype(np.float64)
        losses_np = losses.cpu().numpy().astype(np.float64)

    return [
        {
            "transform": _pose_matrix(axes_np[i], origins_np[i]),
            "axis_camera": axes_np[i],
            "origin_camera_m": origins_np[i],
            "profile_loss": float(losses_np[i]),
        }
        for i in np.argsort(losses_np)
    ]


def _deduplicate_candidates(
    candidates: list[dict[str, Any]],
    limit: int,
    pos_tol_m: float,
    cos_tol: float = 0.985,
    min_opposite: int = 3,
) -> list[dict[str, Any]]:
    """Pose NMS deduplication while guaranteeing opposite-axis hypotheses."""

    kept: list[dict[str, Any]] = []
    if not candidates:
        return kept

    def is_dup(c: dict[str, Any]) -> bool:
        for k in kept:
            if (
                np.linalg.norm(c["origin_camera_m"] - k["origin_camera_m"]) < pos_tol_m
                and float(np.dot(c["axis_camera"], k["axis_camera"])) > cos_tol
            ):
                return True
        return False

    for c in candidates:
        if not is_dup(c):
            kept.append(c)
            if len(kept) >= limit:
                break

    if min_opposite > 0 and kept:
        primary_axis = kept[0]["axis_camera"]
        opp_count = sum(1 for k in kept if float(np.dot(k["axis_camera"], primary_axis)) < -0.5)
        if opp_count < min_opposite:
            for c in candidates:
                if float(np.dot(c["axis_camera"], primary_axis)) < -0.5 and not is_dup(c):
                    kept.append(c)
                    opp_count += 1
                    if opp_count >= min_opposite:
                        break
    return kept


def _refine_with_robust_icp(
    scene_pcd: Any,
    cache: _ModelCacheEntry,
    candidate: dict[str, Any],
    voxel_size_m: float,
    axis_up_camera: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Multi-scale Open3D Robust Point-to-Plane ICP with camera-facing backface culling."""

    import open3d as o3d

    t_cam_grasp = candidate["transform"]
    r_cg = t_cam_grasp[:3, :3]
    o_cam = t_cam_grasp[:3, 3]

    view_cam = o_cam / max(float(np.linalg.norm(o_cam)), 1e-6)
    view_grasp = r_cg.T @ view_cam
    front_mask = (cache.normals_icp @ view_grasp) < 0.25
    if int(np.count_nonzero(front_mask)) < 200:
        front_mask = np.ones(len(cache.points_icp), dtype=bool)

    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(cache.points_icp[front_mask])
    target_pcd.normals = o3d.utility.Vector3dVector(cache.normals_icp[front_mask])

    init_gc = np.linalg.inv(t_cam_grasp)
    v = float(voxel_size_m) if voxel_size_m > 0 else 0.004

    reg1 = o3d.pipelines.registration.registration_icp(
        scene_pcd,
        target_pcd,
        4.0 * v,
        init_gc,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.TukeyLoss(k=2.0 * v)
        ),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
    )
    reg2 = o3d.pipelines.registration.registration_icp(
        scene_pcd,
        target_pcd,
        2.0 * v,
        reg1.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.TukeyLoss(k=1.5 * v)
        ),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15),
    )

    t_refined = np.linalg.inv(np.asarray(reg2.transformation, dtype=np.float64))
    axis = t_refined[:3, 0].copy()
    axis_norm = float(np.linalg.norm(axis))
    if not np.isfinite(t_refined).all() or axis_norm < 1e-6:
        return None
    axis /= axis_norm
    if axis_up_camera is not None and float(np.dot(axis, axis_up_camera)) <= 0.0:
        return None
    return {
        "transform": t_refined,
        "axis_camera": axis,
        "origin_camera_m": t_refined[:3, 3].copy(),
        "profile_loss": float(candidate["profile_loss"]),
        "icp_fitness": float(reg2.fitness),
        "icp_rmse_m": float(reg2.inlier_rmse),
    }


def _score_candidate_rgbd(
    model_points_f32: np.ndarray,
    transform: np.ndarray,
    roi: _DepthROI,
    cam_f32: tuple[float, float, float, float],
    voxel_size_m: float,
) -> dict[str, float]:
    """Hole-free occlusion-aware RGB-D joint score on pre-sliced float32 ROI."""

    r_t = transform[:3, :3].T.astype(np.float32)
    t_v = transform[:3, 3].astype(np.float32)
    pts_cam = model_points_f32 @ r_t + t_v
    z = pts_cam[:, 2]
    valid = z > np.float32(0.05)
    if not np.any(valid):
        return {"geometry_cost": float("inf"), "visible_iou": 0.0, "depth_cost": 1.0, "depth_inlier_rate": 0.0}
    pts_cam, z = pts_cam[valid], z[valid]

    fx, fy, cx, cy = cam_f32
    inv_z = np.float32(1.0) / z
    inv_s = np.float32(1.0 / roi.stride)
    sh, sw = roi.target_sub.shape
    us = np.rint((fx * pts_cam[:, 0] * inv_z + (cx - roi.x0)) * inv_s).astype(np.int32)
    vs = np.rint((fy * pts_cam[:, 1] * inv_z + (cy - roi.y0)) * inv_s).astype(np.int32)
    in_roi = (us >= 0) & (us < sw) & (vs >= 0) & (vs < sh)
    if not np.any(in_roi):
        return {"geometry_cost": float("inf"), "visible_iou": 0.0, "depth_cost": 1.0, "depth_inlier_rate": 0.0}
    us, vs, z = us[in_roi], vs[in_roi], z[in_roi]

    z_inf = np.float32(1e6)
    rendered_z = np.full((sh, sw), z_inf, dtype=np.float32)
    np.minimum.at(rendered_z, (vs, us), z)

    raw_hit = rendered_z < np.float32(1e5)
    closed_hit = cv2.morphologyEx(raw_hit.astype(np.uint8), cv2.MORPH_CLOSE, _K3).astype(bool)
    min_nb_z = cv2.erode(rendered_z, _K3)
    filled_z = np.where(raw_hit, rendered_z, np.where(closed_hit, min_nb_z, z_inf))
    rendered = filled_z < np.float32(1e5)

    tol_m = np.float32(2.0 * float(voxel_size_m) if voxel_size_m > 0 else 0.008)
    occluded = rendered & (~roi.target_sub) & roi.obs_valid & (roi.scene_sub + tol_m < filled_z)
    vis_mask = rendered & ~occluded

    inter = int(np.count_nonzero(vis_mask & roi.target_sub))
    union = int(np.count_nonzero(vis_mask | roi.target_sub))
    vis_iou = float(inter / union) if union else 0.0

    if roi.n_supported > 0:
        max_res = np.float32(6.0 * float(voxel_size_m) if voxel_size_m > 0 else 0.024)
        diff = np.abs(roi.scene_sub[roi.supported] - filled_z[roi.supported])
        covered = rendered[roi.supported]
        trunc = np.where(covered, np.minimum(diff, max_res), max_res)
        depth_cost = float(np.mean(trunc) / max_res)
        depth_inlier_rate = float(np.count_nonzero(covered & (diff <= tol_m)) / roi.n_supported)
    else:
        depth_cost = 1.0
        depth_inlier_rate = 0.0

    geometry_cost = (1.0 - vis_iou) + 0.8 * depth_cost + 0.3 * (1.0 - depth_inlier_rate)
    return {
        "geometry_cost": float(geometry_cost),
        "visible_iou": vis_iou,
        "depth_cost": depth_cost,
        "depth_inlier_rate": depth_inlier_rate,
    }


def _refine_pose_rgbd(
    model_points_f32: np.ndarray,
    candidate: dict[str, Any],
    roi: _DepthROI,
    cam_f32: tuple[float, float, float, float],
    voxel_size_m: float,
    axis_up_camera: np.ndarray | None = None,
) -> dict[str, Any]:
    """Multiscale 5-DoF pattern-search refinement on the occlusion-aware RGB-D joint cost."""

    v = float(voxel_size_m) if voxel_size_m > 0 else 0.004
    best = dict(candidate)
    best_t = np.asarray(best["transform"], dtype=np.float64).copy()
    best_cost = float(best["geometry_cost"])

    for step_t, step_a in ((v, 0.028), (0.5 * v, 0.014), (0.25 * v, 0.007)):
        improved = True
        for _ in range(2):
            if not improved:
                break
            improved = False
            rot = best_t[:3, :3]
            pos = best_t[:3, 3]
            axis_x, axis_y, axis_z = rot[:, 0], rot[:, 1], rot[:, 2]

            neighbors: list[np.ndarray] = []
            for d_vec in (axis_x, -axis_x, axis_y, -axis_y, axis_z, -axis_z):
                tn = best_t.copy()
                tn[:3, 3] = pos + step_t * d_vec
                neighbors.append(tn)
            for tilt_vec in (axis_y, -axis_y, axis_z, -axis_z):
                new_x = axis_x + step_a * tilt_vec
                new_x = new_x / np.linalg.norm(new_x)
                if axis_up_camera is not None and float(np.dot(new_x, axis_up_camera)) <= 0.0:
                    continue
                new_y = axis_y - float(np.dot(axis_y, new_x)) * new_x
                ny_norm = float(np.linalg.norm(new_y))
                if ny_norm < 1e-6:
                    new_rot = canonical_rotation_from_axis(new_x)
                else:
                    new_y /= ny_norm
                    new_z = np.cross(new_x, new_y)
                    new_z /= np.linalg.norm(new_z)
                    new_rot = np.column_stack([new_x, new_y, new_z])
                tn = np.eye(4, dtype=np.float64)
                tn[:3, :3] = new_rot
                tn[:3, 3] = pos
                neighbors.append(tn)

            for tn in neighbors:
                sc = _score_candidate_rgbd(model_points_f32, tn, roi, cam_f32, v)
                if sc["geometry_cost"] < best_cost - 1e-6:
                    best_cost = sc["geometry_cost"]
                    best_t = tn
                    best.update(sc)
                    improved = True

    best["transform"] = best_t
    best["axis_camera"] = best_t[:3, 0] / np.linalg.norm(best_t[:3, 0])
    best["origin_camera_m"] = best_t[:3, 3].copy()
    return best


def register_symmetric_points(
    model_points: np.ndarray,
    visible_points: np.ndarray,
    target_mask: np.ndarray,
    depth_raw: np.ndarray,
    camera: dict[str, Any],
    device: Any = None,
    render_workers: int = 4,
    axis_up_camera: np.ndarray | None = None,
    model_normals: np.ndarray | None = None,
    voxel_size_m: float = 0.004,
) -> tuple[str, np.ndarray | None, dict[str, Any]]:
    """Three-stage industrial CAD registration:
    1. Cached GPU 5-DoF profile proposal + Pose NMS + RGB-D prescreen
    2. Parallel Multi-scale Open3D Robust Point-to-Plane ICP (with backface culling)
    3. Hole-free Occlusion-aware RGB-D verification + multiscale 5-DoF local refinement
    """

    scene_pts = np.asarray(visible_points, dtype=np.float64)
    if len(scene_pts) < 20:
        return "failed", None, {"reason": "not_enough_points_for_symmetric_registration"}
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[:, :, 0]
    mask = np.asarray(target_mask, dtype=bool)
    x0, y0, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
    if bw == 0 or bh == 0:
        return "failed", None, {"reason": "symmetric_registration_empty_target_mask"}
    bbox = (x0, y0, x0 + bw, y0 + bh)
    mask_roi = mask[y0 : y0 + bh, x0 : x0 + bw]

    up_vec = None
    if axis_up_camera is not None:
        up_vec = np.asarray(axis_up_camera, dtype=np.float64)
        if up_vec.shape != (3,) or not np.isfinite(up_vec).all() or np.linalg.norm(up_vec) < 1e-9:
            raise ValueError("axis_up_camera must be a finite nonzero XYZ direction")

    model_pts = np.asarray(model_points, dtype=np.float64)
    cache = _cached_model_assets(model_points, model_normals)
    roi = _build_depth_roi(mask, depth_raw, float(camera["depth_scale"]), bbox, stride=3)
    cam_f32 = (float(camera["fx"]), float(camera["fy"]), float(camera["cx"]), float(camera["cy"]))

    # Stage 1: Coarse GPU 5-DoF proposals + Pose NMS + fast RGB-D prescreen
    coarse_all = _propose_coarse_candidates(
        model_pts, scene_pts, cache, mask_roi, camera, device=device, voxel_size_m=voxel_size_m
    )
    if up_vec is not None:
        coarse_all = [c for c in coarse_all if float(np.dot(c["axis_camera"], up_vec)) > 0.0]
        if not coarse_all:
            return "failed", None, {"reason": "no_candidate_satisfies_head_up_prior"}

    coarse_nms = _deduplicate_candidates(
        coarse_all, limit=12, pos_tol_m=2.0 * float(voxel_size_m), cos_tol=0.985, min_opposite=4
    )
    for c in coarse_nms:
        c.update(_score_candidate_rgbd(cache.points_render_f32, c["transform"], roi, cam_f32, voxel_size_m))
    coarse_nms.sort(key=lambda c: (float(c["geometry_cost"]), float(c["profile_loss"])))
    icp_seeds = _deduplicate_candidates(
        coarse_nms, limit=5, pos_tol_m=2.0 * float(voxel_size_m), cos_tol=0.98, min_opposite=1
    )

    # Stage 2: Parallel Open3D Multi-scale Robust Point-to-Plane ICP on top-K seeds
    import open3d as o3d

    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(scene_pts)

    def run_icp(seed: dict[str, Any]) -> dict[str, Any] | None:
        return _refine_with_robust_icp(scene_pcd, cache, seed, voxel_size_m, axis_up_camera=up_vec)

    workers = min(max(1, int(render_workers)), len(icp_seeds))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            refined = [r for r in ex.map(run_icp, icp_seeds) if r is not None]
    else:
        refined = [r for r in (run_icp(s) for s in icp_seeds) if r is not None]

    # Stage 3: Hole-free RGB-D verification + multiscale 5-DoF local refinement
    eval_pool = _deduplicate_candidates(
        refined, limit=6, pos_tol_m=float(voxel_size_m), cos_tol=0.996, min_opposite=1
    )
    for c in eval_pool:
        c.update(_score_candidate_rgbd(cache.points_render_f32, c["transform"], roi, cam_f32, voxel_size_m))
    eval_pool.append(coarse_nms[0])
    eval_pool.sort(key=lambda c: (float(c["geometry_cost"]), float(c["profile_loss"])))

    best = eval_pool[0]
    if not np.isfinite(float(best["geometry_cost"])):
        return "failed", None, {"reason": "symmetric_registration_no_finite_candidate"}
    best = _refine_pose_rgbd(
        cache.points_render_f32, best, roi, cam_f32, voxel_size_m, axis_up_camera=up_vec
    )

    t_camera_grasp = np.asarray(best["transform"], dtype=np.float64)
    second_cost = float(eval_pool[1]["geometry_cost"]) if len(eval_pool) > 1 else None
    quality = {
        "registration_strategy": "coarse_profile_robust_p2pl_icp_rgbd_verify",
        "roll_about_grasp_x_ignored": True,
        "coarse_candidates": len(coarse_nms),
        "icp_seeds": len(icp_seeds),
        "verified_candidates": len(eval_pool),
        "geometry_cost": round(float(best["geometry_cost"]), 6),
        "visible_iou": round(float(best["visible_iou"]), 6),
        "depth_cost": round(float(best["depth_cost"]), 6),
        "depth_inlier_rate": round(float(best["depth_inlier_rate"]), 6),
        "icp_fitness": round(float(best.get("icp_fitness", 0.0)), 6),
        "icp_rmse_m": round(float(best.get("icp_rmse_m", 0.0)), 6),
        "profile_loss": round(float(best["profile_loss"]), 6),
        "candidate_cost_margin": None if second_cost is None else round(second_cost - float(best["geometry_cost"]), 6),
        "axis_camera": round_list(best["axis_camera"]),
        "origin_camera_m": round_list(best["origin_camera_m"]),
    }
    return "ok", t_camera_grasp, quality


__all__ = [
    "ProfileGrid",
    "build_profile_grid",
    "canonical_rotation_from_axis",
    "register_symmetric_points",
]
