# Copyright (c) 2024-2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import glob
import inspect
import json
import os
import re
import torch
import tempfile
import numpy as np
from collections.abc import Sequence
from inspect import getmembers, isfunction
from types import ModuleType
from typing import Any

import carb
import omni.usd

# from .constants import SIMPLIFIED_MESH_TMP_DIR, WORKSPACE_LIMITS
WORKSPACE_LIMITS = np.array([[0.25, -0.50, 0.00], [0.65, 0.18, 0.35]])

SIMPLIFIED_MESH_TMP_DIR = os.path.join(tempfile.gettempdir(), "simplified_mesh")

import isaaclab.utils.math as math_utils


def clear_simplified_mesh_cache():
    if not os.path.exists(SIMPLIFIED_MESH_TMP_DIR):
        return
    mesh_fns = glob.glob(os.path.join(SIMPLIFIED_MESH_TMP_DIR, "*.obj"))
    for fn in mesh_fns:
        os.remove(fn)


def find_prims_by_name(stage, prim_name: str) -> list[str]:
    found_prims = [str(x.GetPath()) for x in stage.Traverse() if x.GetName() == prim_name]
    return found_prims


# function_to_json is
# borrowed from OPENAI Swarm https://github.com/openai/swarm/blob/main/swarm/util.py#L31
def function_to_json(func) -> dict:
    """
    Converts a Python function into a JSON-serializable dictionary
    that describes the function's signature, including its name,
    description, and parameters.

    Args:
        func: The function to be converted.

    Returns:
        A dictionary representing the function's signature in JSON format.
    """
    type_map = {
        str: "str",
        int: "int",
        float: "float",
        bool: "bool",
        list: "list",
        dict: "dict",
        tuple: "tuple",
        torch.Tensor | None: "torch.Tensor | None",
        Any: "Any",
        torch.Tensor: "torch.Tensor",
        type(None): "None",
        Sequence[float]: "Sequence[float]",
        tuple[torch.Tensor, torch.Tensor]: "tuple[torch.Tensor, torch.Tensor]",
        dict[str, torch.Tensor]: "dict[str, torch.Tensor]",
        dict[str, Any] | None: "dict[str, Any] | None",
        float | None: "float | None",
    }

    try:
        signature = inspect.signature(func)
    except ValueError as e:
        raise ValueError(f"Failed to get signature for function {func.__name__}: {str(e)}")

    parameters = {}
    for param in signature.parameters.values():
        if param.name.startswith("_"):
            continue
        try:
            param_type = type_map.get(param.annotation, "")
        except KeyError as e:
            raise KeyError(f"Unknown type annotation {param.annotation} for parameter {param.name}: {str(e)}")
        parameters[param.name] = {"type": param_type}

    required = [param.name for param in signature.parameters.values() if param.default == inspect._empty]

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": func.__doc__ or "",
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
            },
        },
    }


@torch.jit.script
def quaternion_to_rotation_matrix(q):
    """
    Convert a batch of quaternions [w, x, y, z] to rotation matrices.
    q: Tensor of shape (num_env, 4)
    Returns: Tensor of shape (num_env, 3, 3)
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    one = torch.ones_like(w)

    # Calculate the elements of the rotation matrix
    R11 = one - 2 * (y**2 + z**2)
    R12 = 2 * (x * y - z * w)
    R13 = 2 * (x * z + y * w)

    R21 = 2 * (x * y + z * w)
    R22 = one - 2 * (x**2 + z**2)
    R23 = 2 * (y * z - x * w)

    R31 = 2 * (x * z - y * w)
    R32 = 2 * (y * z + x * w)
    R33 = one - 2 * (x**2 + y**2)

    # Stack rows to form the rotation matrices for each environment.
    R = torch.stack(
        (torch.stack((R11, R12, R13), dim=1), torch.stack((R21, R22, R23), dim=1), torch.stack((R31, R32, R33), dim=1)),
        dim=1,
    )
    return R


def is_mod_function(mod, func):
    "checks that func is a function defined in module mod"
    return inspect.isfunction(func) and inspect.getmodule(func) == mod


def get_api_definition(mod: ModuleType):
    """Parse the api definition in given `mod` in json string form.

    Args:
        mod (ModuleType): module that contains apis

    Returns:
        str: json string of api definition.
    """

    f_json = []
    for k, f in getmembers(mod, isfunction):
        if k in mod.API_NOT_EXPOSED_TO_LLM:
            print(f"skipping {k} because it is in API_NOT_EXPOSED_TO_LLM")
            continue
        if not is_mod_function(mod, f):
            print(f"skipping {k} because it is not a function in {mod.__name__}")
            continue
        print(f"keepppppppppp: {k}")
        f_json.append(function_to_json(f))
    return json.dumps(f_json, indent=2)


def canonicalize_object_bbox(bbox: tuple[carb.Double3, carb.Double3], obj) -> torch.Tensor:
    """Canonicalize object bbox by object's current translation and rotation

    Args:
        bbox (tuple[carb.Double3, carb.Double3]): bbox in min and max point
        obj: object

    Returns:
        torch.Tensor: 8 bbox corners (8, 3)
    """
    translation = obj.data.root_pos_w[0, :]
    rotation = math_utils.matrix_from_quat(obj.data.root_quat_w[0, :])
    corners = get_corners_from_min_max(bbox[0], bbox[1], device=translation.device)
    corners = (corners - translation) @ rotation.T
    return corners


def compute_path_bbox(stage, prim_path: str) -> tuple[carb.Double3, carb.Double3]:
    """
    Compute Bounding Box using omni.usd.UsdContext.compute_path_world_bounding_box
    See https://docs.omniverse.nvidia.com/kit/docs/omni.usd/latest/omni.usd/omni.usd.UsdContext.html#omni.usd.UsdContext.compute_path_world_bounding_box

    Args:
        prim_path: A prim path to compute the bounding box.
    Returns:
        A range (i.e. bounding box) as a minimum point and maximum point.
    """
    return omni.usd.get_context().compute_path_world_bounding_box(prim_path)


# Helper functions
def get_corners_from_min_max(min_point: Sequence[float], max_point: Sequence[float], device):
    """Generate all 8 corners from min and max points"""
    x_min, y_min, z_min = min_point
    x_max, y_max, z_max = max_point
    return torch.tensor(
        [
            [x_min, y_min, z_min],
            [x_max, y_min, z_min],
            [x_max, y_max, z_min],
            [x_min, y_max, z_min],
            [x_min, y_min, z_max],
            [x_max, y_min, z_max],
            [x_max, y_max, z_max],
            [x_min, y_max, z_max],
        ],
        device=device,
    )


def boxes_xy_diag_norm(boxes: torch.Tensor) -> torch.Tensor:
    """Return the norm of bbox diag on xy plane

    Args:
        boxes (torch.Tensor): diag norm on xy plane
    """
    boxes_xy = boxes[..., :2]  # (N, 8, 2)
    center = boxes_xy.mean(dim=1, keepdim=True)  # (N, 1, 2)
    diag_norm = torch.mean(torch.linalg.vector_norm(boxes_xy - center, dim=-1), dim=-1) * 2  # (N)
    return diag_norm


@torch.jit.script
def batched_normalize(v):
    """
    v: Tensor of shape (N, 3)
    Returns: normalized tensor of shape (N,3). For vectors with norm < eps the vector is left as-is.
    """
    eps = 1e-8  # Made this not be an argument to make jit happy
    norm = torch.norm(v, dim=1)
    # Avoid division by zero. For near-zero vectors, we leave them unchanged.
    # You could also set these to zero if desired.
    mask = norm > eps  # (N)
    v_normalized = torch.zeros_like(v)
    v_normalized[mask] = v[mask] / norm[mask].unsqueeze(1)
    return v_normalized


@torch.jit.script
def project_vertices(vertices, axis):
    """
    Projects the vertices onto the given axis.

    vertices: Tensor of shape (N, 8, 3)  (N boxes, 8 corners each)
    axis: Tensor of shape (N, 3) - assumed to be unit vectors (or close to it).

    Returns: Two tensors (min_proj, max_proj), each of shape (N,)
    """
    # Compute dot product between each vertex and the candidate axis.
    # axis.unsqueeze(1) makes it (N, 1, 3) so that broadcasting works with vertices (N,8,3).
    proj = torch.sum(vertices * axis.unsqueeze(1), dim=2)  # shape: (N, 8)
    min_proj, _ = proj.min(dim=1)
    max_proj, _ = proj.max(dim=1)
    return min_proj, max_proj


@torch.jit.script
def get_box_axes(vertices: torch.Tensor) -> list[torch.Tensor]:
    """
    Given a tensor of vertices with shape (N, 8, 3) of an oriented bounding box, extract
    three candidate axes from the first vertex.

    This function assumes the vertices are ordered in a consistent way so that you can compute:
    axis1 = vertices[:,1] - vertices[:,0]
    axis2 = vertices[:,3] - vertices[:,0]
    axis3 = vertices[:,4] - vertices[:,0]

    Returns: A list of 3 tensors, each of shape (N, 3) that represent unit directional vectors.
    """
    # Compute edges from the first vertex.
    edge1 = vertices[:, 1] - vertices[:, 0]  # (N, 3)
    edge2 = vertices[:, 3] - vertices[:, 0]
    edge3 = vertices[:, 4] - vertices[:, 0]
    # Normalize each edge vector in a batched way.
    axis1 = batched_normalize(edge1)
    axis2 = batched_normalize(edge2)
    axis3 = batched_normalize(edge3)
    return [axis1, axis2, axis3]


@torch.jit.script
def boxes_do_not_intersect_batch(box1_batch, box2_batch):
    """
    Determines for each pair of bounding boxes in the batch (box1_batch[i], box2_batch[i])
    whether they do NOT intersect (i.e., there exists a separating axis).

    Parameters:
        box1_batch: Tensor of shape (N, 8, 3)
        box2_batch: Tensor of shape (N, 8, 3)

    Returns:
        separated: Boolean tensor of shape (N,) where True means the boxes are separated
                (do NOT intersect) for that batch.
    """
    eps = 1e-6  # Made this not be an argument to make jit happy
    N = box1_batch.shape[0]

    # Compute candidate axes for each box based on a common vertex.
    axes1 = get_box_axes(box1_batch)  # List of 3 tensors of shape (N,3)
    axes2 = get_box_axes(box2_batch)  # List of 3 tensors of shape (N,3)

    # Build a list of candidate axes.
    # Since boxes are batched, each candidate axis is a tensor of shape (N,3)
    candidate_axes = []
    candidate_axes.extend(axes1)
    candidate_axes.extend(axes2)

    # Add 9 cross product axes (one per combination of axis from box1 and box2).
    for a in axes1:
        for b in axes2:
            # Compute batched cross product. Result shape: (N,3)
            cross = torch.cross(a, b, dim=1)
            # Check for non-degenerate (non-zero) vectors in a batched manner.
            norm = torch.norm(cross, dim=1)
            valid = norm > eps
            # For batches where cross is degenerate, leave as zero; otherwise, normalize.
            normalized_cross = torch.zeros_like(cross)
            if valid.any():
                normalized_cross[valid] = cross[valid] / norm[valid].unsqueeze(1)
            candidate_axes.append(normalized_cross)

    # For each candidate axis, test whether it is a separating axis.
    # A candidate axis separates the boxes if the projections of the boxes do not overlap.
    # We will accumulate a boolean mask (of shape (N,)) that becomes True for any candidate axis
    # that separates the corresponding batch pair.
    separated = torch.zeros(N, dtype=torch.bool, device=box1_batch.device)

    for axis in candidate_axes:
        # Compute norms so we only test valid (non-degenerate) candidate axes.
        axis_norm = torch.norm(axis, dim=1)
        valid = axis_norm > eps  # shape: (N,)
        # Normalize the candidate axis for valid entries.
        # For degenerate candidate axes (norm very small), the projection test will be skipped.
        axis_normalized = torch.zeros_like(axis)
        axis_normalized[valid] = axis[valid] / axis_norm[valid].unsqueeze(1)

        # Project both boxes onto this candidate axis.
        min1, max1 = project_vertices(box1_batch, axis_normalized)  # (N, ) each
        min2, max2 = project_vertices(box2_batch, axis_normalized)
        # For each batch, determine if the projection intervals are separated.
        sep_candidate = ((max1 < min2) | (max2 < min1)) & valid
        # Mark boxes as separated if any candidate axis separates them.
        separated |= sep_candidate
    return separated


@torch.jit.script
def compute_half_extents(
    box_vertices: torch.Tensor, center: torch.Tensor, axes: list[torch.Tensor]
) -> list[torch.Tensor]:
    """
    For each batch element, compute the half-extent (max distance along the axis) of the box.

    Parameters:
    box_vertices: Tensor of shape (N,8,3) for the box.
    center: Tensor of shape (N,3), the center of the box.
    axes: List of three tensors, each of shape (N, 3) (unit vectors).

    Returns:
    A list of three tensors, each of shape (N,) representing half-extents along the corresponding axis.
    """
    # Compute vertex offsets from the center.
    d = box_vertices - center.unsqueeze(1)  # shape: (N,8,3)
    half_extents: list[torch.Tensor] = []
    for axis in axes:
        # Project each vertex onto the axis.
        proj = torch.sum(d * axis.unsqueeze(1), dim=2)  # shape: (N,8)
        # The half extent is the maximum absolute projection.
        he = proj.abs().max(dim=1)[0]  # shape: (N,)
        half_extents.append(he)
    return half_extents


@torch.jit.script
def boxes_inside_batch(box1_batch, box2_batch):
    """
    For each batch element, check if box1 is entirely inside box2.

    Both box1_batch and box2_batch are tensors of shape (N, 8, 3).

    Returns:
    inside: Boolean tensor of shape (N,), where True indicates that all vertices of box1
            (for that batch element) lie inside box2.
    """
    eps = 1e-6  # Made this not be an argument to make jit happy
    # For containment testing, we check if every vertex of box1 is inside box2.
    # For each batch element, compute the center of box2.
    center2 = box2_batch.mean(dim=1)  # shape: (N,3)

    # Extract box2’s three orthogonal axes.
    axes = get_box_axes(box2_batch)  # List of 3 tensors, each shape: (N,3)

    # Compute the half extents along each axis using box2’s vertices.
    half_extents = compute_half_extents(box2_batch, center2, axes)  # List of 3 tensors of shape (N,)

    # For each vertex in box1, compute its coordinates in box2’s frame.
    # Compute the offset from center2.
    d = box1_batch - center2.unsqueeze(1)  # shape: (N,8,3)

    # For each axis, compute the projected coordinate (dot product)
    # and check whether it lies within the half extent.
    checks = []
    for i, axis in enumerate(axes):
        # Project each vertex along this axis.
        proj = torch.sum(d * axis.unsqueeze(1), dim=2)  # shape (N,8)
        # For each vertex, abs(proj) should be <= half_extent (with a little tolerance).
        check = proj.abs() <= (half_extents[i].unsqueeze(1) + eps)  # shape: (N,8)
        checks.append(check)

    # A vertex is contained if it satisfies all 3 axis constraints.
    contained_per_vertex = checks[0] & checks[1] & checks[2]  # shape: (N,8)

    # The box1 is completely inside box2 if every vertex satisfies the containment test.
    inside = contained_per_vertex.all(dim=1)  # shape: (N,)
    return inside


def batch_extract_direction_vectors_and_lengths(corners: torch.tensor, device):
    """given a bounding box, return grasp directions and lengths for each axis"""
    # Center the corners by subtracting the mean
    mean_corners = corners.mean(dim=1, keepdim=True)  # Shape: (N, 1, 3)
    centered_corners = corners - mean_corners  # Shape: (N, 8, 3)

    # Compute covariance matrices
    covariance_matrices = torch.bmm(centered_corners.transpose(1, 2), centered_corners)  # Shape: (N, 3, 3)

    # Compute eigenvalues and eigenvectors using torch.linalg.eigh
    # Note: torch.linalg.eigh returns eigenvalues in ascending order
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance_matrices)  # eigenvalues: (N, 3), eigenvectors: (N, 3, 3)

    # Reverse the order of eigenvalues and eigenvectors to get descending order
    idx = torch.arange(2, -1, -1, device=device)
    eigenvalues = eigenvalues[:, idx]
    eigenvectors = eigenvectors[:, :, idx]

    # The eigenvectors correspond to the principal axes
    # Assign axes based on eigenvalues (largest to smallest)
    handle_long = eigenvectors[:, :, 0]  # Corresponds to the largest eigenvalue
    handle_short = eigenvectors[:, :, 1]
    handle_out = eigenvectors[:, :, 2]

    # Now compute lengths along each axis
    # For each axis, project the corners onto that axis and compute the length
    # Use the original corners, not the centered ones

    # Compute projections for handle_long
    projections_long = torch.bmm(corners, handle_long.unsqueeze(2)).squeeze(2)  # Shape: (N, 8)
    lengths_long = projections_long.max(dim=1)[0] - projections_long.min(dim=1)[0]  # Shape: (N,)

    # Similarly for handle_short
    projections_short = torch.bmm(corners, handle_short.unsqueeze(2)).squeeze(2)  # Shape: (N, 8)
    lengths_short = projections_short.max(dim=1)[0] - projections_short.min(dim=1)[0]  # Shape: (N,)

    # Similarly for handle_out
    projections_out = torch.bmm(corners, handle_out.unsqueeze(2)).squeeze(2)  # Shape: (N, 8)
    lengths_out = projections_out.max(dim=1)[0] - projections_out.min(dim=1)[0]  # Shape: (N,)

    return (
        handle_out,
        handle_long,
        handle_short,
        lengths_out,
        lengths_long,
        lengths_short,
    )


def transform_3d_bounding_boxes(corners: torch.tensor, rotation_matrices: torch.tensor, translations: torch.tensor):
    """Transform 3D bounding box corners using rotation matrices and translations"""
    # corners: (8, 3)
    # rotation_matrices: (N, 3, 3)
    # translations: (N, 3)
    N = rotation_matrices.shape[0]
    corners = corners.to(rotation_matrices.device)
    corners = corners.unsqueeze(0).expand(N, -1, -1)  # (N, 8, 3)
    transformed_corners = torch.bmm(corners, rotation_matrices.transpose(1, 2)) + translations.unsqueeze(1)
    return transformed_corners  # (N, 8, 3)


def compute_bounding_box_center(corners: torch.tensor):
    """Compute the center of the bounding box"""
    # corners: (N, 8, 3)

    # Compute the center of the bounding box by averaging all corner coordinates
    center = corners.mean(dim=1)  # (N, 3)

    return center  # (N, 3)


def compute_upper_face_center(corners: torch.tensor):
    """Compute the center of the upper face of the bounding box, use as pesudo  grasp height"""
    # corners: (N, 8, 3)
    z_values = corners[:, :, 2]  # Extract z-values (N, 8)

    # Sort the corners based on z-values in descending order
    sorted_z_values, indices = torch.sort(z_values, dim=1, descending=True)  # (N, 8)

    # Select indices of the top 4 corners with the highest z-values
    top4_indices = indices[:, :4]  # (N, 4)

    # Gather the top 4 corners using the indices
    top4_corners = torch.gather(corners, 1, top4_indices.unsqueeze(-1).expand(-1, -1, 3))  # (N, 4, 3)

    # Compute the center of the upper face
    center = top4_corners.mean(dim=1)  # (N, 3)

    return center  # (N, 3)


def save_video_from_multi_camera_images(images: dict[str, list[torch.Tensor]], video_path: str):
    """save videos from multi-camera-images.

    Args:
        images (dict[str, list[torch.Tensor]]): camera_name: list of images (H W C uint8).
        video_path (str): video path.
    """
    from torchvision.io import write_video

    ks = list(images.keys())
    T = len(images[ks[0]])
    frames = []
    for i in range(T):
        frames.append(torch.cat([images[k][i] for k in ks], dim=1))
    frames = torch.stack(frames)
    write_video(video_path, frames, fps=30)


@torch.jit.script
def depth_to_point_cloud_torch(
    intrinsics: torch.Tensor,  # (B, N, 3, 3)
    depth: torch.Tensor,  # (B, N, H, W)
    extrinsics: torch.Tensor,  # (B, N, 4, 4)
    depth_scale: float = 1000.0,
    filter_points: bool = True,
    crop_area_min: torch.Tensor | None = None,  # (3,)
    crop_area_max: torch.Tensor | None = None,  # (3,)
    num_points: int = 2048,
    features: torch.Tensor | None = None,  # (B, N, H, W, F) or None
) -> torch.Tensor:
    """
    Vectorized depth->point cloud with optional camera fusion across N and sampling.

    Returns:
        (B, num_points, 3) if features is None, else (B, num_points, 3+F)
    """
    B, N = depth.shape[0], depth.shape[1]
    H, W = depth.shape[-2], depth.shape[-1]
    device = depth.device

    # Build pixel grid on the fly (TorchScript-friendly)
    # u in [0..W-1], v in [0..H-1], with ij indexing
    v = torch.arange(H, device=device).view(H, 1).expand(H, W)
    u = torch.arange(W, device=device).view(1, W).expand(H, W)
    uv = torch.stack((u, v), dim=-1)  # (H, W, 2)
    uv = uv.view(1, 1, H, W, 2).expand(B, N, H, W, 2)

    fx = intrinsics[..., 0, 0].view(B, N, 1, 1)
    fy = intrinsics[..., 1, 1].view(B, N, 1, 1)
    cx = intrinsics[..., 0, 2].view(B, N, 1, 1)
    cy = intrinsics[..., 1, 2].view(B, N, 1, 1)

    # Depth to z, mask invalid
    z = depth / depth_scale  # (B, N, H, W)
    valid = (z > 1e-3) if filter_points else torch.ones_like(z, dtype=torch.bool)

    u_img = uv[..., 0]  # (B, N, H, W)
    v_img = uv[..., 1]

    x = (u_img - cx) * z / fx
    y = (v_img - cy) * z / fy

    pc = torch.stack((x, y, z), dim=-1)  # (B, N, H, W, 3)

    # Apply extrinsics: (B*N, H*W, 4) @ (B*N, 4, 4)^T
    if extrinsics is not None:
        E = extrinsics.reshape(B * N, 4, 4)
        homog = torch.cat((pc.reshape(B * N, H * W, 3), torch.ones(B * N, H * W, 1, device=device)), dim=-1)
        world = torch.bmm(homog, E.transpose(1, 2))[..., :3]  # (B*N, H*W, 3)
        pc = world.reshape(B, N, H, W, 3)

    # Optional crop in XYZ (world coordinates)
    if (crop_area_min is not None) or (crop_area_max is not None):
        m = torch.ones_like(pc[..., 0], dtype=torch.bool)  # (B, N, H, W)
        if crop_area_min is not None:
            m &= pc[..., 0] > crop_area_min[0]
            m &= pc[..., 1] > crop_area_min[1]
            m &= pc[..., 2] > crop_area_min[2]
        if crop_area_max is not None:
            m &= pc[..., 0] < crop_area_max[0]
            m &= pc[..., 1] < crop_area_max[1]
            m &= pc[..., 2] < crop_area_max[2]
        valid &= m

    # Concatenate features if provided
    if features is not None:
        # features: (B, N, H, W, F)
        pc = torch.cat((pc, features), dim=-1)

    F = pc.shape[-1]
    pc_flat = pc.reshape(B, N * H * W, F)  # (B, M, F)
    mask_flat = valid.reshape(B, N * H * W)  # (B, M)

    # Output
    out = torch.zeros((B, num_points, F), device=device, dtype=pc.dtype)

    # Per-batch sampling
    for b in range(B):
        pts_b = pc_flat[b, mask_flat[b]]
        num_valid = pts_b.size(0)
        if num_valid == 0:
            continue
        if num_valid >= num_points:
            idx = torch.randperm(num_valid, device=device)[:num_points]
        else:
            idx = torch.randint(0, num_valid, (num_points,), device=device)
        out[b] = pts_b[idx]

    return out  # (B, num_points, 3) or (B, num_points, 3+F)


def _to_tensor_list(arrs: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    return [
        a if isinstance(a, torch.Tensor) and a.device == device else torch.as_tensor(a, device=device) for a in arrs
    ]


def _infer_episode_shapes(
    depths: list[torch.Tensor],
) -> tuple[int, int, int, int, torch.device]:
    """
    Returns (B, H, W, T, device). Accepts depth shaped (B,H,W,1) or (B,H,W).
    """
    d0 = depths[0]
    if not isinstance(d0, torch.Tensor):
        d0 = torch.as_tensor(d0)
    device = d0.device
    if (d0.ndim == 4 and d0.shape[-1] == 1) or (d0.ndim == 3):
        B, H, W = d0.shape[0], d0.shape[1], d0.shape[2]
    else:
        raise ValueError(f"Unsupported depth shape: {tuple(d0.shape)}")
    T_total = len(depths)
    return B, H, W, T_total, device


def fused_pc(
    depths: list[torch.Tensor],  # flat list length T*C, each (B,H,W,1) or (B,H,W)
    intrinsics: list[torch.Tensor],  # flat list length T*C, each (B,3,3)
    extrinsics: list[torch.Tensor],  # flat list length T*C, each (B,4,4)
    num_cams: int,
    num_points: int = 2048,
    depth_scale: float = 1.0,
) -> torch.Tensor:
    """
    Build fused point clouds per timestep (fusing across all cameras), without
    a Python loop over timesteps.

    Args:
        depths:      [T*C] depth maps; each (B,H,W,1) or (B,H,W)
        intrinsics:  [T*C] camera intrinsics; each (B,3,3)
        extrinsics:  [T*C] camera extrinsics; each (B,4,4)
        num_cams:    C
        num_points:  P points sampled per timestep per env
        depth_scale: 1.0 if meters, 1000.0 if mm, etc.

    Returns:
        (T, B, P, 3) fused, downsampled XYZ point clouds.
    """
    if len(depths) == 0:
        raise ValueError("depths is empty.")
    if not (len(depths) == len(intrinsics) == len(extrinsics)):
        raise ValueError("depths, intrinsics, extrinsics must have equal length T*C.")
    if num_cams <= 0:
        raise ValueError("num_cams must be > 0.")

    B, H, W, TC, device = _infer_episode_shapes(depths)
    if TC % num_cams != 0:
        raise ValueError(f"len(depths)={TC} not divisible by num_cams={num_cams}.")
    T = TC // num_cams

    depths = _to_tensor_list(depths, device)
    intrinsics = _to_tensor_list(intrinsics, device)
    extrinsics = _to_tensor_list(extrinsics, device)

    # Depths: (T*C, B, H, W[,1]) -> (B*T, C, H, W)
    depth_tc_bhw = torch.stack([d.squeeze(-1) if d.ndim == 4 else d for d in depths], dim=0)
    depth_btchw = (
        depth_tc_bhw.reshape(T, num_cams, B, H, W)
        .permute(2, 0, 1, 3, 4)  # (B, T, C, H, W)
        .contiguous()
        .reshape(B * T, num_cams, H, W)
    )  # (B*T, C, H, W)

    # Intrinsics: (T*C, B, 3, 3) -> (B*T, C, 3, 3)
    intr_tc_b33 = torch.stack(intrinsics, dim=0)
    intr_bt_c33 = (
        intr_tc_b33.reshape(T, num_cams, B, 3, 3).permute(2, 0, 1, 3, 4).contiguous().reshape(B * T, num_cams, 3, 3)
    )

    # Extrinsics: (T*C, B, 4, 4) -> (B*T, C, 4, 4)
    extr_tc_b44 = torch.stack(extrinsics, dim=0)
    extr_bt_c44 = (
        extr_tc_b44.reshape(T, num_cams, B, 4, 4).permute(2, 0, 1, 3, 4).contiguous().reshape(B * T, num_cams, 4, 4)
    )

    # Single fused call with batch = B*T, N = C
    pc_bt_p3 = depth_to_point_cloud_torch(
        intrinsics=intr_bt_c33,
        depth=depth_btchw,
        extrinsics=extr_bt_c44,
        depth_scale=depth_scale,
        filter_points=True,
        crop_area_min=torch.tensor(WORKSPACE_LIMITS[0]),
        crop_area_max=torch.tensor(WORKSPACE_LIMITS[1]),
        num_points=num_points,
        features=None,
    )  # (B*T, P, 3)

    # Reshape back to (T, B, P, 3)
    pc_t_b_p3 = pc_bt_p3.reshape(B, T, num_points, 3).permute(1, 0, 2, 3).contiguous()
    return pc_t_b_p3
