"""
Pure PyTorch replacements for pytorch3d operations and TPU device helpers.

pytorch3d is CUDA-only and cannot run on TPUs. This module provides
equivalent implementations using standard PyTorch operations that are
compatible with torch_xla / TPU devices.
"""

import torch
import torch.nn.functional as F
import math


def get_device():
    """Get the current XLA device for this process."""
    import torch_xla.core.xla_model as xm
    return xm.xla_device()


def axis_angle_to_matrix(axis_angle):
    """Convert rotations given as axis/angle to rotation matrices.

    Replacement for pytorch3d.transforms.axis_angle_to_matrix.

    Args:
        axis_angle: Tensor of shape (..., 3) where the direction is the axis
            of rotation and the magnitude is the angle of rotation in radians.

    Returns:
        Rotation matrices of shape (..., 3, 3).
    """
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    # Avoid division by zero
    safe_angles = torch.clamp(angles, min=1e-8)
    axis = axis_angle / safe_angles

    # Rodrigues' rotation formula
    cos_a = torch.cos(angles).unsqueeze(-1)  # (..., 1, 1)
    sin_a = torch.sin(angles).unsqueeze(-1)  # (..., 1, 1)

    # Components of the axis
    x = axis[..., 0:1]
    y = axis[..., 1:2]
    z = axis[..., 2:3]

    # Skew-symmetric matrix K
    zero = torch.zeros_like(x)
    K = torch.stack([
        torch.cat([zero, -z, y], dim=-1),
        torch.cat([z, zero, -x], dim=-1),
        torch.cat([-y, x, zero], dim=-1),
    ], dim=-2)  # (..., 3, 3)

    # Outer product of axis with itself
    axis_unsq = axis.unsqueeze(-1)  # (..., 3, 1)
    axis_outer = axis_unsq * axis.unsqueeze(-2)  # (..., 3, 3)

    # eye matrix
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype)
    for _ in range(len(axis_angle.shape) - 1):
        eye = eye.unsqueeze(0)
    eye = eye.expand_as(K)

    # Rodrigues formula: R = I*cos(a) + sin(a)*K + (1-cos(a))*(axis outer axis)
    R = cos_a * eye + sin_a * K + (1 - cos_a) * axis_outer

    # For zero-angle rotations, return identity
    small_angle = (angles.squeeze(-1) < 1e-8).unsqueeze(-1).unsqueeze(-1)
    R = torch.where(small_angle.expand_as(R), eye, R)

    return R


def transform_points(points, rotation_matrix):
    """Apply a rotation matrix to a set of 3D points.

    Replacement for pytorch3d Transform3d().rotate(R).transform_points(pts).

    Args:
        points: Tensor of shape (B, N, 3)
        rotation_matrix: Tensor of shape (B, 3, 3)

    Returns:
        Transformed points of shape (B, N, 3)
    """
    # points: (B, N, 3) -> (B, 3, N) for matmul, then back
    # R @ p for each point: (B, 3, 3) x (B, N, 3)^T
    return torch.bmm(points, rotation_matrix.transpose(-1, -2))


def knn_points_pure(x, y, K=1):
    """K-nearest-neighbor lookup.

    Replacement for pytorch3d.ops.knn.knn_points.

    Args:
        x: Tensor of shape (B, N, D) - query points
        y: Tensor of shape (B, M, D) - reference points
        K: Number of nearest neighbors

    Returns:
        dists: Squared distances, shape (B, N, K)
        idx: Indices into y, shape (B, N, K)
    """
    # Compute pairwise squared distances: (B, N, M)
    dists = torch.cdist(x, y, p=2.0).pow(2)
    # Get K smallest
    knn_dists, knn_idx = dists.topk(K, dim=-1, largest=False)
    return knn_dists, knn_idx


def chamfer_distance_pure(x, y):
    """Compute chamfer distance between two point sets.

    Replacement for the chamfer_distance_kdtree function that used pytorch3d KNN.

    Args:
        x: Tensor of shape (B, N, C)
        y: Tensor of shape (B, M, C)

    Returns:
        cham_x: Tensor of shape (B, N) - sqrt of min distance from each x to y
        cham_y: Tensor of shape (B, M) - sqrt of min distance from each y to x
    """
    x_nn_dists, _ = knn_points_pure(x, y, K=1)
    y_nn_dists, _ = knn_points_pure(y, x, K=1)

    cham_x = torch.sqrt(x_nn_dists[..., 0])  # (B, N)
    cham_y = torch.sqrt(y_nn_dists[..., 0])  # (B, M)

    return cham_x, cham_y
