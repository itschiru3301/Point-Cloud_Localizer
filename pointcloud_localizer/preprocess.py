"""
preprocess.py — Point Cloud Preprocessing
==========================================
Provides voxel downsampling and surface normal estimation.

Design choices
--------------

Voxel downsampling (hand-rolled)
    We implement our own voxel grid filter using NumPy.  The idea is simple:
    divide 3-D space into a regular grid of cubes (voxels).  All points
    that fall into the same voxel are replaced by their centroid.  This
    reduces point count while preserving the spatial distribution better
    than random subsampling.

    Steps:
      1. Translate so the minimum corner is at the origin.
      2. Divide by voxel_size and floor → integer voxel indices (i, j, k).
      3. Encode (i, j, k) as a single 64-bit key: key = i * M*M + j*M + k
         where M is the grid dimension.  A dict groups points by key.
      4. Average each group → one centroid per voxel.

    Complexity: O(N log N) via the dictionary key lookup.

Normal estimation (delegated to Open3D)
    Computing surface normals requires a PCA over each point's local
    neighbourhood.  Open3D's KD-tree + covariance PCA implementation is
    fast (C++ backend) and handles orientation consistently.  Since normals
    are used *only* for point-to-plane ICP (optional mode in icp.py) and
    visualisation — not the core registration loop — this is a sensible
    engineering trade-off rather than reimplementing the same maths.
    We document exactly what Open3D does so there are no black boxes.

    Algorithm:
      - For each point p, find k nearest neighbours (or all within radius r).
      - Compute the 3×3 covariance matrix of the neighbourhood.
      - The normal is the eigenvector corresponding to the *smallest*
        eigenvalue (the direction of least variance = the surface normal).
      - Orientations are made consistent by flipping so normals point toward
        the viewpoint (default: origin).
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Voxel downsampling (pure NumPy — no Open3D needed)
# ---------------------------------------------------------------------------

def voxel_downsample(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    """Reduce point density by averaging points within voxel cells.

    Parameters
    ----------
    pts : np.ndarray, shape (N, 3)
        Input point cloud.
    voxel_size : float
        Edge length (metres) of each cubic voxel.  Smaller values keep more
        points; larger values are more aggressive.

    Returns
    -------
    np.ndarray, shape (M, 3)  where M ≤ N
        Downsampled point cloud — one centroid per occupied voxel.

    Notes
    -----
    We use a Python dict keyed by (i, j, k) voxel indices.  For very large
    clouds (> 10M points) a numpy-based bincount approach would be faster,
    but for typical robotics clouds (< 500 k points) dict overhead is fine.
    """
    if voxel_size <= 0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pts must be (N, 3), got {pts.shape}")

    # Step 1 — shift so minimum corner is at origin
    min_corner = pts.min(axis=0)
    shifted = pts - min_corner

    # Step 2 — compute integer voxel indices
    indices = np.floor(shifted / voxel_size).astype(np.int64)  # (N, 3)

    # Step 3 — group by voxel index using structured array as dict key
    # Using a dict from tuple → list of point indices
    voxel_map: dict = {}
    for point_idx, (ix, iy, iz) in enumerate(indices):
        key = (ix, iy, iz)
        if key not in voxel_map:
            voxel_map[key] = []
        voxel_map[key].append(point_idx)

    # Step 4 — compute centroids
    centroids = np.empty((len(voxel_map), 3), dtype=np.float64)
    for out_idx, point_indices in enumerate(voxel_map.values()):
        centroids[out_idx] = pts[point_indices].mean(axis=0)

    return centroids


def voxel_downsample_fast(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    """Faster voxel downsampling using numpy lexsort (for large clouds).

    Same algorithm as `voxel_downsample` but uses np.lexsort + np.unique
    instead of a Python dict, which is ~10× faster for N > 100 k.

    Parameters
    ----------
    pts : np.ndarray, shape (N, 3)
    voxel_size : float

    Returns
    -------
    np.ndarray, shape (M, 3)
    """
    if voxel_size <= 0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")

    min_corner = pts.min(axis=0)
    indices = np.floor((pts - min_corner) / voxel_size).astype(np.int64)

    # Encode (i, j, k) as a single int using a large stride
    # We need to ensure the stride is large enough for any reasonable cloud
    max_idx = indices.max() + 1
    keys = indices[:, 0] * max_idx * max_idx + indices[:, 1] * max_idx + indices[:, 2]

    # Sort by key, then compute group means
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_pts  = pts[order]

    # Find group boundaries
    _, first_occurrences = np.unique(sorted_keys, return_index=True)
    group_ids = np.zeros(len(sorted_pts), dtype=np.int64)
    group_ids[first_occurrences] = 1
    group_ids = np.cumsum(group_ids) - 1  # 0-indexed group ID for each point

    n_groups = group_ids[-1] + 1
    centroids = np.zeros((n_groups, 3), dtype=np.float64)
    counts    = np.zeros(n_groups, dtype=np.int64)

    np.add.at(centroids, group_ids, sorted_pts)
    np.add.at(counts,    group_ids, 1)
    centroids /= counts[:, None]

    return centroids


# ---------------------------------------------------------------------------
# Normal estimation (delegates to Open3D's PCA-based estimator)
# ---------------------------------------------------------------------------

def estimate_normals(
    pts: np.ndarray,
    radius: float = 0.1,
    max_nn: int = 30,
    viewpoint: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate surface normals for each point using PCA on local neighbours.

    Delegates to Open3D's KD-tree + covariance PCA.  The Open3D call
    `estimate_normals` does:
      1. For each point p, find all neighbours within `radius` (up to max_nn).
      2. Compute 3×3 covariance C of the neighbourhood.
      3. Normal = eigenvector of C with smallest eigenvalue.
      4. Orient toward the given viewpoint (default: origin).

    We use Open3D here because:
      - The bottleneck is building the KD-tree and doing N PCA operations.
      - Open3D's C++ implementation is ~100× faster than a pure-Python loop.
      - Normals are not part of the registration algorithm; they are a
        pre-processing utility used by point-to-plane ICP.

    Parameters
    ----------
    pts : np.ndarray, shape (N, 3)
    radius : float
        Neighbourhood search radius in metres.
    max_nn : int
        Maximum number of neighbours per point.
    viewpoint : (3,) array, optional
        Normals are flipped to face this viewpoint.  Defaults to origin.

    Returns
    -------
    np.ndarray, shape (N, 3)
        Unit normal vectors for each point.

    Raises
    ------
    ImportError
        If open3d is not installed.
    """
    try:
        import open3d as o3d
    except ImportError:
        raise ImportError("open3d is required for normal estimation.")

    from .loader import numpy_to_o3d

    pcd = numpy_to_o3d(pts)
    vp = viewpoint if viewpoint is not None else np.zeros(3)

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_towards_camera_location(camera_location=vp.astype(np.float64))

    normals = np.asarray(pcd.normals, dtype=np.float64)
    return normals


def preprocess_cloud(
    pts: np.ndarray,
    voxel_size: float = 0.05,
    estimate_norms: bool = True,
    normal_radius: float = 0.1,
    normal_max_nn: int = 30,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Convenience wrapper: downsample + optionally estimate normals.

    Parameters
    ----------
    pts : (N, 3) input cloud.
    voxel_size : float  — voxel edge length for downsampling.
    estimate_norms : bool  — whether to compute normals.
    normal_radius : float  — neighbourhood radius for PCA normals.
    normal_max_nn : int  — max neighbours for PCA normals.

    Returns
    -------
    downsampled : (M, 3)
    normals     : (M, 3) or None
    """
    downsampled = voxel_downsample_fast(pts, voxel_size)

    normals = None
    if estimate_norms:
        try:
            normals = estimate_normals(downsampled, radius=normal_radius, max_nn=normal_max_nn)
        except ImportError:
            normals = None

    return downsampled, normals
