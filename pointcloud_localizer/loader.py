"""
loader.py — Point Cloud I/O
===========================
Handles loading point clouds from disk (.ply, .pcd) and converting between
Open3D PointCloud objects and raw NumPy arrays.

Design choices
--------------
* We use Open3D's I/O layer (`o3d.io.read_point_cloud`) for file loading.
  Open3D supports PLY, PCD, XYZ, XYZN, XYZRGB and more formats out-of-the-box
  with efficient C++ parsers, so reimplementing parsers adds no value.
  The *algorithm* (ICP) is entirely ours.
* We always return a NumPy (N, 3) float64 array as the canonical in-memory
  representation.  This keeps the ICP engine independent of Open3D.
* The `numpy_to_o3d` helper is used only for visualisation and normal
  estimation (which we delegate to Open3D — see preprocess.py rationale).
"""

from __future__ import annotations

import pathlib
import numpy as np

try:
    import open3d as o3d
    _O3D_AVAILABLE = True
except ImportError:
    _O3D_AVAILABLE = False


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_point_cloud(path: str | pathlib.Path) -> np.ndarray:
    """Load a .ply or .pcd file and return an (N, 3) float64 NumPy array.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the file.  Supported extensions: .ply, .pcd, .xyz, .xyzn,
        .xyzrgb (anything Open3D's read_point_cloud accepts).

    Returns
    -------
    np.ndarray, shape (N, 3), dtype float64
        XYZ coordinates of every point.

    Raises
    ------
    ImportError
        If open3d is not installed.
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the loaded cloud is empty.
    """
    if not _O3D_AVAILABLE:
        raise ImportError(
            "open3d is required for file I/O.  Install with: pip install open3d"
        )

    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float64)

    if pts.size == 0:
        raise ValueError(f"Loaded cloud from {path} is empty.")

    return pts


def numpy_to_o3d(pts: np.ndarray) -> "o3d.geometry.PointCloud":
    """Wrap an (N, 3) NumPy array in an Open3D PointCloud object.

    This is used for visualisation and for normal estimation (Open3D's
    PCA-based normal estimator is fast and reliable).

    Parameters
    ----------
    pts : np.ndarray, shape (N, 3)

    Returns
    -------
    open3d.geometry.PointCloud
    """
    if not _O3D_AVAILABLE:
        raise ImportError("open3d is required.  Install with: pip install open3d")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    return pcd


def o3d_to_numpy(pcd: "o3d.geometry.PointCloud") -> np.ndarray:
    """Extract the (N, 3) points array from an Open3D PointCloud.

    Parameters
    ----------
    pcd : open3d.geometry.PointCloud

    Returns
    -------
    np.ndarray, shape (N, 3), dtype float64
    """
    return np.asarray(pcd.points, dtype=np.float64)


def save_point_cloud(pts: np.ndarray, path: str | pathlib.Path) -> None:
    """Save an (N, 3) array to a PLY file.

    Parameters
    ----------
    pts : np.ndarray, shape (N, 3)
    path : str or pathlib.Path
        Destination file path.  Extension determines format.
    """
    if not _O3D_AVAILABLE:
        raise ImportError("open3d is required.  Install with: pip install open3d")

    pcd = numpy_to_o3d(pts)
    o3d.io.write_point_cloud(str(path), pcd)
