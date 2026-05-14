"""
pointcloud_localizer
====================
A robotics perception library for point cloud registration using a
hand-written ICP (Iterative Closest Point) algorithm.

Modules
-------
loader      : Load .ply / .pcd files, or wrap numpy arrays as Open3D clouds.
synthetic   : Generate synthetic point clouds with known ground-truth transforms.
preprocess  : Voxel downsampling and normal estimation.
icp         : Our own ICP engine (KD-tree + point-to-plane SVD).
evaluate    : Rotation/translation error metrics and RMSE-vs-iteration plots.
cli         : Command-line entry point tying everything together.
"""

__version__ = "1.0.0"
__author__  = "pointcloud-localizer contributors"

from .loader    import load_point_cloud, numpy_to_o3d, o3d_to_numpy
from .synthetic import (
    generate_sphere_cloud,
    generate_box_cloud,
    generate_torus_cloud,
    apply_transform,
    make_random_transform,
)
from .preprocess import voxel_downsample, estimate_normals
from .icp        import icp
from .evaluate   import (
    rotation_error_deg,
    translation_error_m,
    evaluate_registration,
    plot_rmse_curve,
)

__all__ = [
    "load_point_cloud",
    "numpy_to_o3d",
    "o3d_to_numpy",
    "generate_sphere_cloud",
    "generate_box_cloud",
    "generate_torus_cloud",
    "apply_transform",
    "make_random_transform",
    "voxel_downsample",
    "estimate_normals",
    "icp",
    "rotation_error_deg",
    "translation_error_m",
    "evaluate_registration",
    "plot_rmse_curve",
]
