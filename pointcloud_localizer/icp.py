"""
icp.py — Hand-Written ICP Registration Engine
==============================================
Implements the full Iterative Closest Point (ICP) algorithm from scratch.
No open3d.registration calls are made anywhere in this file.

Algorithm overview
------------------
ICP minimises the sum of squared distances between corresponding point pairs
by alternating between two steps:

  E-step (correspondence):
      For each point in the *source* cloud, find its nearest neighbour in the
      *target* cloud using a KD-tree.

  M-step (minimisation):
      Given the correspondences, find the rigid transform T* = (R*, t*) that
      minimises Σ ||R p_i + t - q_i||².  This has a closed-form SVD solution.

  Convergence:
      Repeat until the RMSE change between iterations is below a threshold,
      or a maximum iteration count is reached.

Choice: point-to-point vs. point-to-plane
------------------------------------------
We implement **both** and let the caller choose via the `mode` parameter.

Point-to-point (default for new users):
  Minimise  Σ ||R p_i + t − q_i||²
  Solved exactly via SVD on the cross-covariance matrix.
  Pros: robust, works on sparse clouds, no normals needed.
  Cons: slower convergence on smooth surfaces.

Point-to-plane (recommended for dense, smooth scans):
  Minimise  Σ (n_i · (R p_i + t − q_i))²
  where n_i is the target surface normal at q_i.
  We use the linearisation of R (small-angle) → linear least squares,
  iterating the linearisation (this is the standard Rusinkiewicz 2001
  approach).
  Pros: ~5× faster convergence on planar/smooth scenes.
  Cons: requires reliable normals; can diverge on sparse or noisy clouds.

  **We default to point-to-point** because it is more robust across the noise
  sweep, requires no normals, and is the better choice for an unknown cloud.

SVD step (point-to-point)
--------------------------
Let μ_p = mean(P), μ_q = mean(Q).
Centred sets: P̃ = P − μ_p, Q̃ = Q − μ_q.
Cross-covariance: H = P̃ᵀ Q̃  → (3×3).
SVD: H = U Σ Vᵀ.
Optimal rotation: R* = V Uᵀ.
  (Handle reflection: if det(R*) < 0, flip the last column of V.)
Optimal translation: t* = μ_q − R* μ_p.

KD-tree correspondence
-----------------------
scipy.spatial.KDTree is used for the nearest-neighbour search.  It offers
O(N log N) build + O(log N) per query, which is significantly faster than
brute-force O(N²) for any cloud larger than ~500 points.

Outlier rejection
-----------------
Correspondences with distance > `max_corr_dist` are excluded.
This prevents distant, spurious matches from corrupting the transform
estimate — a common failure mode in noisy or partially overlapping clouds.
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

from scipy.spatial import KDTree


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ICPResult:
    """Holds everything returned by a single ICP run.

    Attributes
    ----------
    transform : (4, 4) SE(3) matrix — estimated source→target transform.
    rmse_history : list of float — RMSE at the end of each iteration.
    n_iterations : int — number of iterations performed.
    converged : bool — True if RMSE change fell below tolerance.
    final_rmse : float — RMSE of the last iteration.
    runtime_s : float — wall-clock time in seconds.
    """
    transform    : np.ndarray           # (4, 4)
    rmse_history : List[float] = field(default_factory=list)
    n_iterations : int = 0
    converged    : bool = False
    final_rmse   : float = float("inf")
    runtime_s    : float = 0.0

    def __repr__(self):
        return (
            f"ICPResult(iters={self.n_iterations}, "
            f"converged={self.converged}, "
            f"final_rmse={self.final_rmse:.6f} m, "
            f"runtime={self.runtime_s:.3f} s)"
        )


# ---------------------------------------------------------------------------
# Low-level SVD solvers
# ---------------------------------------------------------------------------

def _solve_point_to_point(
    P: np.ndarray,   # (M, 3) source correspondences
    Q: np.ndarray,   # (M, 3) target correspondences
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form SVD solution for point-to-point ICP.

    Derives the optimal (R, t) that minimises Σ‖R p_i + t − q_i‖².

    Parameters
    ----------
    P : (M, 3) source points (filtered correspondences)
    Q : (M, 3) target points (filtered correspondences)

    Returns
    -------
    R : (3, 3) rotation matrix
    t : (3,)   translation vector
    """
    # 1. Compute centroids
    mu_p = P.mean(axis=0)  # (3,)
    mu_q = Q.mean(axis=0)  # (3,)

    # 2. Centre the point sets
    P_c = P - mu_p   # (M, 3)
    Q_c = Q - mu_q   # (M, 3)

    # 3. Cross-covariance matrix H = P̃ᵀ Q̃  →  (3, 3)
    H = P_c.T @ Q_c

    # 4. SVD decomposition
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T

    # 5. Recover rotation, handling reflection (det = -1) case
    R = V @ U.T
    if np.linalg.det(R) < 0:
        # Flip the last column of V to force det = +1
        V[:, -1] *= -1
        R = V @ U.T

    # 6. Recover translation
    t = mu_q - R @ mu_p

    return R, t


def _solve_point_to_plane(
    P       : np.ndarray,   # (M, 3) source correspondences
    Q       : np.ndarray,   # (M, 3) target correspondences
    normals : np.ndarray,   # (M, 3) target normals at Q
) -> Tuple[np.ndarray, np.ndarray]:
    """Linearised point-to-plane ICP step (Rusinkiewicz & Levoy 2001).

    Minimises Σ (n_i · (R p_i + t − q_i))².
    Under small-angle linearisation R ≈ I + [ω]× (skew-symmetric), this
    becomes a 6-DOF linear system: A x = b where x = [ω_x, ω_y, ω_z, t_x, t_y, t_z].

    Parameters
    ----------
    P       : (M, 3) source points
    Q       : (M, 3) target points
    normals : (M, 3) target surface normals (unit vectors)

    Returns
    -------
    R : (3, 3) rotation matrix  (from the estimated ω via Rodrigues)
    t : (3,)   translation vector
    """
    # Build the 6-DOF linear system  A x = b
    # Each row: [cross(p, n)  |  n] · [ω; t] = n · (q - p)
    cross_pn = np.cross(P, normals)           # (M, 3)
    A = np.hstack([cross_pn, normals])         # (M, 6)
    residual = Q - P                           # (M, 3)
    b = (residual * normals).sum(axis=1)      # (M,)

    # Solve with least squares (overdetermined system)
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    omega = x[:3]  # rotation vector (axis-angle)
    t     = x[3:]  # translation

    # Convert rotation vector → rotation matrix via Rodrigues
    angle = np.linalg.norm(omega)
    if angle < 1e-10:
        R = np.eye(3)
    else:
        axis = omega / angle
        ax, ay, az = axis
        c, s = np.cos(angle), np.sin(angle)
        t1 = 1.0 - c
        R = np.array([
            [t1*ax*ax + c,    t1*ax*ay - s*az, t1*ax*az + s*ay],
            [t1*ax*ay + s*az, t1*ay*ay + c,    t1*ay*az - s*ax],
            [t1*ax*az - s*ay, t1*ay*az + s*ax, t1*az*az + c   ],
        ])

    return R, t


# ---------------------------------------------------------------------------
# Main ICP engine
# ---------------------------------------------------------------------------

def icp(
    source         : np.ndarray,
    target         : np.ndarray,
    init_transform : Optional[np.ndarray] = None,
    mode           : str = "point_to_point",
    target_normals : Optional[np.ndarray] = None,
    max_iterations : int = 100,
    tolerance      : float = 1e-6,
    max_corr_dist  : Optional[float] = None,
) -> ICPResult:
    """Run ICP to align *source* onto *target*.

    This is the core algorithm.  No external ICP library functions are called.

    Parameters
    ----------
    source : (N, 3) source point cloud.
    target : (M, 3) target point cloud.
    init_transform : (4, 4) or None.
        Initial guess for the transform.  Defaults to identity (no initial
        alignment).  For large misalignments a good initial guess is crucial.
    mode : {'point_to_point', 'point_to_plane'}
        Minimisation objective.  'point_to_plane' requires target_normals.
    target_normals : (M, 3) or None.
        Required when mode == 'point_to_plane'.
    max_iterations : int
        Hard cap on iteration count.
    tolerance : float
        Convergence threshold on |RMSE(k) − RMSE(k−1)|.
    max_corr_dist : float or None.
        Reject correspondences farther than this distance (in metres).
        None → auto-set to 5× the median nearest-neighbour distance in the
        initial configuration (a common heuristic).

    Returns
    -------
    ICPResult
        Contains the estimated transform, RMSE history, convergence flag, etc.

    Raises
    ------
    ValueError
        If mode == 'point_to_plane' but target_normals is None.
        If inputs are not (N, 3) arrays.
    """
    # ---- Input validation -----------------------------------------------
    if source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"source must be (N, 3), got {source.shape}")
    if target.ndim != 2 or target.shape[1] != 3:
        raise ValueError(f"target must be (M, 3), got {target.shape}")
    if mode == "point_to_plane" and target_normals is None:
        raise ValueError("target_normals must be provided for point_to_plane mode.")
    if mode not in ("point_to_point", "point_to_plane"):
        raise ValueError(f"Unknown mode: {mode!r}. Use 'point_to_point' or 'point_to_plane'.")

    t_start = time.perf_counter()

    # ---- Initialise running transform T (applied to source in-place) ----
    T_accum = np.eye(4) if init_transform is None else init_transform.copy()

    # Apply the initial transform to get the working source
    src = _apply_transform_pts(source, T_accum)

    # ---- Build KD-tree on target (done once — O(M log M)) ---------------
    tree = KDTree(target)

    # ---- Auto-set max correspondence distance ---------------------------
    if max_corr_dist is None:
        # Query each source point's nearest target neighbour and take median
        dists_init, _ = tree.query(src, k=1, workers=1)
        max_corr_dist = 5.0 * float(np.median(dists_init))
        # Ensure a sensible floor so we don't reject everything initially
        max_corr_dist = max(max_corr_dist, 0.01)

    rmse_history: List[float] = []
    converged    = False
    prev_rmse    = float("inf")

    # ---- Main ICP loop --------------------------------------------------
    for iteration in range(max_iterations):

        # E-step: nearest-neighbour correspondence (KD-tree query)
        # tree.query returns (distances, indices) for k=1 nearest neighbour
        dists, nn_idx = tree.query(src, k=1, workers=1)

        # Outlier rejection: discard correspondences beyond max_corr_dist
        valid_mask = dists < max_corr_dist
        if valid_mask.sum() < 6:
            # Too few valid correspondences — cannot solve the system
            break

        P = src[valid_mask]                         # (M', 3) source corr.
        Q = target[nn_idx[valid_mask]]               # (M', 3) target corr.

        # RMSE over valid correspondences
        rmse = float(np.sqrt((dists[valid_mask] ** 2).mean()))
        rmse_history.append(rmse)

        # M-step: solve for (R, t)
        if mode == "point_to_point":
            R, t = _solve_point_to_point(P, Q)
        else:
            # point_to_plane
            N_q = target_normals[nn_idx[valid_mask]]  # normals at target corr.
            R, t = _solve_point_to_plane(P, Q, N_q)

        # Accumulate the incremental transform
        delta_T  = _mat44(R, t)
        T_accum  = delta_T @ T_accum

        # Apply incremental transform to the working source
        src = _apply_transform_pts(src, delta_T)

        # Shrink max_corr_dist as we converge (optional annealing)
        # This helps avoid getting stuck at large distances later
        # max_corr_dist = max(max_corr_dist * 0.99, 0.005)

        # Convergence check
        delta_rmse = abs(prev_rmse - rmse)
        prev_rmse  = rmse
        if delta_rmse < tolerance:
            converged = True
            break

    # ---- Pack result ----------------------------------------------------
    result = ICPResult(
        transform    = T_accum,
        rmse_history = rmse_history,
        n_iterations = len(rmse_history),
        converged    = converged,
        final_rmse   = rmse_history[-1] if rmse_history else float("inf"),
        runtime_s    = time.perf_counter() - t_start,
    )

    _print_summary(result)
    return result


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _apply_transform_pts(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply 4×4 SE(3) transform to (N, 3) points."""
    R = T[:3, :3]
    t = T[:3,  3]
    return (R @ pts.T).T + t


def _mat44(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4×4 SE(3) matrix from a 3×3 rotation and 3-vector."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = t
    return T


def _print_summary(result: ICPResult) -> None:
    """Print a concise registration summary to stdout."""
    status = "CONVERGED" if result.converged else "MAX_ITER"
    print(
        f"[ICP] {status} | "
        f"iters={result.n_iterations} | "
        f"final_RMSE={result.final_rmse:.6f} m | "
        f"runtime={result.runtime_s:.3f} s"
    )
