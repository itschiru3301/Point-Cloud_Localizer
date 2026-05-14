"""
evaluate.py — Registration Accuracy Metrics and Visualisation
=============================================================
Compares the estimated transform from ICP against the ground-truth transform
and computes:
  - Rotation error in degrees
  - Translation error in metres
  - RMSE vs. iteration plots
  - Before/after registration visualisations
  - Robustness sweep summary table/plot

All plotting uses matplotlib (no open3d visualisation windows needed for
automated evaluation).

Design notes
------------
Rotation error metric
    We use the geodesic distance on SO(3):
        θ_err = arccos(clip((trace(R_err) - 1) / 2, -1, 1))
    where R_err = R_gt⁻¹ @ R_est = R_gtᵀ @ R_est.
    This gives the minimum rotation angle needed to move from R_est to R_gt,
    i.e., the "angle between two rotation matrices" on the manifold.
    It is invariant to the choice of coordinate frame.

Translation error metric
    Euclidean distance between estimated and ground-truth translation vectors:
        t_err = ‖t_est − t_gt‖₂
    This is the absolute positioning error in metres.

RMSE convergence plot
    Plots iteration number (x-axis) vs. per-iteration RMSE (y-axis).
    A well-behaved ICP run shows monotonically decreasing RMSE.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .synthetic import apply_transform


# ---------------------------------------------------------------------------
# Core error metrics
# ---------------------------------------------------------------------------

def rotation_error_deg(T_est: np.ndarray, T_gt: np.ndarray) -> float:
    """Geodesic rotation error between two SE(3) transforms (degrees).

    Parameters
    ----------
    T_est : (4, 4) estimated transform from ICP.
    T_gt  : (4, 4) ground-truth transform.

    Returns
    -------
    float — rotation error in degrees ∈ [0, 180].
    """
    R_est = T_est[:3, :3]
    R_gt  = T_gt [:3, :3]

    # Relative rotation: how much R_est differs from R_gt
    R_err = R_gt.T @ R_est   # R_gt⁻¹ @ R_est

    # Clamp trace to valid range for arccos
    trace_val = (np.trace(R_err) - 1.0) / 2.0
    trace_val = np.clip(trace_val, -1.0, 1.0)

    angle_rad = np.arccos(trace_val)
    return float(np.degrees(angle_rad))


def translation_error_m(T_est: np.ndarray, T_gt: np.ndarray) -> float:
    """Euclidean translation error between two SE(3) transforms (metres).

    Parameters
    ----------
    T_est : (4, 4) estimated transform.
    T_gt  : (4, 4) ground-truth transform.

    Returns
    -------
    float — translation error in metres.
    """
    t_est = T_est[:3, 3]
    t_gt  = T_gt [:3, 3]
    return float(np.linalg.norm(t_est - t_gt))


def evaluate_registration(
    T_est: np.ndarray,
    T_gt : np.ndarray,
) -> Dict[str, float]:
    """Compute all accuracy metrics for a single registration run.

    Parameters
    ----------
    T_est : (4, 4) estimated transform.
    T_gt  : (4, 4) ground-truth transform.

    Returns
    -------
    dict with keys:
        'rotation_error_deg'   : float
        'translation_error_m'  : float
    """
    rot_err = rotation_error_deg(T_est, T_gt)
    tra_err = translation_error_m(T_est, T_gt)

    print(f"[Evaluate] Rotation error  : {rot_err:.4f} °")
    print(f"[Evaluate] Translation error: {tra_err:.6f} m")

    return {
        "rotation_error_deg"  : rot_err,
        "translation_error_m" : tra_err,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_rmse_curve(
    rmse_history : List[float],
    title        : str = "ICP RMSE Convergence",
    save_path    : Optional[str | Path] = None,
    show         : bool = False,
) -> plt.Figure:
    """Plot RMSE vs. iteration number.

    Parameters
    ----------
    rmse_history : list of float — RMSE at each ICP iteration.
    title        : str — plot title.
    save_path    : str or Path or None — if given, save the figure here.
    show         : bool — whether to call plt.show().

    Returns
    -------
    matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    iters = np.arange(1, len(rmse_history) + 1)

    ax.plot(iters, rmse_history, "o-", color="#4C8EDA", linewidth=2,
            markersize=4, label="RMSE per iteration")
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("RMSE (m)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Annotate final RMSE
    ax.annotate(
        f"Final: {rmse_history[-1]:.5f} m",
        xy=(iters[-1], rmse_history[-1]),
        xytext=(-40, 15),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="grey"),
        fontsize=9,
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved RMSE curve → {save_path}")
    if show:
        plt.show()
    return fig


def plot_clouds_before_after(
    source      : np.ndarray,
    target      : np.ndarray,
    T_est       : np.ndarray,
    T_gt        : Optional[np.ndarray] = None,
    save_path   : Optional[str | Path] = None,
    show        : bool = False,
    max_pts     : int = 3_000,
) -> plt.Figure:
    """Side-by-side 3-D scatter: before registration vs. after.

    Parameters
    ----------
    source    : (N, 3) source cloud.
    target    : (M, 3) target cloud.
    T_est     : (4, 4) estimated transform.
    T_gt      : (4, 4) ground-truth transform or None.
    save_path : path to save the figure.
    show      : whether to call plt.show().
    max_pts   : subsample clouds to this many points for faster rendering.

    Returns
    -------
    matplotlib Figure
    """
    # Subsample for display
    def _sub(pts):
        if len(pts) > max_pts:
            idx = np.random.choice(len(pts), max_pts, replace=False)
            return pts[idx]
        return pts

    src_d = _sub(source)
    tgt_d = _sub(target)
    src_aligned = _sub(apply_transform(source, T_est))

    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig)

    # ---- Before ---
    ax1 = fig.add_subplot(gs[0], projection="3d")
    ax1.scatter(*src_d.T, s=1, alpha=0.5, color="#E05C5C", label="Source")
    ax1.scatter(*tgt_d.T, s=1, alpha=0.5, color="#5CA0E0", label="Target")
    ax1.set_title("Before Registration", fontsize=11, fontweight="bold")
    ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")
    ax1.legend(markerscale=5, fontsize=8)

    # ---- After ---
    ax2 = fig.add_subplot(gs[1], projection="3d")
    ax2.scatter(*src_aligned.T, s=1, alpha=0.5, color="#E05C5C", label="Source (aligned)")
    ax2.scatter(*tgt_d.T,       s=1, alpha=0.5, color="#5CA0E0", label="Target")
    title_str = "After Registration (ICP)"
    if T_gt is not None:
        rot_err = rotation_error_deg(T_est, T_gt)
        tra_err = translation_error_m(T_est, T_gt)
        title_str += f"\nRot err={rot_err:.2f}°  Trans err={tra_err:.4f} m"
    ax2.set_title(title_str, fontsize=10, fontweight="bold")
    ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")
    ax2.legend(markerscale=5, fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved before/after plot → {save_path}")
    if show:
        plt.show()
    return fig


def plot_robustness_sweep(
    results_table : List[Dict],
    save_path     : Optional[str | Path] = None,
    show          : bool = False,
) -> plt.Figure:
    """Heatmap + summary for the robustness sweep.

    Parameters
    ----------
    results_table : list of dict, each with keys:
        'noise_std'         : float
        'rot_mag_deg'       : float
        'rotation_error_deg': float
        'translation_error_m': float
        'final_rmse'        : float
        'converged'         : bool
    save_path : path to save figure.
    show : bool

    Returns
    -------
    matplotlib Figure
    """
    import pandas as pd

    df = pd.DataFrame(results_table)
    noise_levels = sorted(df["noise_std"].unique())
    rot_levels   = sorted(df["rot_mag_deg"].unique())

    # Build matrices for heatmap
    rot_err_mat = np.zeros((len(noise_levels), len(rot_levels)))
    tra_err_mat = np.zeros((len(noise_levels), len(rot_levels)))

    for i, ns in enumerate(noise_levels):
        for j, rm in enumerate(rot_levels):
            row = df[(df["noise_std"] == ns) & (df["rot_mag_deg"] == rm)]
            if len(row):
                rot_err_mat[i, j] = row["rotation_error_deg"].values[0]
                tra_err_mat[i, j] = row["translation_error_m"].values[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def _heatmap(ax, mat, title, fmt, cmap):
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(rot_levels)))
        ax.set_xticklabels([f"{r:.0f}°" for r in rot_levels])
        ax.set_yticks(range(len(noise_levels)))
        ax.set_yticklabels([f"σ={n:.3f}" for n in noise_levels])
        ax.set_xlabel("Initial Misalignment (deg)", fontsize=11)
        ax.set_ylabel("Noise Level σ (m)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.tick_params(labelsize=8)
        # Annotate cells
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, fmt.format(mat[i, j]),
                        ha="center", va="center", fontsize=9,
                        color="white" if mat[i, j] > mat.max() * 0.6 else "black")

    _heatmap(axes[0], rot_err_mat, "Rotation Error (°)",     "{:.2f}°",  "RdYlGn_r")
    _heatmap(axes[1], tra_err_mat, "Translation Error (m)", "{:.4f}",   "RdYlGn_r")

    plt.suptitle("ICP Robustness Sweep", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved robustness sweep → {save_path}")
    if show:
        plt.show()
    return fig


def print_results_table(results_table: List[Dict]) -> None:
    """Print a formatted ASCII table of the robustness sweep results."""
    header = (
        f"{'Noise σ (m)':>12} | {'Init rot (°)':>12} | "
        f"{'Rot err (°)':>12} | {'Trans err (m)':>14} | "
        f"{'RMSE final':>12} | {'Converged':>10}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in results_table:
        print(
            f"{r['noise_std']:>12.4f} | {r['rot_mag_deg']:>12.1f} | "
            f"{r['rotation_error_deg']:>12.4f} | {r['translation_error_m']:>14.6f} | "
            f"{r['final_rmse']:>12.6f} | {'YES' if r['converged'] else 'NO':>10}"
        )
    print(sep)
