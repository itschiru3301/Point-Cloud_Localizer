"""
cli.py — Command-Line Interface
================================
Entry point for the pointcloud-localizer tool.

Usage examples
--------------
# 1. Synthetic demo (default: sphere, noise=0.005, rot=30°, trans=0.3)
python -m pointcloud_localizer.cli demo

# 2. Robustness sweep
python -m pointcloud_localizer.cli sweep

# 3. Register two PLY files
python -m pointcloud_localizer.cli register --source scan_a.ply --target scan_b.ply

# 4. Custom synthetic run
python -m pointcloud_localizer.cli demo --shape torus --n-points 8000 \\
    --noise 0.01 --rot-mag 45 --trans-mag 0.5 --mode point_to_plane

Design notes
------------
We use argparse (stdlib) rather than Click or Typer so the tool has zero
CLI dependencies beyond what's already installed.
"""

from __future__ import annotations

import argparse
import sys
import time
import numpy as np
from pathlib import Path

# Ensure the package root is on the path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pointcloud_localizer.synthetic  import (
    generate_sphere_cloud, generate_box_cloud, generate_torus_cloud,
    make_scene_pair, make_random_transform,
)
from pointcloud_localizer.preprocess import preprocess_cloud
from pointcloud_localizer.icp        import icp
from pointcloud_localizer.evaluate   import (
    evaluate_registration, plot_rmse_curve,
    plot_clouds_before_after, plot_robustness_sweep,
    print_results_table,
)
from pointcloud_localizer.loader     import load_point_cloud

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


# ---------------------------------------------------------------------------
# Sub-command: demo
# ---------------------------------------------------------------------------

def cmd_demo(args) -> None:
    """Run a single ICP demo on a synthetic point cloud pair."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  POINTCLOUD-LOCALIZER  —  Synthetic Demo")
    print(f"{'='*60}")

    # 1. Generate source cloud
    shape_fn = {
        "sphere": generate_sphere_cloud,
        "box"   : generate_box_cloud,
        "torus" : generate_torus_cloud,
    }[args.shape]

    print(f"\n[1] Generating {args.shape} cloud  (N={args.n_points})")
    source_raw = shape_fn(n_points=args.n_points, noise_std=0.0, seed=42)

    # 2. Create target = source + known transform + noise
    print(f"[2] Applying ground-truth transform  (rot_max={args.rot_mag} deg, "
          f"trans_max={args.trans_mag} m, noise_sigma={args.noise} m)")
    source_raw, target_raw, T_gt = make_scene_pair(
        source_raw,
        rot_mag_deg=args.rot_mag,
        trans_mag_m=args.trans_mag,
        noise_std=args.noise,
        seed=args.seed,
    )
    print(f"   Ground-truth T_gt =\n{T_gt}")

    # 3. Voxel downsample
    print(f"\n[3] Preprocessing  (voxel_size={args.voxel_size} m)")
    src_ds, src_normals = preprocess_cloud(
        source_raw, voxel_size=args.voxel_size,
        estimate_norms=(args.mode == "point_to_plane"),
    )
    tgt_ds, tgt_normals = preprocess_cloud(
        target_raw, voxel_size=args.voxel_size,
        estimate_norms=(args.mode == "point_to_plane"),
    )
    print(f"   Source: {len(source_raw)} -> {len(src_ds)} pts  |  "
          f"Target: {len(target_raw)} -> {len(tgt_ds)} pts")

    # 4. Plot before registration
    print(f"\n[4] Saving before/after plot...")
    before_path = OUTPUT_DIR / "before_after_registration.png"
    # We'll call plot_clouds_before_after after ICP so save_path is set

    # 5. Run ICP
    print(f"[5] Running ICP  (mode={args.mode}, max_iter={args.max_iter}, tol={args.tol:.0e})")
    result = icp(
        source         = src_ds,
        target         = tgt_ds,
        mode           = args.mode,
        target_normals = tgt_normals if args.mode == "point_to_plane" else None,
        max_iterations = args.max_iter,
        tolerance      = args.tol,
    )
    print(f"   Estimated T_est =\n{result.transform}")

    # 6. Evaluate
    print(f"\n[6] Evaluating accuracy vs ground-truth...")
    metrics = evaluate_registration(result.transform, T_gt)

    # 7. Save plots
    print(f"\n[7] Saving outputs -> {OUTPUT_DIR}/")
    fig_rmse = plot_rmse_curve(
        result.rmse_history,
        title=f"RMSE Convergence ({args.shape}, sigma={args.noise}, rot={args.rot_mag} deg)",
        save_path=OUTPUT_DIR / "rmse_convergence.png",
    )
    plt_ba = plot_clouds_before_after(
        source_raw, target_raw, result.transform, T_gt,
        save_path=before_path,
    )
    print(f"\n{'='*60}")
    print(f"  DONE | rot_err={metrics['rotation_error_deg']:.4f} deg | "
          f"trans_err={metrics['translation_error_m']:.6f} m")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Sub-command: sweep
# ---------------------------------------------------------------------------

def cmd_sweep(args) -> None:
    """Run a 3×3 robustness sweep over noise levels and misalignment magnitudes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  POINTCLOUD-LOCALIZER  —  Robustness Sweep")
    print(f"{'='*60}\n")

    NOISE_LEVELS  = [0.0, 0.005, 0.02]
    ROT_MAGNITUDES = [10.0, 30.0, 60.0]

    results_table = []
    total = len(NOISE_LEVELS) * len(ROT_MAGNITUDES)
    run_idx = 0

    for noise_std in NOISE_LEVELS:
        for rot_mag in ROT_MAGNITUDES:
            run_idx += 1
            print(f"[Sweep {run_idx:02d}/{total}] noise_sigma={noise_std:.3f} m, "
                  f"rot_max={rot_mag:.0f} deg")

            # Generate cloud pair — use BOX (non-rotationally-symmetric) so
            # ICP has a unique rotation optimum and rotation errors are meaningful.
            # A sphere would always converge to RMSE~0 regardless of orientation.
            source_raw = generate_box_cloud(n_points=3000, noise_std=0.0, seed=42)
            source_raw, target_raw, T_gt = make_scene_pair(
                source_raw,
                rot_mag_deg=rot_mag,
                trans_mag_m=0.3,
                noise_std=noise_std,
                seed=run_idx * 13,
            )

            # Preprocess
            src_ds, _ = preprocess_cloud(source_raw, voxel_size=0.05,
                                          estimate_norms=False)
            tgt_ds, _ = preprocess_cloud(target_raw, voxel_size=0.05,
                                          estimate_norms=False)

            # ICP
            result = icp(
                source=src_ds, target=tgt_ds,
                mode="point_to_point",
                max_iterations=100, tolerance=1e-6,
            )

            # Evaluate
            rot_err = 0.0
            tra_err = 0.0
            try:
                rot_err = float(np.degrees(np.arccos(np.clip(
                    (np.trace(T_gt[:3,:3].T @ result.transform[:3,:3]) - 1) / 2,
                    -1, 1
                ))))
                tra_err = float(np.linalg.norm(result.transform[:3,3] - T_gt[:3,3]))
            except Exception:
                pass

            results_table.append({
                "noise_std"          : noise_std,
                "rot_mag_deg"        : rot_mag,
                "rotation_error_deg" : rot_err,
                "translation_error_m": tra_err,
                "final_rmse"         : result.final_rmse,
                "converged"          : result.converged,
            })

    # Print table
    print()
    print_results_table(results_table)

    # Save heatmap
    fig = plot_robustness_sweep(results_table,
                                 save_path=OUTPUT_DIR / "robustness_sweep.png")
    print(f"\n[Sweep] All results saved to {OUTPUT_DIR}/")


# ---------------------------------------------------------------------------
# Sub-command: register (real files)
# ---------------------------------------------------------------------------

def cmd_register(args) -> None:
    """Register two point cloud files (PLY / PCD) and save results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[Register] Loading source: {args.source}")
    source = load_point_cloud(args.source)

    print(f"[Register] Loading target: {args.target}")
    target = load_point_cloud(args.target)

    print(f"[Register] Preprocessing (voxel_size={args.voxel_size} m)...")
    src_ds, src_normals = preprocess_cloud(
        source, voxel_size=args.voxel_size,
        estimate_norms=(args.mode == "point_to_plane"),
    )
    tgt_ds, tgt_normals = preprocess_cloud(
        target, voxel_size=args.voxel_size,
        estimate_norms=(args.mode == "point_to_plane"),
    )
    print(f"   Source: {len(source)} -> {len(src_ds)} pts | "
          f"Target: {len(target)} -> {len(tgt_ds)} pts")

    print(f"[Register] Running ICP (mode={args.mode})...")
    result = icp(
        source=src_ds, target=tgt_ds,
        mode=args.mode,
        target_normals=tgt_normals if args.mode == "point_to_plane" else None,
        max_iterations=args.max_iter,
        tolerance=args.tol,
    )

    print(f"\n[Register] Estimated transform:\n{result.transform}")

    plot_rmse_curve(result.rmse_history, save_path=OUTPUT_DIR / "rmse_convergence.png")
    plot_clouds_before_after(source, target, result.transform,
                              save_path=OUTPUT_DIR / "before_after_registration.png")
    print(f"\n[Register] Done! Outputs saved to {OUTPUT_DIR}/")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pointcloud_localizer",
        description="Pointcloud-Localizer: ICP-based 3-D scan registration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---------- demo ----------
    p_demo = sub.add_parser("demo", help="Single synthetic ICP demo.")
    p_demo.add_argument("--shape",       default="sphere",
                        choices=["sphere", "box", "torus"],
                        help="Primitive shape to sample (default: sphere).")
    p_demo.add_argument("--n-points",   type=int,   default=5000,
                        help="Number of points to sample (default: 5000).")
    p_demo.add_argument("--noise",      type=float, default=0.005,
                        help="Gaussian noise σ in metres (default: 0.005).")
    p_demo.add_argument("--rot-mag",    type=float, default=30.0,
                        help="Max initial misalignment rotation (deg, default: 30).")
    p_demo.add_argument("--trans-mag",  type=float, default=0.3,
                        help="Max initial misalignment translation (m, default: 0.3).")
    p_demo.add_argument("--mode",       default="point_to_point",
                        choices=["point_to_point", "point_to_plane"],
                        help="ICP minimisation mode (default: point_to_point).")
    p_demo.add_argument("--voxel-size", type=float, default=0.05,
                        help="Voxel grid size for downsampling (m, default: 0.05).")
    p_demo.add_argument("--max-iter",   type=int,   default=100,
                        help="Max ICP iterations (default: 100).")
    p_demo.add_argument("--tol",        type=float, default=1e-6,
                        help="RMSE convergence tolerance (default: 1e-6).")
    p_demo.add_argument("--seed",       type=int,   default=7,
                        help="Random seed (default: 7).")
    p_demo.set_defaults(func=cmd_demo)

    # ---------- sweep ----------
    p_sweep = sub.add_parser("sweep", help="Robustness sweep (3×3 grid).")
    p_sweep.set_defaults(func=cmd_sweep)

    # ---------- register ----------
    p_reg = sub.add_parser("register", help="Register two real point cloud files.")
    p_reg.add_argument("--source",     required=True, help="Source cloud file.")
    p_reg.add_argument("--target",     required=True, help="Target cloud file.")
    p_reg.add_argument("--mode",       default="point_to_point",
                       choices=["point_to_point", "point_to_plane"])
    p_reg.add_argument("--voxel-size", type=float, default=0.05)
    p_reg.add_argument("--max-iter",   type=int,   default=100)
    p_reg.add_argument("--tol",        type=float, default=1e-6)
    p_reg.set_defaults(func=cmd_register)

    return parser


def main():
    import matplotlib
    matplotlib.use("Agg")   # Non-interactive backend for headless runs

    parser = build_parser()
    args   = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
