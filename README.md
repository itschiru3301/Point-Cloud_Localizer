# pointcloud-localizer

A robotics perception tool that registers overlapping point clouds using a **hand-written ICP (Iterative Closest Point)** algorithm, estimates the sensor-pose transform, and evaluates registration accuracy.

```
┌─────────────────────────────────────────────────────────┐
│  Scan A (source) ──► ICP ──► T_est ──► Evaluate         │
│  Scan B (target)           vs T_gt  ◄── Synthetic Gen.  │
└─────────────────────────────────────────────────────────┘
```

---

## Setup

### Prerequisites

- Python ≥ 3.9
- pip

### Install dependencies

```bash
pip install numpy scipy matplotlib open3d pandas
```

Or install the package itself (editable mode):

```bash
pip install -e .
```

---

## Running

### 1 · Synthetic demo (single run)

```bash
cd pointcloud_localizer
python -m pointcloud_localizer.cli demo
```

Optional flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--shape` | `sphere` | `sphere`, `box`, or `torus` |
| `--n-points` | `5000` | Points to sample per cloud |
| `--noise` | `0.005` | Gaussian noise σ (metres) |
| `--rot-mag` | `30.0` | Max initial rotation (degrees) |
| `--trans-mag` | `0.3` | Max initial translation (metres) |
| `--mode` | `point_to_point` | `point_to_point` or `point_to_plane` |
| `--voxel-size` | `0.05` | Voxel grid cell size (metres) |
| `--max-iter` | `100` | Max ICP iterations |
| `--seed` | `7` | Random seed |

Example with custom settings:

```bash
python -m pointcloud_localizer.cli demo --shape torus --noise 0.01 --rot-mag 45
```

### 2 · Robustness sweep (3×3 grid)

Runs ICP at 3 noise levels (σ = 0, 0.005, 0.02 m) and 3 misalignment magnitudes (10°, 30°, 60°):

```bash
python -m pointcloud_localizer.cli sweep
```

Outputs a heatmap to `output/robustness_sweep.png` and an ASCII table to stdout.

### 3 · Register two real files (PLY / PCD)

```bash
python -m pointcloud_localizer.cli register \
    --source scan_a.ply \
    --target scan_b.ply \
    --mode point_to_point
```

### 4 · Run tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Outputs

All outputs are written to the `output/` directory:

| File | Description |
|------|-------------|
| `before_after_registration.png` | 3-D scatter before/after alignment |
| `rmse_convergence.png` | RMSE vs. iteration number |
| `robustness_sweep.png` | Heatmap of rot/trans errors across the 3×3 grid |

---

## Package structure

```
pointcloud_localizer/
├── pointcloud_localizer/
│   ├── __init__.py     ← Public API exports
│   ├── loader.py       ← File I/O (.ply, .pcd → NumPy)
│   ├── synthetic.py    ← Synthetic cloud generator (sphere, box, torus)
│   ├── preprocess.py   ← Voxel downsampling + normal estimation
│   ├── icp.py          ← Hand-written ICP engine (KD-tree + SVD)
│   ├── evaluate.py     ← Error metrics + all plots
│   └── cli.py          ← CLI entry point (argparse)
├── tests/
│   ├── conftest.py
│   └── test_icp.py     ← Pytest suite (accuracy + structure + edge cases)
├── output/             ← Generated plots (git-ignored)
├── pyproject.toml
├── README.md
└── PROMPTS.md
```