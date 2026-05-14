# PROMPTS.md



## 1. SVD derivation for point-to-point ICP

Derive step by step the closed-form SVD solution for point-to-point ICP. Given matched pairs (p_i, q_i), minimise Σ ‖R p_i + t − q_i‖². Show why we need to centre the point sets first, and handle the reflection ambiguity in the SVD.

## 2. Point-to-plane linearisation

Explain the linearised point-to-plane ICP formulation (Rusinkiewicz 2001). Show how the small-angle approximation of R turns the problem into a 6×6 linear system, and write the A matrix and b vector explicitly.

## 3. Voxel downsampling without Open3D

Implement voxel grid downsampling in pure NumPy without using Open3D. For each voxel, return the centroid of all points that fall within it. Show two versions: a readable dict-based version and a faster argsort+unique version.

## 4. Geodesic rotation error metric

What is the correct metric for comparing two rotation matrices? I want something that is frame-invariant, numerically stable, and returns an angle in degrees. Show the formula and explain the clipping needed for numerical stability.

## 5. Robustness sweep design

Design a 2-factor experiment to evaluate ICP robustness: factors are noise level σ (0, 0.005, 0.02 m) and initial misalignment magnitude (10°, 30°, 60°). What metrics should I report and how should I visualise the results?