# PROMPTS.md — Most Useful LLM Prompts Used

This document records the most effective prompts used during development of `pointcloud-localizer`.

---

## 1. Initial architecture scoping

> **Prompt:**
> "I need to build a point-cloud registration tool from scratch in Python.
> The ICP loop must be hand-written (no open3d.registration).
> What modules should I split the code into, and what are the key design
> decisions for each? Focus on the boundary between what I should write
> myself vs. what I can delegate to open3d."

**Why it was useful:** This forced explicit separation of concerns early.
The answer surfaced the key trade-off: ICP core (write yourself) vs.
normal estimation / file I/O (delegate to Open3D's C++ backend).

---

## 2. SVD derivation for point-to-point ICP

> **Prompt:**
> "Derive step by step the closed-form SVD solution for point-to-point ICP.
> Given matched pairs (p_i, q_i), minimise Σ ‖R p_i + t − q_i‖².
> Show why we need to centre the point sets first, and handle the
> reflection ambiguity in the SVD."

**Why it was useful:** The derivation clarified the centroid subtraction
step and the det(R) < 0 → flip last column of V fix, which is easy to
forget and causes subtle mirroring bugs.

---

## 3. Point-to-plane linearisation

> **Prompt:**
> "Explain the linearised point-to-plane ICP formulation (Rusinkiewicz 2001).
> Show how small-angle approximation of R turns the problem into a 6×6
> linear system, and write the A matrix and b vector explicitly."

**Why it was useful:** Directly produced the `cross(p, n) | n` structure
of the A matrix used in `_solve_point_to_plane`, avoiding off-by-one
indexing errors.

---

## 4. KD-tree outlier rejection heuristic

> **Prompt:**
> "What is a robust heuristic for setting the max-correspondence-distance
> threshold in ICP? I want to start loose and tighten as the algorithm
> converges, without requiring the user to tune it manually."

**Why it was useful:** Surfaced the '5× median nearest-neighbour distance'
heuristic, which is used in several open-source ICP libraries and works
well across the noise levels in the robustness sweep.

---

## 5. Uniform sphere sampling without pole bunching

> **Prompt:**
> "What is the correct way to sample points uniformly on the surface of a
> sphere? Why does (θ, φ) uniform sampling produce pole bunching, and
> what is the Marsaglia alternative?"

**Why it was useful:** Confirmed the N(0,1)³ + normalise trick and
explained exactly why latitude-longitude sampling is non-uniform,
which mattered for the torus sampler too.

---

## 6. Geodesic rotation error metric

> **Prompt:**
> "What is the correct metric for comparing two rotation matrices?
> I want something that is frame-invariant, numerically stable,
> and returns an angle in degrees. Show the formula and explain
> the clipping needed for numerical stability."

**Why it was useful:** Confirmed the geodesic formula
`arccos((trace(R_gt⁻¹ R_est) − 1) / 2)` and explained why clipping to
[−1, 1] is needed (floating-point can produce trace values like 3.0000001).

---

## 7. Voxel downsampling without Open3D

> **Prompt:**
> "Implement voxel grid downsampling in pure NumPy without using Open3D.
> For each voxel, return the centroid of all points that fall within it.
> Show two versions: a readable dict-based version and a faster
> argsort+unique version."

**Why it was useful:** Produced both implementations used in `preprocess.py`,
with a clear explanation of the stride encoding trick for the fast version.

---

## 8. pytest fixture design for point cloud tests

> **Prompt:**
> "I want to write pytest tests for an ICP library.
> I have multiple test classes that all need a pre-generated sphere cloud.
> How should I structure the fixtures to avoid re-generating the cloud
> for every test, and how do I share them across test classes?"

**Why it was useful:** Confirmed `scope='module'` fixtures are the right
pattern here, saving ~2 seconds of cloud-generation time per test class.

---

## 9. SE(3) matrix validation in tests

> **Prompt:**
> "What properties must a 4×4 matrix satisfy to be a valid SE(3) element?
> Write NumPy assertions for all of them — I want to validate ICP output."

**Why it was useful:** Produced the three checks used in
`test_transform_is_valid_rotation`:
- det(R) ≈ +1
- RᵀR ≈ I₃
- bottom row = [0, 0, 0, 1]

---

## 10. Robustness sweep design

> **Prompt:**
> "Design a 2-factor experiment to evaluate ICP robustness:
> factors are noise level σ (0, 0.005, 0.02 m) and initial misalignment
> magnitude (10°, 30°, 60°). What metrics should I report and how should
> I visualise the results?"

**Why it was useful:** Suggested the heatmap visualisation (rotation error
and translation error as separate colormaps) with annotated cell values,
which is far more readable than a line plot when sweeping two parameters.
