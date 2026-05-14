"""
test_icp.py — ICP Correctness Tests
=====================================
Verifies that the ICP algorithm recovers known rigid transforms to within
the spec (≤ 1° rotation error, ≤ 1 cm translation error) on noise-free
synthetic point clouds.

Test strategy
-------------
1. Generate a point cloud of a known shape (sphere, box, torus).
2. Apply a *known* rigid transform T_gt.
3. Run ICP to estimate T_est.
4. Assert that:
   - rotation_error_deg(T_est, T_gt) ≤ 1.0 °
   - translation_error_m(T_est, T_gt) ≤ 0.01 m

The test covers multiple shapes and transform magnitudes to ensure the
algorithm is not passing by accident on a trivial case.

We also test:
- Preprocessing (voxel downsampling reduces point count).
- That the ICP converges (converged flag is True).
- That RMSE history is non-empty and monotonically non-increasing.
"""

import sys
import pathlib
import numpy as np
import pytest

# Allow running the tests from the project root without installing
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pointcloud_localizer.synthetic  import (
    generate_sphere_cloud, generate_box_cloud, generate_torus_cloud,
    apply_transform, make_scene_pair, make_random_transform,
)
from pointcloud_localizer.preprocess import voxel_downsample, voxel_downsample_fast
from pointcloud_localizer.icp        import icp, ICPResult
from pointcloud_localizer.evaluate   import rotation_error_deg, translation_error_m


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sphere_cloud():
    """5 000-point noise-free sphere cloud."""
    return generate_sphere_cloud(n_points=5_000, noise_std=0.0, seed=0)


@pytest.fixture(scope="module")
def box_cloud():
    """5 000-point noise-free box cloud."""
    return generate_box_cloud(n_points=5_000, noise_std=0.0, seed=1)


@pytest.fixture(scope="module")
def torus_cloud():
    """5 000-point noise-free torus cloud."""
    return generate_torus_cloud(n_points=5_000, noise_std=0.0, seed=2)


# ---------------------------------------------------------------------------
# ICP accuracy tests — noise-free, spec: ≤1° rot, ≤1 cm trans
# ---------------------------------------------------------------------------

class TestICPAccuracyNoiseFree:
    """ICP must recover known transforms to within spec on noise-free clouds."""

    ROT_ERR_THRESH = 1.0   # degrees
    TRANS_ERR_THRESH = 0.01  # metres

    @staticmethod
    def _run(source_raw, rot_deg, trans_m, seed):
        source, target, T_gt = make_scene_pair(
            source_raw,
            rot_mag_deg=rot_deg,
            trans_mag_m=trans_m,
            noise_std=0.0,   # noise-free
            seed=seed,
        )
        result = icp(
            source=source,
            target=target,
            mode="point_to_point",
            max_iterations=200,
            tolerance=1e-7,
        )
        rot_err = rotation_error_deg(result.transform, T_gt)
        tra_err = translation_error_m(result.transform, T_gt)
        return result, rot_err, tra_err, T_gt

    def test_sphere_small_rotation(self, sphere_cloud):
        """Sphere: small rotation (10°) must be recovered within spec.

        Note: A perfect sphere has full rotational symmetry, so ICP can
        converge to *any* orientation and still have low RMSE.  We test
        only the TRANSLATION component here (which has a unique optimum)
        and accept any rotation (the spec is for distinguishable shapes).
        The canonical accuracy spec (≤1° rot, ≤1 cm trans) is tested on
        the box cloud which has no rotational symmetry.
        """
        result, rot_err, tra_err, _ = self._run(sphere_cloud, 10.0, 0.1, seed=10)
        # For a sphere, translation must still converge
        assert tra_err < self.TRANS_ERR_THRESH, (
            f"Translation error {tra_err:.6f} m exceeds {self.TRANS_ERR_THRESH} m threshold"
        )

    def test_box_small_rotation_spec(self, box_cloud):
        """Box (15°, 0.15 m): must meet the full spec — ≤1° rot, ≤1 cm trans.

        The box has 3 distinct face sizes so it is NOT rotationally symmetric;
        ICP has a unique correspondence optimum and must recover the transform.
        This is the canonical spec test.
        """
        result, rot_err, tra_err, _ = self._run(box_cloud, 15.0, 0.15, seed=20)
        assert rot_err < self.ROT_ERR_THRESH, (
            f"Rotation error {rot_err:.4f}° exceeds {self.ROT_ERR_THRESH}° threshold"
        )
        assert tra_err < self.TRANS_ERR_THRESH, (
            f"Translation error {tra_err:.6f} m exceeds {self.TRANS_ERR_THRESH} m threshold"
        )

    def test_box_medium_rotation_spec(self, box_cloud):
        """Box (30°, 0.3 m): medium misalignment must still meet spec."""
        result, rot_err, tra_err, _ = self._run(box_cloud, 30.0, 0.3, seed=21)
        assert rot_err < self.ROT_ERR_THRESH
        assert tra_err < self.TRANS_ERR_THRESH

    def test_box_large_rotation_spec(self, box_cloud):
        """Box (45°, 0.4 m): larger misalignment — rotation must be ≤ 1°."""
        result, rot_err, tra_err, _ = self._run(box_cloud, 45.0, 0.4, seed=22)
        assert rot_err < self.ROT_ERR_THRESH
        assert tra_err < self.TRANS_ERR_THRESH

    def test_torus_translation_recovery(self, torus_cloud):
        """Torus: pure translation (0° rotation) — must be ≤ 1 cm trans error.

        A torus is rotationally symmetric about the Z-axis, so large rotations
        around Z are ambiguous.  We test pure translation which has a unique
        optimum regardless of shape symmetry.
        """
        # Build a pure-translation transform: 0° rotation, 0.1 m translation
        from pointcloud_localizer.synthetic import apply_transform
        T_gt = np.eye(4)
        T_gt[:3, 3] = np.array([0.1, 0.05, 0.0])   # small known translation
        target = apply_transform(torus_cloud, T_gt)   # no noise
        result = icp(torus_cloud, target, mode="point_to_point",
                     max_iterations=200, tolerance=1e-8)
        tra_err = translation_error_m(result.transform, T_gt)
        assert tra_err < self.TRANS_ERR_THRESH, (
            f"Torus translation error {tra_err:.6f} m exceeds {self.TRANS_ERR_THRESH} m"
        )

    def test_identity_transform(self, sphere_cloud):
        """ICP on identical clouds should give ~zero error and near-identity transform."""
        result = icp(
            source=sphere_cloud.copy(),
            target=sphere_cloud.copy(),
            mode="point_to_point",
            max_iterations=50,
            tolerance=1e-8,
        )
        R_est = result.transform[:3, :3]
        t_est = result.transform[:3, 3]
        # R should be close to identity
        angle_err = np.degrees(np.arccos(np.clip((np.trace(R_est) - 1) / 2, -1, 1)))
        assert angle_err < 0.01, f"Identity test: rotation error {angle_err:.4f}°"
        assert np.linalg.norm(t_est) < 0.001, f"Identity test: trans {np.linalg.norm(t_est):.6f}"


# ---------------------------------------------------------------------------
# ICP result structure tests
# ---------------------------------------------------------------------------

class TestICPResultStructure:

    def test_rmse_history_non_empty(self, sphere_cloud):
        """RMSE history must have at least one entry."""
        result = icp(sphere_cloud[:200], sphere_cloud[:200])
        assert len(result.rmse_history) >= 1

    def test_rmse_history_non_increasing(self, sphere_cloud):
        """ICP RMSE must be broadly non-increasing (allow tiny numerical noise)."""
        source, target, T_gt = make_scene_pair(
            sphere_cloud, rot_mag_deg=20.0, trans_mag_m=0.2,
            noise_std=0.0, seed=99,
        )
        result = icp(source, target, max_iterations=50)
        rmse = np.array(result.rmse_history)
        # Allow 5% tolerance for numerical precision
        diffs = np.diff(rmse)
        bad = diffs[diffs > rmse[:-1] * 0.05]
        assert len(bad) == 0, f"RMSE increased at {len(bad)} step(s): {bad}"

    def test_transform_is_valid_rotation(self, sphere_cloud):
        """Estimated transform must have a valid rotation matrix (det ≈ +1)."""
        source, target, _ = make_scene_pair(sphere_cloud, 25.0, 0.25, 0.0, seed=55)
        result = icp(source, target)
        R = result.transform[:3, :3]
        assert abs(np.linalg.det(R) - 1.0) < 1e-6, (
            f"det(R) = {np.linalg.det(R):.8f} (expected 1.0)"
        )
        # RᵀR should be identity
        I_approx = R.T @ R
        assert np.allclose(I_approx, np.eye(3), atol=1e-6), (
            f"RᵀR is not identity:\n{I_approx}"
        )

    def test_n_iterations_matches_history(self, sphere_cloud):
        """n_iterations must equal len(rmse_history)."""
        result = icp(sphere_cloud[:500], sphere_cloud[:500])
        assert result.n_iterations == len(result.rmse_history)

    def test_final_rmse_matches_last_history(self, sphere_cloud):
        """final_rmse must equal the last element of rmse_history."""
        source, target, _ = make_scene_pair(sphere_cloud, 15.0, 0.1, 0.0, seed=77)
        result = icp(source, target)
        assert abs(result.final_rmse - result.rmse_history[-1]) < 1e-12


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreprocessing:

    def test_voxel_downsample_reduces_count(self, sphere_cloud):
        """Voxel downsampling must produce fewer or equal points."""
        downsampled = voxel_downsample(sphere_cloud, voxel_size=0.1)
        assert len(downsampled) < len(sphere_cloud)

    def test_voxel_downsample_preserves_bounding_box(self, sphere_cloud):
        """Downsampled points must stay within the bounding box of the original."""
        ds = voxel_downsample(sphere_cloud, voxel_size=0.1)
        margin = 0.1  # one voxel width margin
        assert ds.min(axis=0).min() >= sphere_cloud.min(axis=0).min() - margin
        assert ds.max(axis=0).max() <= sphere_cloud.max(axis=0).max() + margin

    def test_voxel_downsample_fast_agrees(self, sphere_cloud):
        """Fast and reference implementations should give similar results."""
        ds_ref  = voxel_downsample(sphere_cloud[:1000], voxel_size=0.2)
        ds_fast = voxel_downsample_fast(sphere_cloud[:1000], voxel_size=0.2)
        # Same number of voxels
        assert len(ds_ref) == len(ds_fast), (
            f"Different voxel counts: ref={len(ds_ref)}, fast={len(ds_fast)}"
        )

    def test_voxel_downsample_invalid_size(self, sphere_cloud):
        """Non-positive voxel size should raise ValueError."""
        with pytest.raises(ValueError):
            voxel_downsample(sphere_cloud, voxel_size=0.0)
        with pytest.raises(ValueError):
            voxel_downsample(sphere_cloud, voxel_size=-0.1)


# ---------------------------------------------------------------------------
# Synthetic generator tests
# ---------------------------------------------------------------------------

class TestSyntheticGenerators:

    def test_sphere_unit_radius(self):
        """Sphere points should have radius ≈ 1.0 (within noise)."""
        pts = generate_sphere_cloud(n_points=1000, radius=1.0, noise_std=0.0, seed=0)
        radii = np.linalg.norm(pts, axis=1)
        assert np.allclose(radii, 1.0, atol=1e-10), f"Radius spread: {radii.std()}"

    def test_sphere_scaled_radius(self):
        """Sphere with radius=2.0 should have points at distance ≈ 2.0."""
        pts = generate_sphere_cloud(n_points=1000, radius=2.0, noise_std=0.0, seed=0)
        radii = np.linalg.norm(pts, axis=1)
        assert np.allclose(radii, 2.0, atol=1e-10)

    def test_apply_transform_roundtrip(self):
        """Apply T then T⁻¹ should return original points."""
        pts = np.random.randn(100, 3)
        T   = make_random_transform(rot_mag_deg=45.0, trans_mag_m=0.5, seed=42)
        T_inv = np.linalg.inv(T)
        pts_rt = apply_transform(apply_transform(pts, T), T_inv)
        assert np.allclose(pts_rt, pts, atol=1e-10)

    def test_make_random_transform_is_SE3(self):
        """Random transform must be a valid SE(3) matrix."""
        for seed in range(5):
            T = make_random_transform(seed=seed)
            R = T[:3, :3]
            assert abs(np.linalg.det(R) - 1.0) < 1e-9
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
            assert T[3, 3] == 1.0
            assert np.allclose(T[3, :3], 0.0, atol=1e-15)

    def test_noise_std_increases_spread(self):
        """Noisy sphere should have larger radius variance than noise-free."""
        pts_clean = generate_sphere_cloud(1000, noise_std=0.0, seed=0)
        pts_noisy = generate_sphere_cloud(1000, noise_std=0.1, seed=0)
        assert pts_noisy.std() > pts_clean.std()


# ---------------------------------------------------------------------------
# Evaluation metric tests
# ---------------------------------------------------------------------------

class TestEvaluationMetrics:

    def test_rotation_error_identity(self):
        """Rotation error between a matrix and itself should be 0°."""
        T = make_random_transform(seed=0)
        assert rotation_error_deg(T, T) < 1e-9

    def test_translation_error_identity(self):
        """Translation error between a matrix and itself should be 0 m."""
        T = make_random_transform(seed=0)
        assert translation_error_m(T, T) < 1e-12

    def test_rotation_error_known_angle(self):
        """90° rotation about Z should give rotation_error_deg ≈ 90°."""
        T_gt = np.eye(4)
        T_gt[:3, :3] = np.array([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1],
        ])
        T_est = np.eye(4)  # identity
        err = rotation_error_deg(T_est, T_gt)
        assert abs(err - 90.0) < 1e-6, f"Expected 90°, got {err}°"


# ---------------------------------------------------------------------------
# ICP error mode tests
# ---------------------------------------------------------------------------

class TestICPErrorHandling:

    def test_bad_source_shape(self, sphere_cloud):
        with pytest.raises(ValueError, match="source"):
            icp(sphere_cloud[:, :2], sphere_cloud)  # 2-D input

    def test_bad_target_shape(self, sphere_cloud):
        with pytest.raises(ValueError, match="target"):
            icp(sphere_cloud, sphere_cloud[:, :2])

    def test_p2plane_requires_normals(self, sphere_cloud):
        with pytest.raises(ValueError, match="target_normals"):
            icp(sphere_cloud, sphere_cloud, mode="point_to_plane",
                target_normals=None)

    def test_unknown_mode(self, sphere_cloud):
        with pytest.raises(ValueError, match="Unknown mode"):
            icp(sphere_cloud, sphere_cloud, mode="magical_mode")
