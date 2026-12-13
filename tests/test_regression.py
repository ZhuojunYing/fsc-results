"""Compare the relocated implementation with arrays from the original snapshot."""

import ast
from pathlib import Path
import unittest

import numpy as np

from tests.reference_case import collect


ROOT = Path(__file__).resolve().parents[1]


class RegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = collect()

    def test_every_saved_array(self):
        largest = {}
        with np.load(ROOT / "tests/fixtures/synthetic_baseline.npz", allow_pickle=False) as baseline:
            self.assertEqual(set(baseline.files), set(self.current))
            for name in baseline.files:
                with self.subTest(array=name):
                    expected, result = baseline[name], self.current[name]
                    self.assertEqual(expected.dtype, result.dtype)
                    self.assertEqual(expected.shape, result.shape)
                    if expected.dtype.kind not in "fc":
                        np.testing.assert_array_equal(result, expected)
                        continue
                    is_gradient = "grad_" in name or name.startswith("pooled_")
                    kind = "gradient and pooled step" if is_gradient else "other floating-point"
                    np.testing.assert_allclose(result, expected, atol=1e-10,
                                               rtol=1e-8 if is_gradient else 0, equal_nan=True)
                    finite = np.isfinite(expected) & np.isfinite(result)
                    error = float(np.max(np.abs(result[finite] - expected[finite]), initial=0))
                    largest[kind] = max(largest.get(kind, 0), error)
        print(f"Compared {len(self.current)} baseline arrays. Max absolute differences: {largest}")

    def test_resume_preserves_joint_trajectory(self):
        for key, value in self.current.items():
            if key.startswith("joint_"):
                np.testing.assert_array_equal(value, self.current[key.replace("joint_", "resumed_", 1)])

    def test_task_and_independent_forward_agree(self):
        z = self.current
        self.assertEqual(z["task_worlds"].shape, (512, 3))
        self.assertEqual(float(z["task_normalization"]), 2.34375)
        np.testing.assert_array_equal(z["task_first"][0, 3:], 0)
        np.testing.assert_array_equal(z["task_deadline"][:, :3], 0)
        for key in ("reward", "observations", "utility", "stop_time_distribution"):
            np.testing.assert_allclose(z["forward_"+key], z["independent_"+key], atol=1e-10, rtol=0)
        np.testing.assert_allclose(z["forward_utility"],
                                   z["forward_reward"] - .01 * z["forward_observations"], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(z["forward_stop_time_distribution"][:, 0], 0)
        np.testing.assert_allclose(z["forward_stop_time_distribution"].sum(-1), 1, atol=1e-10, rtol=0)


class LayoutTest(unittest.TestCase):
    def test_package_dependencies_are_one_way(self):
        banned = {
            "model": {"memory_only", "sampling_only"},
            "memory_only": {"sampling_only"},
            "sampling_only": {"memory_only"},
        }
        for package, forbidden in banned.items():
            for path in (ROOT / package).rglob("*.py"):
                with self.subTest(path=path.relative_to(ROOT)):
                    for node in ast.walk(ast.parse(path.read_text())):
                        if isinstance(node, ast.Import):
                            names = [alias.name for alias in node.names]
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            names = [node.module]
                        else:
                            continue
                        self.assertFalse({name.split(".")[0] for name in names} & forbidden)
