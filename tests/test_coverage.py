"""Independent tests for coverage weights, paired differences and aggregate metadata."""

import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from forklift.coverage import (PLANS, REFERENCE, TABLES, class_rates, cluster_weights,
                               comparisons, estimate, image_weights, mean_f1, verify_rows)
from forklift.plans import indices, multiplicities
from forklift.study import read


class Coverage(unittest.TestCase):
    def test_streams(self):
        expected = {
            "A115": "a5b2c30843479cae3628c1558117fd4a7f674182bff4cb9dbe8f842f016f1992",
            "B376": "e1ba0f9c4d4ce53ba439155cbc6c85ce489fc61f296c1aee18f5ce22c5778e99",
            "B369": "615d87716266feef9b6f0c3397a2c6b5bda0a154bbf98444b3692817629dca9c",
            "B376_eligible": "a47bd06404c2429423ae3fff5758553d6c56cbce217e0aa04285687e810e3411",
            "B369_eligible": "8c8ae72dc87b59d1a3831cc1bd71f4b7da0800d262adddba123e344409419de1",
        }
        for plan, (n, seed) in PLANS.items():
            counts = multiplicities(indices(n, seed)).astype("<u2")
            self.assertEqual(hashlib.sha256(counts.tobytes()).hexdigest(), expected[plan])

    def test_mixed_and_empty_events(self):
        groups = np.array(["m", "m", "m", "n", "p"])
        take = np.array([True, True, False, False, True])
        with patch("forklift.coverage.indices", return_value=np.array([[0, 0, 1], [1, 2, 2]])):
            w, unit = cluster_weights(groups, take, 3, 42)
        np.testing.assert_array_equal(unit, [0, 0, 2])
        np.testing.assert_array_equal(w, [[2, 2, 0], [0, 0, 2]])
        with patch("forklift.coverage.indices", return_value=np.array([[0, 1]])):
            filtered, _ = cluster_weights(groups, take, 2, 42, True)
        np.testing.assert_array_equal(filtered, [[1, 1, 1]])

    def test_shared_draws_and_class_weights(self):
        group = np.array(list("CCCCTTTT"))
        y = np.array([1, 1, 0, 0] * 2)
        pred = np.random.default_rng(71).integers(2, size=(8, 25, 2, 2))
        weights = np.array([[2, 0, 2, 1, 2, 0, 1, 1], [0, 1, 1, 2, 1, 2, 2, 0]], float)
        with patch("forklift.coverage.DRAWS", len(weights)):
            rows = estimate("A115", y, group, pred, weights, np.arange(8))
        self.assertEqual(len(rows), 96)

        def contrast(w, j, target):
            gains = []
            for tag in "CT":
                ix = np.repeat(np.arange(len(y)), (w * (group == tag)).astype(int))
                truth = y[ix]
                value = []
                for k in (0, 1):
                    scores = []
                    for fit in range(25):
                        predicted = pred[ix, fit, j, k]
                        counts = np.zeros((2, 2))
                        np.add.at(counts, (truth, predicted), 1)
                        if target != "natural":
                            counts /= counts.sum(axis=1, keepdims=True)
                        scores.append(np.mean(200 * counts.diagonal() /
                                              (counts.sum(0) + counts.sum(1))))
                    value.append(np.mean(scores))
                gains.append(value[1] - value[0])
            return gains[1] - gains[0]

        for r in rows:
            if r["stat"] != "J":
                continue
            js = [contrast(w, 1, r["target"]) - contrast(w, 0, r["target"])
                  for w in np.vstack([np.ones(len(y)), weights])]
            np.testing.assert_allclose([r["point"], r["low95"], r["high95"]],
                                       [js[0], *np.quantile(js[1:], [.025, .975])], atol=1e-10)

    def test_missing_class_fails(self):
        with self.assertRaises(ValueError):
            class_rates(np.array([0, 1]), np.zeros((2, 25, 2, 2)), np.array([[1., 0.]]), 1)

    def test_class_mixture_and_correctness(self):
        y = np.array([1, 0, 0, 0])
        pred = np.ones((4, 25, 2, 2), dtype=int)
        pred[:, :, :, 1] = y[:, None, None]
        pos, a = class_rates(y, pred, np.ones((1, 4)), 1)
        neg, b = class_rates(y, pred, np.ones((1, 4)), 0)
        np.testing.assert_allclose(b[0, 0, 0], [0, 1, 1, 0])
        np.testing.assert_allclose(mean_f1(a, b, pos / (pos + neg))[0, 0], [20, 100])
        np.testing.assert_allclose(mean_f1(a, b, .5)[0, 0], [100/3, 100])

    def test_image_draws(self):
        groups = np.array(list("TCCTTC"))
        weights, _ = image_weights(groups, "A_test")
        for tag in "CT":
            np.testing.assert_array_equal(weights[:, groups == tag].sum(1), 3)
        self.assertFalse(np.array_equal(weights[:, groups == "C"], weights[:, groups == "T"]))

    def test_archive_comparators(self):
        rows = []
        for name in TABLES[:-1]:
            part = read(REFERENCE / (name + ".csv"))
            for r in part:
                for k in ("low95", "high95", "width", "point", "loaded_target"):
                    if r[k]:
                        r[k] = float(r[k])
            verify_rows(name, part)
            rows.extend(part)
        derived = list(comparisons(rows))
        self.assertEqual(len(derived), 63)
        verify_rows("sensitivity", derived)
        derived[0]["low95"] += .01
        with self.assertRaises(ValueError):
            verify_rows("sensitivity", derived)


if __name__ == "__main__":
    unittest.main()
