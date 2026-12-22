"""Crossed evaluation on synthetic inputs, with no model runtime or study images."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from forklift.__main__ import parser
from forklift.classifier import check_selection, crossed_export, decision, evaluation_view, recipe
from forklift.crossed import (FITS, GRID, INDEX, SHAPE, directions, effects, interval,
                              metrics, other_draws, require_grid, scope_mean, transitions)
from forklift.study import MASKS, read, sha


class Binding(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="resnet50", seed=1009, size=224, view="dd",
                                    test_view="exp050")

    def test_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "sample"
            f.write_bytes(b"fixture")
            self.args.weights = f
            spec = dict(**recipe(self.args), selected_epoch=3, sha256=sha(f))
            check_selection(self.args, spec)
            for key, value in (("view", "exp050"), ("seed", 4099), ("resolution", 448),
                               ("architecture", "densenet121"), ("selected_epoch", 0), ("sha256", "x")):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check_selection(self.args, dict(spec, **{key: value}))
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_selection(self.args, spec)

    def test_cli_default_and_override(self):
        cmd = ("infer --view dd --output out --cases t --images root --selection a "
               "--seed 1009 --weights b --model resnet50 --size 224").split()
        legacy = parser().parse_args(cmd)
        cross = parser().parse_args(cmd + ["--test-view", "exp050"])
        self.assertEqual(evaluation_view(legacy), "dd")
        self.assertEqual(recipe(legacy), recipe(cross))
        self.assertEqual(evaluation_view(cross), "exp050")
        cross.view = MASKS[0]
        with self.assertRaises(ValueError):
            evaluation_view(cross)

    def test_case_join_and_input_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            img = root / "case.png"
            Image.new("RGB", (40, 32)).save(img)
            self.args.weights = root / "fixture"
            self.args.weights.write_bytes(b"sample")
            rows = [dict(image_id="a", group="S2", box=[8, 6, 31, 29], source=img),
                    dict(image_id="b", group="S1", box=[9, 8, 18, 15], source=img)]
            preds = [dict(image_id=i, region="DD") for i in ("b", "a")]
            crossed_export(self.args, rows, preds, root)
            self.assertEqual([p["cluster_id"] for p in preds], ["S1", "S2"])
            self.assertEqual([p["identical"] for p in preds], [False, True])
            record, = read(root / "checkpoints.csv")
            for p in preds:
                self.assertNotIn("region", p)
                self.assertEqual(p["checkpoint_id"], record["checkpoint_id"])
                self.assertEqual((p["train_view"], p["test_view"]), ("dd", "exp050"))
            self.assertEqual(record["sha256"], sha(self.args.weights))

    def test_tie_is_empty(self):
        self.assertEqual([decision(2, x) for x in (1., 2., 2.00000001)], [0, 0, 1])


class Analysis(unittest.TestCase):
    def test_complete_keys(self):
        self.assertEqual((len(FITS), len(GRID), len(INDEX)), (150, 450, 450))
        require_grid(GRID[::-1], GRID)
        for keys in (GRID[:-1], GRID[:-1] + GRID[:1], GRID + GRID[:1]):
            with self.assertRaises(ValueError):
                require_grid(keys, GRID)

    def test_matrix_orientation(self):
        idx = INDEX["resnet50", 2027, 448, "dd", "exp050"]
        self.assertEqual(np.unravel_index(idx, SHAPE), (1, 1, 1, 1, 2))
        a = np.array([[10, 20, 30], [32, 42, 58], [64, 70, 89]])
        np.testing.assert_array_equal(effects(a), [16, 31, 19, 28, 54, 25, 20, 47, 79, 3])

    def test_shared_draws_and_paths(self):
        x = np.zeros((4, 5, 5, 3, 3))
        x[..., 1, 2] = np.arange(4)[:, None, None]
        x[..., 1, 1] = x[..., 1, 2] + 2
        x[..., 2, 2] = x[..., 1, 2] + 9
        d = effects(x)
        np.testing.assert_array_equal(d[..., 0] + d[..., 1], d[..., 7])
        np.testing.assert_array_equal(d[..., 2] + d[..., 3], d[..., 7])
        np.testing.assert_allclose(interval(scope_mean(d, "fixed_five")[:, 0]), [-2, -2])
        self.assertEqual(directions(np.array([0, 1, 2, -1])), dict(tied=1, positive=2, negative=1))

    def test_repeated_pairs_and_margin_ties(self):
        y = np.array([False, True, True, False, True])
        m = np.array([[1., 0.], [1., -2.], [0., 0.], [-3., 4.], [3., 4.]])
        w = np.array([[2, 1, 2, 0, 1], [0, 3, 1, 4, 0]])
        draws = other_draws(y, m, w)
        for j, weights in enumerate(w):
            ids = np.arange(len(y)).repeat(weights)
            np.testing.assert_allclose(draws[j], metrics(y[ids], m[ids])[:, 1:])

    def test_decision_counts_and_image_counts(self):
        x = np.zeros((2, 5, 5, 3, 3), int)
        x[0, :, :, 1, 1] = 1
        x[1, :, :, 1, 2] = 1
        rows = list(transitions("A_test", 224, np.array([0, 1]), x))
        panel = [r for r in rows if r["scope"] == "fixed_five"]
        self.assertEqual([r["flips"] for r in panel], [25, 0, 25, 0])
        self.assertEqual([r["affected_images"] for r in panel], [1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
