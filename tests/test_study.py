"""Small invariant tests using invented inputs and the aggregate reference grid."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from forklift.classifier import recipe
from forklift.detectors import detection_record
from forklift.diagnostics import nested_change
from forklift.independent import direct_bootstrap, interval, manual, mask_decisions
from forklift.paired import check_complete, effects, load_inputs, macro, run
from forklift.plans import group_index, indices, multiplicities, weights
from forklift.screen import iou, select
from forklift.study import (ALPHA, MASKS, MODELS, REGIONS, REUSED, RUNS, SEEDS, SETS, SIZES,
                            TABLES, binary, read, validate_groups)
from forklift.validation import best_expansion, is_better
from forklift.views import FILL, bounds, construct


class Screening(unittest.TestCase):
    def test_confidence_precedes_ground_truth(self):
        gt = dict(x1=0, y1=0, x2=10, y2=10)
        distractor = dict(x1=9, y1=9, x2=15, y2=15, index=9, score=.7)
        chosen, _, _ = select([dict(gt, index=3, score=.5), distractor], .3, 15, 15)
        self.assertEqual(chosen["index"], 9)
        self.assertLess(iou(chosen, gt), .5)
        self.assertEqual(iou(None, gt), 0.)
        self.assertEqual(iou(dict(gt, x2=5), gt), .5)

    def test_clip_before_coordinate_and_index_ties(self):
        box = dict(score=.3, x1=-2, y1=0, x2=11, y2=9)
        records = [dict(box, index=i) for i in (9, 1)]
        records += [dict(box, index=0, x1=1), dict(box, index=2, x2=0),
                    dict(box, index=4, score=.299), dict(box, index=3, y1=np.nan)]
        chosen, valid, rejected = select(records, .3, 10, 10)
        self.assertEqual((chosen["index"], chosen["x1"], chosen["x2"]), (1, 0, 10))
        self.assertEqual([r["index"] for r in valid], [1, 9, 0])
        self.assertEqual(len(rejected), 2)
        self.assertIsNone(select(records, .31, 10, 10)[0])

    def test_glip_and_omdet_clip_pixel_boxes(self):
        for name in ("glip_tiny", "omdet_turbo"):
            r = detection_record(name, "sample", "0" * 64, 10, 20, [[-1, 1, 12, 23]], [.7])
            self.assertEqual(r["detections"], [dict(index=0, score=.7, x1=0, y1=1, x2=10, y2=20)])

    def test_grounding_conversion_and_floor(self):
        r = detection_record("grounding_dino_b", "sample", "0" * 64, 100, 40,
                             [[.5, .5, .5, .5]] * 2, [.0009, .001], normalized_centers=True)
        self.assertEqual(r["detections"], [dict(index=1, x1=25, y1=10, x2=75, y2=30, score=.001)])
        with self.assertRaises(ValueError):
            detection_record("omdet_turbo", "sample", "0" * 64, 10, 10, [[0, 1, 2, 3]], [])


class Views(unittest.TestCase):
    def test_half_open_rounding_and_edges(self):
        self.assertEqual(bounds([.5, 1.5, 4.5, 5.5], "dd", 8, 8), [0, 2, 4, 6])
        self.assertEqual(bounds([.1, .1, 7.8, 7.8], "exp050", 8, 8), [0, 0, 8, 8])
        self.assertEqual(bounds([7.6, 7.6, 7.9, 7.9], "dd", 8, 8), [7, 7, 8, 8])
        self.assertEqual(bounds([4, 3, 8, 9], "exp050", 14, 12), [2, 0, 10, 12])
        with self.assertRaises(ValueError):
            bounds([4, 2, 4, 8], "dd", 8, 8)

    def test_masks_preserve_complementary_pixels(self):
        rgb = (19, 32, 61)
        image = Image.new("RGB", (30, 30), rgb)
        box = [5.7, 6.2, 14.4, 15.3]
        inside, outside = (construct(image, box, v) for v in MASKS)
        self.assertEqual(inside.size, construct(image, box, "exp050").size)
        self.assertEqual(inside.size, outside.size)
        pairs = list(zip(inside.get_flattened_data(), outside.get_flattened_data(), strict=True))
        self.assertTrue(all(set(pair) == {rgb, FILL} for pair in pairs))
        self.assertEqual(pairs.count((rgb, FILL)), 100)
        self.assertEqual(construct(image, box, "raw").tobytes(), image.tobytes())


class Selection(unittest.TestCase):
    def test_checkpoint_priorities(self):
        ref = dict(macro_f1=.8, balanced_accuracy=.7, loss=.9)
        self.assertTrue(is_better(ref, None, 1, None))
        self.assertTrue(is_better(dict(ref, macro_f1=.81, loss=1.), ref, 6, 5))
        self.assertFalse(is_better(dict(ref, macro_f1=.79, balanced_accuracy=.9), ref, 4, 5))
        self.assertTrue(is_better(dict(ref, balanced_accuracy=.72, loss=1.), ref, 6, 5))
        self.assertTrue(is_better(dict(ref, loss=.8), ref, 6, 5))
        self.assertTrue(is_better(ref, ref, 4, 5))
        self.assertFalse(is_better(ref, ref, 6, 5))

    def test_alpha_and_control_resolution(self):
        self.assertEqual(best_expansion({55: .9, 50: .9, 45: .8}), 50)
        self.assertEqual(ALPHA, .5)
        with self.assertRaises(ValueError):
            recipe(SimpleNamespace(view=MASKS[1], size=448))

    def test_group_leakage_and_labels(self):
        rows = [dict(image_id="a", group="one", label="0", split="train"),
                dict(image_id="b", group="two", label="1", split="val")]
        totals = {"train": (1, 0, 1), "val": (1, 1, 1)}
        validate_groups(rows, totals)
        for edit in (dict(group="one"), dict(image_id="a"), dict(label="empty")):
            with self.assertRaises(ValueError):
                validate_groups([rows[0], dict(rows[1], **edit)], totals)
        with self.assertRaises(ValueError):
            binary("-1")


class Panel(unittest.TestCase):
    def test_frozen_grid(self):
        expected = set(itertools.product(MODELS, SEEDS, SIZES, REGIONS))
        self.assertEqual(len(expected), 150)
        self.assertEqual(set(RUNS), expected)
        self.assertEqual(len(REUSED), 90)
        self.assertEqual(expected - REUSED, set(itertools.product(
            set(MODELS) - {"resnet50"}, SEEDS, [448], REGIONS)))
        rows = read(TABLES / "runs.csv")
        self.assertEqual(len(rows), 300)
        for split in ("A_test", "B416"):
            self.assertEqual({run(r) for r in rows if r["split"] == split}, expected)

    def test_no_missing_cell_or_cohort(self):
        panel = {s: np.zeros((n, 150)) for s, (n, _, _) in SETS.items()}
        check_complete(panel)
        with self.assertRaises(ValueError):
            check_complete({"A_test": panel["A_test"]})
        panel["B416"][-1, -1] = np.nan
        with self.assertRaises(ValueError):
            check_complete(panel)

    def test_prediction_join_and_zero_margin(self):
        manifest = [dict(split=s, image_id=s, cluster_id=s, label="1") for s in SETS]
        rows = [dict(split=s, image_id=s, architecture=m, seed=t, resolution=n, region=v,
                     label="1", logit_loaded="0", logit_empty="0", prediction="0")
                for s in SETS for m, t, n, v in reversed(RUNS)]
        with patch.dict(SETS, {s: (1, 1, 1) for s in SETS}):
            def load(data):
                with patch("forklift.paired.read", side_effect=[manifest, data]):
                    return load_inputs(None, None)
            _, scores = load(rows)
            self.assertFalse(scores["B416"].any())
            for edit in (dict(prediction="1"), dict(label="0"), dict(logit_empty="nan")):
                with self.assertRaises(ValueError):
                    load([dict(rows[0], **edit), *rows[1:]])
            with self.assertRaises(ValueError):
                load([*rows, rows[0]])

    def test_mask_grid_and_duplicates(self):
        truth = {"sample": {"x": (1, "g")}}
        rows = [dict(split="sample", image_id="x", architecture=m, seed=s, region=v,
                     resolution="224", prediction="1", label="1")
                for m, s, v in itertools.product(MODELS, SEEDS, MASKS)]
        self.assertEqual(len(mask_decisions(rows, truth)), 50)
        for data in [rows[1:], [*rows, rows[0]]]:
            with self.assertRaises(ValueError):
                mask_decisions(data, truth)

    def test_signed_changes_and_rank_ties(self):
        scores = np.tile([80, 70, 87, 90, 72, 89], 25)
        np.testing.assert_array_equal(effects(scores)[0, 0, 0, 6:], [17, 17, 7, -1, 10, 2, 2, -8])
        result = manual(np.array([0, 1]), np.array([0, 0]), np.zeros(2))
        self.assertEqual(result["auroc"], .5)
        self.assertAlmostEqual(result["macro_f1_pct"], 100 / 3)


class Pairing(unittest.TestCase):
    def test_repeated_groups_and_order(self):
        rows = {"b": (1, "two"), "a": (0, "one"), "c": (1, "two")}
        plan = {"x_ids": ["a", "b", "c"], "x_cluster": np.array([[0, 2, 2], [1, 1, 1]])}
        np.testing.assert_array_equal(weights(plan, "x", "cluster", rows, 2), [[2, 0, 2], [1, 1, 1]])
        for bad in ([[1, 2, 0]], [[0, 1, 1]], [[1, -1, -1]]):
            plan["x_cluster"] = np.array(bad)
            with self.assertRaises(ValueError):
                weights(plan, "x", "cluster", rows, 1)

    def test_direct_indices_agree_with_multiplicities(self):
        groups, n = group_index(["b", "a", "b", "a"])
        draw = indices(n, 19)
        np.testing.assert_array_equal(draw, indices(n, 19))
        w = multiplicities(draw)[:, groups]
        y = np.array([0, 0, 1, 1])
        p = np.array([[0, 1], [1, 0], [1, 1], [0, 1]])
        direct = direct_bootstrap(dict(group=groups, cluster=draw), "cluster", y, p)
        np.testing.assert_allclose(direct, macro(y.astype(bool), p, w))
        for j in range(2):
            np.testing.assert_allclose(interval(direct[:, j]), np.quantile(direct[:, j], [.025, .975]))

    def test_sensitivity_restricts_each_draw_in_place(self):
        y = np.array([0, 1, 0, 1])
        p = np.broadcast_to(y[:, None, None], (4, 25, 3)).copy()
        p[3, :, 1] = 0
        change = nested_change(y, p, np.array([True, True, True, False]),
                               np.array([[2, 2, 0, 0], [1, 1, 0, 2]]))
        self.assertLess(change[0], 0.)
        self.assertEqual(change[1], 0.)
        self.assertLess(change[2], change[0])


if __name__ == "__main__":
    unittest.main()
