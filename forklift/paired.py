"""Compute paired scores, seed sensitivity and percentile intervals."""

import csv
import math
from contextlib import nullcontext

import numpy as np

from .plans import make_weights, paired_plans
from .study import MODELS, REUSED, RUNS, SEEDS, SETS, TABLES, binary, check, read, sha

INDEX = {run: i for i, run in enumerate(RUNS)}
STATS = ("Raw224", "DD224", "Exp224", "Raw448", "DD448", "Exp448",
         "Exp224-DD224", "Exp448-DD448", "Exp224-Raw224", "Exp448-Raw448",
         "Raw448-Raw224", "DD448-DD224", "Exp448-Exp224", "change_in_Exp_minus_Raw")
SCOPES = {m: [i] for i, m in enumerate(MODELS)}
SCOPES.update(fixed_five=list(range(5)), extension_four=[0, 2, 3, 4])


def run(row):
    return row["architecture"], int(row["seed"]), int(row["resolution"]), row["region"]


def load_inputs(manifest, predictions):
    truth = {s: {} for s in SETS}
    for r in read(manifest, ("split", "image_id", "cluster_id", "label")):
        cohort, image, group = r["split"], r["image_id"], r["cluster_id"]
        check(cohort in truth and image and group and image not in truth[cohort],
              "Invalid or duplicate manifest record")
        truth[cohort][image] = (binary(r["label"]), group)
    check(not set(truth["A_test"]).intersection(truth["B416"]), "Shared image ID across test sets")
    lookup = {}
    margins = {}
    for s, rows in truth.items():
        observed = len(rows), sum(y for y, _ in rows.values()), len({g for _, g in rows.values()})
        check(SETS[s] == observed, f"Unexpected cohort totals for {s}")
        lookup[s] = {image: j for j, image in enumerate(rows)}
        margins[s] = np.full((len(rows), len(RUNS)), np.nan)
    fields = ("split", "image_id", "architecture", "seed", "resolution", "region",
              "logit_empty", "logit_loaded")
    for r in read(predictions, fields):
        s, image = r["split"], r["image_id"]
        check(s in lookup and image in lookup[s], "Unknown prediction case")
        check(run(r) in INDEX, "Unknown model, seed, size or region")
        j, k = lookup[s][image], INDEX[run(r)]
        margin = float(r["logit_loaded"]) - float(r["logit_empty"])
        check(math.isfinite(margin) and np.isnan(margins[s][j, k]), "Invalid or duplicate prediction")
        if "label" in r:
            check(binary(r["label"]) == truth[s][image][0], "Ground-truth mismatch")
        if "prediction" in r:
            check(binary(r["prediction"]) == int(margin > 0), "Decision rule mismatch")
        margins[s][j, k] = margin
    check_complete(margins)
    return truth, margins


def check_complete(margins):
    check(set(margins) == set(SETS), "Both test cohorts are required")
    for split, values in margins.items():
        check(values.shape == (SETS[split][0], len(RUNS)) and np.isfinite(values).all(),
              f"Incomplete 150-run panel for {split}")


def macro(y, pred, w):
    """Rows of w are shared by every model, seed, region and resolution."""
    tp = w[:, y] @ pred[y]
    fp = w[:, ~y] @ pred[~y]
    positives = w[:, y].sum(axis=1, keepdims=True)
    negatives = w[:, ~y].sum(axis=1, keepdims=True)
    check(np.all(positives > 0) and np.all(negatives > 0), "Check a draw missing a class")
    tn = negatives - fp
    errors = fp + positives - tp
    return 100 * (tp / (2 * tp + errors) + tn / (2 * tn + errors))


def effects(scores):
    # Run order is model, seed, resolution, then view.
    x = scores.reshape(-1, len(MODELS), len(SEEDS), 6)
    a, b, c, d, e, f = np.moveaxis(x, -1, 0)
    delta = np.stack([c - b, f - e, c - a, f - d, d - a, e - b, f - c, (f - d) - (c - a)], axis=-1)
    return np.concatenate((x, delta), axis=-1)


def summarize(split, rows, scores, matrices, outputs):
    from sklearn.metrics import roc_auc_score

    y = np.array([label for label, _ in rows.values()], dtype=bool)
    pred = (scores > 0).astype(float)
    f1 = macro(y, pred, np.ones((1, len(y))))
    metrics = np.column_stack([f1[0], 100 * pred[y].mean(0), 100 * (1 - pred[~y].mean(0)),
                               [roc_auc_score(y, margin) for margin in scores.T]])
    for key, result in zip(RUNS, metrics, strict=True):
        outputs["runs"].append((split, *key, *result))
    # A full panel average gives equal weight to each of the five fixed models.
    per_seed = effects(f1)[0]
    cubes = {name: effects(macro(y, pred, matrices[name]))
             for name in ("image", "cluster")}
    for name, idx in SCOPES.items():
        point = per_seed[idx].mean(axis=0)
        means = metrics.reshape(5, 5, 6, 4)[idx].mean(axis=(0, 1))
        for condition, result in zip(STATS[:6], means, strict=True):
            outputs["metrics"].append((split, name, condition, *result))
        for j, metric in enumerate(STATS):
            values = point[:, j]
            loo = (values.sum() - values) / (len(SEEDS) - 1)
            outputs["seeds"].append((split, name, metric, *values, np.std(values, ddof=1),
                                     np.median(values), sum(values > 0), loo.min(), loo.max()))
        for kind, cube in cubes.items():
            draws = cube[:, idx].mean(axis=2).mean(axis=1)
            limits = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
            for j, metric in enumerate(STATS):
                unit = "percent" if j < 6 else "pp"
                outputs["intervals"].append((split, name, kind, metric, unit,
                                             point[:, j].mean(), limits[0, j], limits[1, j]))


def analyze(folder, output, draws=None):
    """Create four aggregate tables from a complete externally supplied panel."""
    truth, scores = load_inputs(folder / "manifest.csv", folder / "predictions.csv")
    names = "macro_f1_pct loaded_recall_pct empty_recall_pct auroc"
    headers = {
        "runs": "split architecture seed resolution region " + names,
        "metrics": "split scope condition " + names,
        "intervals": "split scope draw_unit quantity unit estimate low95 high95",
        "seeds": "split scope quantity " + " ".join(f"seed_{s}" for s in SEEDS)
                 + " sd median positive_count loo_min loo_max",
    }
    outputs = {k: [] for k in headers}
    plans = {}
    with np.load(draws, allow_pickle=False) if draws is not None else nullcontext() as supplied:
        for split, rows in truth.items():
            plans[split] = paired_plans(split, rows)
            matrices = make_weights(split, rows, plans[split], supplied)
            summarize(split, rows, scores[split], matrices, outputs)
            del matrices
    for file, header in headers.items():
        with (output / (file + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(outputs[file])
    print("Computed 300 cohort scores and 392 paired interval rows.")
    return truth, scores, plans


def compare_tables(output):
    """Compare every field. Allow tiny roundoff differences across numeric builds."""
    rows = read(output / "runs.csv")
    keys = {(r["split"], run(r)) for r in rows}
    expected = {(s, k) for s in SETS for k in RUNS}
    check(keys == expected and len(rows) == len(expected), "Missing or repeated score")
    check(sum(k in REUSED for _, k in keys) == 180, "Historical fit grid mismatch")
    exact = {}
    for name in ("runs.csv", "metrics.csv", "seeds.csv", "intervals.csv"):
        source, target = TABLES / name, output / name
        exact[name] = sha(target) == sha(source)
        for actual, expected in zip(read(target), read(source), strict=True):
            check(actual.keys() == expected.keys(), f"Different columns in {name}")
            for key, value in expected.items():
                if actual[key] != value:
                    check(key not in {"split", "scope", "architecture", "seed", "condition",
                                      "resolution", "region", "draw_unit", "quantity", "unit"}
                          and math.isclose(float(value), float(actual[key]), rel_tol=0, abs_tol=1e-9),
                          f"Frozen result mismatch in {name}, column {key}")
    return exact
