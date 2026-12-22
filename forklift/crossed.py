"""Evaluate the three inference views of each selected classifier on paired cases."""

import csv
import gzip
import itertools
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from .paired import macro
from .plans import make_weights, paired_plans
from .study import (DRAWS, MODELS, SEEDS, SETS, SIZES, TABLES, VIEWS, check,
                    keyed, read, write)

FITS = tuple(itertools.product(MODELS, SEEDS, SIZES, VIEWS))
GRID = tuple((*fit, view) for fit in FITS for view in VIEWS)
INDEX = {key: j for j, key in enumerate(GRID)}
SHAPE = (len(MODELS), len(SEEDS), len(SIZES), len(VIEWS), len(VIEWS))
METRICS = ("macro_f1_pct", "loaded_recall_pct", "empty_recall_pct", "auroc")
CONTRASTS = ("DE-DD", "EE-DE", "EE-ED", "ED-DD", "ER-RR", "EE-ER", "RE-RR",
             "EE-DD", "EE-RR", "interaction")
SCOPES = (*MODELS, "fixed_five")
FILES = ("runs", "matrices", "contrasts", "subsets", "transitions", "posthoc")
REFERENCE = TABLES.parent / "crossed"


def fit(row):
    return row["architecture"], int(row["seed"]), int(row["resolution"]), row["train_view"]


def require_grid(keys, expected):
    check(len(keys) == len(set(keys)) and set(keys) == set(expected), "Duplicate or missing keys")


def load(folder):
    """Join on checkpoint and case IDs, irrespective of CSV row order."""
    panel = read(folder / "checkpoints.csv")
    require_grid([fit(r) for r in panel], FITS)
    keyed(panel, "checkpoint_id")
    keyed(panel, "sha256")
    ids = {fit(r): r["checkpoint_id"] for r in panel}
    cases = {s: {} for s in SETS}
    records = {s: {} for s in SETS}
    with gzip.open(folder / "predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            s, i = r["split"], r["image_id"]
            y, group = int(r["label"]), r["cluster_id"]
            k = fit(r)
            j = INDEX[k + (r["test_view"],)]
            check(ids[k] == r["checkpoint_id"] and y in (0, 1) and i and group
                  and r["identical"] in ("True", "False"), "Invalid fit or case")
            case = (y, group, r["identical"] == "True")
            check(cases[s].setdefault(i, case) == case, "Case changed between fits")
            e, l = float(r["logit_empty"]), float(r["logit_loaded"])
            check(math.isfinite(l - e) and int(r["prediction"]) == int(l > e), "Decision or logit")
            if i not in records[s]:
                records[s][i] = np.full((len(GRID), 2), np.nan)
            check(np.isnan(records[s][i][j, 0]), "Duplicate prediction")
            records[s][i][j] = e, l

    data = {}
    for s, d in cases.items():
        order = sorted(d)
        truth = {i: d[i][:2] for i in order}
        y = np.array([d[i][0] for i in order], bool)
        same = np.array([d[i][2] for i in order], bool)
        check((len(d), sum(y), len({g for _, g in truth.values()})) == SETS[s], "Wrong population")
        check(sum(same) == {"A_test": 58, "B416": 174}[s], "Wrong identical subset")
        arr = np.stack([records[s][i] for i in order])
        check(np.isfinite(arr).all(), "Missing prediction")
        pairs = arr[same].reshape(-1, len(FITS), 3, 2)
        raw, exp = pairs[:, :, 0], pairs[:, :, 2]
        check(np.allclose(raw, exp, rtol=1e-5, atol=1e-5)
              and np.array_equal(raw.argmax(-1), exp.argmax(-1)), "Equal inputs disagree")
        data[s] = truth, y, same, arr[:, :, 1] - arr[:, :, 0]
    return data


def effects(x):
    """Rows index training and columns index inference in Raw, DD, Exp order."""
    rr, re = x[..., 0, 0], x[..., 0, 2]
    dd, de = x[..., 1, 1], x[..., 1, 2]
    er, ed, ee = x[..., 2, 0], x[..., 2, 1], x[..., 2, 2]
    return np.stack((de-dd, ee-de, ee-ed, ed-dd, er-rr, ee-er, re-rr, ee-dd, ee-rr,
                     (ee-ed)-(de-dd)), axis=-1)


def directions(x):
    return dict(positive=int(np.sum(x > 0)), tied=int(np.sum(x == 0)), negative=int(np.sum(x < 0)))


def interval(x):
    return np.quantile(x, [.025, .975], axis=0, method="linear")


def metrics(y, margin):
    pred = (margin > 0).astype(float)
    return np.stack((macro(y, pred, np.ones((1, len(y))))[0], 100 * pred[y].mean(0),
                     100 * (1 - pred[~y]).mean(0),
                     [roc_auc_score(y, v) for v in margin.T]), axis=-1)


def other_draws(y, margin, w):
    """Use the same group multiplicities for class recall and pairwise concordance."""
    pos, neg = w[:, y], w[:, ~y]
    n1, n0 = pos.sum(1, keepdims=True), neg.sum(1, keepdims=True)
    pred = margin > 0
    loaded = 100 * (pos @ pred[y]) / n1
    empty = 100 * (neg @ (~pred[~y])) / n0
    # A tied positive-negative pair contributes half its multiplicity product.
    a, b = margin[y, None, :], margin[None, ~y, :]
    concordance = ((a > b) + .5 * (a == b)).reshape(-1, margin.shape[1])
    auc = np.empty_like(loaded)
    for j in range(0, len(w), 256):
        part = slice(j, j + 256)
        mult = pos[part, :, None] * neg[part, None, :]
        auc[part] = (mult.reshape(len(mult), -1) @ concordance) / (n1[part] * n0[part])
    return np.stack((loaded, empty, auc), axis=-1)


def transitions(split, n, y, choices):
    """Changes for classifiers trained on DD. Keep image counts separate from decisions."""
    before, after = choices[..., 1, 1], choices[..., 1, 2]
    for label, name in enumerate(("empty", "loaded")):
        eligible = (y == label)[:, None, None]
        fixed = eligible & (before != label) & (after == label)
        broken = eligible & (before == label) & (after != label)
        for scope in SCOPES:
            sel = slice(None) if scope == "fixed_five" else [MODELS.index(scope)]
            for direction, changes in (("corrected", fixed), ("introduced", broken)):
                z = changes[:, sel].reshape(len(y), -1)
                yield dict(split=split, resolution=n, scope=scope, true_class=name,
                           direction=direction, opportunities=int(eligible.sum() * z.shape[1]),
                           flips=int(z.sum()), affected_images=int(z.any(axis=1).sum()))


def scope_mean(x, scope):
    # Axes are draw, architecture, seed, then one or more quantities.
    by_arch = x.mean(axis=2)
    return by_arch.mean(axis=1) if scope == "fixed_five" else by_arch[:, MODELS.index(scope)]


def subsets(split, y, same, margin):
    for flag, name in ((True, "identical"), (False, "nonidentical")):
        take = same == flag
        for res, n in enumerate(SIZES):
            m = margin[take].reshape(sum(take), *SHAPE)[:, :, :, res]
            cells = ((0, 0), (0, 2), (2, 0), (2, 2))
            raw_exp = np.stack([m[..., a, b] for a, b in cells], axis=-1)
            stats = metrics(y[take], raw_exp.reshape(sum(take), -1)).reshape(1, *SHAPE[:2], 4, 4)
            for scope in SCOPES:
                vals = scope_mean(stats, scope)[0]
                row = dict(split=split, resolution=n, subset=name, scope=scope, n=int(take.sum()),
                           loaded=int(y[take].sum()), empty=int((~y[take]).sum()))
                for cell, vec in zip(("RR", "RE", "ER", "EE"), vals):
                    row.update({cell + "_" + k: v for k, v in zip(METRICS, vec)})
                for key, j in (("ER-RR", 2), ("RE-RR", 1), ("EE-RR", 3)):
                    row[key] = vals[j, 0] - vals[0, 0]
                if flag:
                    check(abs(row["RE-RR"]) < 1e-9 and abs(row["EE-RR"] - row["ER-RR"]) < 1e-9,
                          "Inconsistent same-input F1")
                yield row


def contrast_row(base, name, values, pairs, tier):
    low, high = interval(values[1:])
    return dict(**base, tier=tier, contrast=name, estimate_pp=values[0],
                low95=low, high95=high, **directions(pairs))


def summarize(tables, split, y, same, margin, w):
    scores = metrics(y, margin)
    for k, vec in zip(GRID, scores, strict=True):
        model, seed, n, train, test = k
        tables["runs"].append(dict(split=split, architecture=model, seed=seed, resolution=n,
                                   train_view=train, test_view=test, **dict(zip(METRICS, vec))))
    points = scores.reshape(1, *SHAPE, len(METRICS))
    pred = (margin > 0).astype(float)
    boot = macro(y, pred, w).reshape(DRAWS, *SHAPE)
    other = other_draws(y, margin, w).reshape(DRAWS, *SHAPE, 3)
    all_f1 = np.concatenate((points[..., 0], boot))
    delta = effects(all_f1)
    raw_switch = all_f1[..., 0, 2] - all_f1[..., 0, 1]
    for j, k in ((0, 1), (2, 3)):
        check(np.max(abs(delta[..., j] + delta[..., k] - delta[..., 7])) <= 1e-9,
              "A path does not recover Exp minus DD")
    for scope in SCOPES:
        summary = scope_mean(points, scope)[0]
        low, high = interval(scope_mean(boot, scope))
        other_lo, other_hi = interval(scope_mean(other, scope))
        d = scope_mean(delta, scope)
        raw = scope_mean(raw_switch, scope)
        sel = slice(None) if scope == "fixed_five" else [MODELS.index(scope)]
        for res, n in enumerate(SIZES):
            base = dict(split=split, resolution=n, scope=scope)
            for i, j in itertools.product(range(3), repeat=2):
                extra = {k + "_" + lim: x for lim, z in (("low95", other_lo), ("high95", other_hi))
                         for k, x in zip(METRICS[1:], z[res, i, j])}
                tables["matrices"].append(dict(**base, train_view=VIEWS[i], test_view=VIEWS[j],
                    **dict(zip(METRICS, summary[res, i, j])), low95=low[res, i, j],
                    high95=high[res, i, j], **extra))
            for k, name in enumerate(CONTRASTS):
                tier = ("primary" if k == 0 else "secondary" if k < 7 else
                        "reference" if k < 9 else "interaction")
                tables["contrasts"].append(contrast_row(
                    base, name, d[:, res, k], delta[0, sel, :, res, k], tier))
            tables["posthoc"].append(contrast_row(
                base, "RE-RD", raw[:, res], raw_switch[0, sel, :, res], "posthoc"))
        if scope == "fixed_five":
            # Subtract the interactions within each paired draw before taking quantiles.
            base = dict(split=split, resolution="448-224", scope=scope)
            change = d[:, 1, -1] - d[:, 0, -1]
            pairs = delta[0, :, :, 1, -1] - delta[0, :, :, 0, -1]
            tables["posthoc"].append(contrast_row(base, "interaction_change", change, pairs, "posthoc"))
    tables["subsets"].extend(subsets(split, y, same, margin))
    for res, n in enumerate(SIZES):
        choices = pred.reshape(len(y), *SHAPE)[:, :, :, res]
        tables["transitions"].extend(transitions(split, n, y, choices))


def analyze(folder, output, verify=False):
    data = load(folder)
    tables = {name: [] for name in FILES}
    for split, (truth, y, same, margin) in data.items():
        w = make_weights(split, truth, paired_plans(split, truth))["cluster"]
        summarize(tables, split, y, same, margin, w)
    for name, rows in tables.items():
        path = output / (name + ".csv")
        write(path, rows)
        if verify:
            for j, (a, b) in enumerate(zip(read(path), read(REFERENCE / path.name), strict=True), 2):
                check(a.keys() == b.keys(), "Different columns in " + name)
                for k in a:
                    check(a[k] == b[k] or math.isclose(float(a[k]), float(b[k]),
                          rel_tol=0, abs_tol=1e-9), f"Mismatch in {name}, row {j}, field {k}")
    print("Rebuilt the six crossed-view tables." + (" All fields verified." if verify else ""))
