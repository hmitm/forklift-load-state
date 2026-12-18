"""Verify the panel by summing group confusion counts and ranking margins."""

import math
import statistics
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import f1_score, recall_score

from .study import DRAWS, MASKS, MODELS, SEEDS, TABLES, binary, check, read, write


def interval(values):
    """Interpolate sorted order statistics for 10,000 draws."""
    check(len(values) == DRAWS, "Unexpected draw count")
    s = sorted(values)
    return s[249] * .025 + s[250] * .975, s[9749] * .975 + s[9750] * .025


def direct_bootstrap(plan, unit, y, predictions):
    """Aggregate per group, then sample groups using their original multiplicities."""
    groups = np.arange(len(y)) if unit == "image" else plan["group"]
    index = plan[unit]
    check(index.shape == (DRAWS, len(set(groups))), "Unexpected group count")
    code = predictions.astype(np.int16) + 2 * y[:, None]
    totals = np.zeros((index.shape[1], 3, predictions.shape[1]), np.int16)
    for j, matches in enumerate((code == 0, code == 3, (code == 1) | (code == 2))):
        np.add.at(totals[:, j], groups, matches)
    out = np.empty((len(index), predictions.shape[1]), float)
    for start in range(0, len(index), 64):
        batch = slice(start, start + 64)
        tn, tp, wrong = totals[index[batch]].sum(axis=1, dtype=np.int32).transpose(1, 0, 2)
        out[batch] = 50 * (2 * tp / (2 * tp + wrong) + 2 * tn / (2 * tn + wrong))
    return out


def manual(y, p, margin):
    n = y.sum()
    m = len(y) - n
    auc = (rankdata(margin)[y == 1].sum() - n * (n + 1) / 2) / (n * m)
    loaded, empty = recall_score(y, p, labels=[1, 0], average=None)
    return dict(macro_f1_pct=100 * f1_score(y, p, average="macro"),
                loaded_recall_pct=100 * loaded, empty_recall_pct=100 * empty, auroc=auc)


def members(scope):
    if scope == "fixed_five":
        return MODELS
    if scope == "extension_four":
        return [m for m in MODELS if m != "resnet50"]
    check(scope in MODELS, "Unknown model scope")
    return [scope]


def signed(quantity):
    if quantity == "change_in_Exp_minus_Raw":
        return [(1, "Exp448"), (-1, "Raw448"), (-1, "Exp224"), (1, "Raw224")]
    if "-" in quantity:
        first, second = quantity.split("-")
        return [(1, first), (-1, second)]
    return [(1, quantity)]


class Comparison:
    def __init__(self):
        self.fields = Counter()
        self.max_error = defaultdict(float)

    def compare(self, section, expected, calculated):
        for field, value in calculated.items():
            gap = abs(float(expected[field]) - value)
            check(gap < 1e-9, f"Mismatch in {section}, column {field}")
            self.fields[section] += 1
            self.max_error[section] = max(self.max_error[section], float(gap))


def panel(folder, split, truth, ids):
    """Independently assemble a column per fit in lexical order."""
    entries = defaultdict(dict)
    for row in read(folder / "predictions.csv"):
        if row["split"] != split:
            continue
        key = row["architecture"], int(row["seed"]), row["region"] + row["resolution"]
        image = row["image_id"]
        check(image in truth and image not in entries[key], "Unmatched or duplicate prediction")
        margin = float(row["logit_loaded"]) - float(row["logit_empty"])
        check(math.isfinite(margin), "Invalid logit margin")
        entries[key][image] = margin
    check(len(entries) == 150 and all(v.keys() == truth.keys() for v in entries.values()),
          "Incomplete independent panel")
    keys = sorted(entries)
    scores = np.array([[entries[k][i] for k in keys] for i in ids])
    return {k: j for j, k in enumerate(keys)}, scores, (scores > 0).astype(int)


def references(filename, split):
    return [r for r in read(TABLES / filename) if r["split"] == split]


def verify_panel(split, y, pos, margins, p, plan, audit):
    runs = {key: manual(y, p[:, col], margins[:, col]) for key, col in pos.items()}
    for r in references("runs.csv", split):
        key = r["architecture"], int(r["seed"]), r["region"] + r["resolution"]
        audit.compare("runs", r, runs[key])
    for r in references("metrics.csv", split):
        models = members(r["scope"])
        values = {field: statistics.mean(runs[m, s, r["condition"]][field]
                                         for s in SEEDS for m in models)
                  for field in next(iter(runs.values()))}
        audit.compare("metrics", r, values)
    for r in references("seeds.csv", split):
        terms = signed(r["quantity"])
        values = [statistics.mean(sum(sign * runs[m, s, c]["macro_f1_pct"] for sign, c in terms)
                                  for m in members(r["scope"])) for s in SEEDS]
        loo = [statistics.mean(values[:j] + values[j + 1:]) for j in range(len(SEEDS))]
        stats = {f"seed_{s}": v for s, v in zip(SEEDS, values, strict=True)}
        stats.update(loo_min=min(loo), loo_max=max(loo), sd=statistics.stdev(values),
                     median=statistics.median(values), positive_count=sum(v > 1e-10 for v in values))
        audit.compare("seeds", r, stats)
    for unit in ("image", "cluster"):
        boot = direct_bootstrap(plan, unit, y, p)
        for r in references("intervals.csv", split):
            if r["draw_unit"] != unit:
                continue
            values = np.zeros(DRAWS + 1)
            for sign, condition in signed(r["quantity"]):
                keys = [(m, s, condition) for m in members(r["scope"]) for s in SEEDS]
                values[0] += sign * statistics.mean(runs[k]["macro_f1_pct"] for k in keys)
                values[1:] += sign * boot[:, [pos[k] for k in keys]].mean(axis=1)
            low, high = interval(values[1:])
            audit.compare("intervals", r, dict(estimate=values[0], low95=low, high95=high))


def mask_decisions(rows, truth):
    result = defaultdict(dict)
    for r in rows:
        key = r["architecture"], int(r["seed"]), r["region"]
        split, image = r["split"], r["image_id"]
        check(split in truth and image in truth[split], "Unknown masking case")
        check(key[0] in MODELS and key[1] in SEEDS and key[2] in MASKS, "Unknown mask fit")
        check(r["resolution"] == "224", "Masking controls require 224 pixels")
        check(image not in result[key], "Duplicate masking prediction")
        check(binary(r["label"]) == truth[split][image][0], "Mask label mismatch")
        answer = binary(r["prediction"])
        if "logit_loaded" in r or "logit_empty" in r:
            margin = float(r["logit_loaded"]) - float(r["logit_empty"])
            check(math.isfinite(margin) and answer == int(margin > 0), "Mask decision mismatch")
        result[key][image] = answer
    images = set().union(*truth.values())
    check(len(result) == 50 and all(set(v) == images for v in result.values()),
          "Incomplete masking grid")
    return result


def verify_masks(split, ids, y, pos, p, masks, plan, audit):
    # Use the same Exp224 decisions as the primary comparison.
    cols = {k: [rows[i] for i in ids] for k, rows in masks.items()}
    for m in MODELS:
        for s in SEEDS:
            cols[m, s, "exp050"] = p[:, pos[m, s, "Exp224"]]
    keys = sorted(cols)
    decisions = np.column_stack([cols[k] for k in keys])
    points = np.array([100 * f1_score(y, z, average="macro") for z in decisions.T])
    for r in references("masking_per_seed.csv", split):
        values = {}
        for field, view in (("control_pct", r["control"]), ("exp_pct", "exp050")):
            values[field] = statistics.mean(points[keys.index((m, int(r["seed"]), view))]
                                            for m in members(r["scope"]))
        audit.compare("mask_seed", r, values)
    output = []
    for unit in ("image", "cluster"):
        boot = direct_bootstrap(plan, unit, y, decisions)
        for r in references("masking_comparisons.csv", split):
            if r["draw_unit"] != unit:
                continue
            def pool(view):
                selected = [keys.index((m, s, view)) for m in members(r["scope"]) for s in SEEDS]
                return np.r_[points[selected].mean(), boot[:, selected].mean(axis=1)]
            exp, control = pool("exp050"), pool(r["control"])
            delta = exp - control
            low, high = interval(delta[1:])
            values = dict(exp_minus_control_pp=delta[0], low95_pp=low, high95_pp=high)
            audit.compare("masks", r, values)
            output.append(dict(split=split, scope=r["scope"], control=r["control"],
                               draw_unit=unit, exp_pct=exp[0], control_pct=control[0], **values))
    return output


def independent(folder, truth, plans, output):
    audit = Comparison()
    masks = mask_decisions(read(folder / "masks.csv"), truth)
    results = []
    for split, cases in truth.items():
        ids = sorted(cases)
        y = np.array([cases[i][0] for i in ids])
        plan = plans[split]
        check(ids == list(plan["ids"]), "Independent draw IDs disagree")
        pos, margins, p = panel(folder, split, cases, ids)
        verify_panel(split, y, pos, margins, p, plan, audit)
        results.extend(verify_masks(split, ids, y, pos, p, masks, plan, audit))
    expected = dict(runs=1200, metrics=336, seeds=1960, intervals=1176, masks=144, mask_seed=240)
    check(audit.fields == expected, "Incomplete independent checks")
    write(output / "masking.csv", results)
    return dict(fields=dict(audit.fields), max_error=dict(audit.max_error))
