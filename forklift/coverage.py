"""Paired coverage contrasts from matched, frozen predictions. No image or model access."""

from collections import defaultdict

import numpy as np

from .paired import load_inputs
from .plans import group_index, indices, multiplicities
from .study import DRAWS, ROOT, SETS, SIZES, check, keyed, read, write

REFERENCE = ROOT / "results" / "coverage"
GROUP = {"substantially_covered": "C", "clearly_truncated": "T", "inadequate": "-"}
PLANS = {
    "A115": (115, 2026092403),
    "B376": (376, [20261004, 0]),
    "B369": (369, [20261004, 1]),
    "B376_eligible": (368, [20261223, 376, 407]),
    "B369_eligible": (361, [20261223, 369, 407]),
}
COMPARATORS = {
    "A115": ("A_image",), "B376": ("B_image",),
    "B376_eligible": ("B_image", "B376"), "B369": ("B_image", "B376"),
    "B369_eligible": ("B_image", "B376", "B369"),
}
TABLES = ("coverage", "resolution", "composition", "recall", "sensitivity")


def cluster_weights(groups, eligible, size, seed, restrict_first=False):
    """Return image multiplicities and unit IDs in eligible image order."""
    frame = groups[eligible] if restrict_first else groups
    index, n = group_index(frame.tolist())
    check(n == size, "Unexpected number of sampling units")
    if not restrict_first:
        index = index[eligible]
    counts = multiplicities(indices(n, seed))
    return counts[:, index], index


def image_weights(group, split):
    streams = np.random.SeedSequence([20261002, int(split == "B416")]).spawn(4)
    weights = np.zeros((DRAWS, len(group)))
    for name, seed in zip("CT", streams[1:3], strict=True):
        sel = group == name
        weights[:, sel] = multiplicities(indices(int(sel.sum()), seed))
    return weights, np.arange(len(group))


def class_rates(y, choices, weights, label):
    """Per-fit correct, rescue and harm fractions, with all class members in the denominator."""
    take = y == label
    w = weights[:, take]
    total = w.sum(1)
    check(np.all(total > 0), "A draw lacks a class in a coverage group")
    correct = choices[take] == label
    dd, exp = correct[..., 0], correct[..., 1]
    indicators = np.stack((dd, exp, ~dd & exp, dd & ~exp), axis=-1)
    rates = (w @ indicators.reshape(len(dd), -1)) / total[:, None]
    return total, rates.reshape((len(w),) + indicators.shape[1:])


def mean_f1(loaded, empty, share):
    """Weight the two true-class rows, then average Macro-F1 across the balanced panel."""
    share = np.asarray(share).reshape(-1, 1, 1, 1)
    tp = loaded[..., :2] * share
    tn = empty[..., :2] * (1 - share)
    errors = 1 - tp - tn
    per_fit = 100 * (tp / (2 * tp + errors) + tn / (2 * tn + errors))
    return per_fit.mean(axis=1)


def estimate(plan, y, group, choices, draws, units):
    """choices has axes image, fit, resolution, matched view (DD then Exp)."""
    check(choices.shape == (len(y), 25, 2, 2), "Unexpected prediction shape")
    check(draws.shape == (DRAWS, len(y)), "Unexpected draw shape")
    image = plan.endswith("_image")
    direct = plan.endswith("_eligible")
    external = plan.startswith("B")
    cohort = "B407" if external else "A_test"
    frame = "B416" if external and not (direct or image) else cohort
    mapping = "independent images within C and T" if image else (
        "merged" if plan.startswith("B369") else "primary")
    frame_units = len(y) if image else PLANS[plan][0]
    weights = np.vstack((np.ones(len(y)), draws))
    results = []
    series = {}

    def add(table, resolution, target, subgroup, stat, values=None, *,
            label="all", share="", diff=None):
        key = f"{plan}.{len(results):03d}"
        if diff:
            values = series[diff[0]] - series[diff[1]]
        check(values.shape == (DRAWS + 1,) and np.isfinite(values).all(), "Invalid series")
        series[key] = values
        sel = group == subgroup if subgroup in ("C", "T") else np.ones(len(y), bool)
        if label != "all":
            sel &= y == (label == "loaded")
        low, high = np.quantile(values[1:], [.025, .975], method="linear")
        if image:
            method = "historical image control" if resolution == 224 else "new image comparator"
        else:
            method = "eligible cluster sensitivity" if direct else "parent cluster"
        results.append(dict(id=key, plan=plan, cohort=cohort, resolution=str(resolution),
                            map=mapping, frame=frame, frame_units=frame_units, method=method,
                            target=target, loaded_target=share, group=subgroup, label=label,
                            stat=stat, n=int(sel.sum()), support=len(set(units[sel])),
                            units="pp" if diff else "percent", point=values[0],
                            low95=low, high95=high, width=high-low,
                            bootstrap_sd=values[1:].std(ddof=1), valid=DRAWS, attempted=DRAWS,
                            invalid=0, qc="OK", formula=" - ".join(diff or ()), table=table))
        return key

    rates, prevalence, mix = {}, {}, {}
    parent = not (image or direct)
    for tag in "CT":
        sel = group == tag
        totals = {}
        for label in (1, 0):
            totals[label], rates[tag, label] = class_rates(
                y[sel], choices[sel], weights[:, sel], label)
        prevalence[tag] = totals[1] / (totals[1] + totals[0])
        if parent:
            mix[tag] = add("composition", "both", "mix", tag, "loaded_share",
                           100 * prevalence[tag])
    if parent:
        add("composition", "both", "mix", "T-C", "share_difference", diff=(mix["T"], mix["C"]))

    interactions = {}
    targets = {"natural": ""}
    if parent:
        targets.update(cohort=float(y.mean()), balanced=.5)
    for target, fixed in targets.items():
        table = "coverage" if target == "natural" else "composition"
        scores = {tag: mean_f1(rates[tag, 1], rates[tag, 0],
                               prevalence[tag] if fixed == "" else fixed) for tag in "CT"}
        for j, size in enumerate(SIZES):
            gains = {}
            for tag in "CT":
                dd, exp = [add(table, size, target, tag, view, scores[tag][:, j, k], share=fixed)
                           for k, view in enumerate(("DD", "Exp"))]
                gains[tag] = add(table, size, target, tag, "D", diff=(exp, dd), share=fixed)
            interaction = add(table, size, target, "T-C", "I",
                              diff=(gains["T"], gains["C"]), share=fixed)
            interactions[target, size] = interaction
            if target != "natural":
                add(table, size, target, "T-C", "I_shift",
                    diff=(interaction, interactions["natural", size]), share=fixed)
        add("resolution", "448-224", target, "T-C", "J", share=fixed,
            diff=(interactions[target, 448], interactions[target, 224]))

    if parent:
        for j, size in enumerate(SIZES):
            for label, name in ((1, "loaded"), (0, "empty")):
                gains = {}
                for tag in "CT":
                    means = 100 * rates[tag, label][:, :, j].mean(axis=1)
                    stats = ("DD_recall", "Exp_recall", "rescue", "harm")
                    keys = [add("recall", size, "class", tag, stat, means[:, k], label=name)
                            for k, stat in enumerate(stats)]
                    gains[tag] = add("recall", size, "class", tag, "recall_gain",
                                     label=name, diff=(keys[2], keys[3]))
                add("recall", size, "class", "T-C", "recall_interaction",
                    label=name, diff=(gains["T"], gains["C"]))
    return results


def comparisons(rows):
    """Compare widths, never individual replicates across distinct event maps."""
    index = {(r["plan"], r["resolution"], r["group"], r["stat"]): r for r in rows
             if r["target"] == "natural" and r["stat"] in ("D", "I", "J")}
    for plan, refs in COMPARATORS.items():
        for other in refs:
            for (design, size, group, stat), row in index.items():
                if design == plan:
                    ref = index[other, size, group, stat]
                    yield dict(row, comparison_id=ref["id"], comparison_plan=other,
                               comparison_low95=ref["low95"], comparison_high95=ref["high95"],
                               comparison_width=ref["width"], width_change=row["width"]-ref["width"])


def verify_rows(name, rows):
    def key(r):
        return r["id"], r.get("comparison_id", "")
    expected = {key(r): r for r in read(REFERENCE / (name + ".csv"))}
    numeric = {"point", "low95", "high95", "width", "loaded_target", "comparison_low95",
               "comparison_high95", "comparison_width", "width_change"}
    for row in rows:
        ref = expected.pop(key(row))
        check(row.keys() == ref.keys(), "Unexpected coverage schema")
        for field, value in row.items():
            if field == "bootstrap_sd":
                continue  # Descriptive dispersion. Intervals are percentile based.
            if field in numeric and value != "":
                check(abs(float(ref[field])-value) <= 1e-9, f"{key(row)} {field} mismatch")
            else:
                check(str(value) == ref[field], f"{key(row)} {field} mismatch")
    check(not expected, f"Missing endpoints in {name}")


def analyze(folder, output, verify=False):
    truth, margins = load_inputs(folder / "manifest.csv", folder / "predictions.csv")
    aux = keyed(read(folder / "subgroups.csv", ("split", "image_id", "coverage", "merged")))
    check(set(aux) == set().union(*truth.values()), "Coverage roster mismatch")
    rows = []
    for split in SETS:
        ids = sorted(truth[split])
        check(all(aux[i]["split"] == split for i in ids), "Subgroup split mismatch")
        labels = np.array([truth[split][i][0] for i in ids])
        primary = np.array([truth[split][i][1] for i in ids])
        group = np.array([GROUP[aux[i]["coverage"]] for i in ids])
        take = group != "-"
        counts = [tuple(int(((group == tag) & (labels == y)).sum()) for y in (1, 0)) for tag in "CT"]
        expected = [(30, 26), (27, 42)] if split == "A_test" else [(157, 116), (85, 49)]
        check(counts == expected, "Coverage class counts disagree")
        loc = {name: i for i, name in enumerate(truth[split])}
        selected = margins[split][[loc[i] for i in ids]].reshape(len(ids), 25, 2, 3)
        choices = selected[take, :, :, 1:] > 0
        y, tags = labels[take], group[take]
        designs = ["A115", "A_image"]
        if split == "B416":
            merged = np.array([aux[i]["merged"] for i in ids])
            check(len(set(zip(primary, merged))) == 376, "Merged grouping splits an event")
            designs = ["B376", "B376_eligible", "B369", "B369_eligible", "B_image"]
        for design in designs:
            if design.endswith("_image"):
                w, units = image_weights(tags, split)
            else:
                groups = merged if design.startswith("B369") else primary
                w, units = cluster_weights(groups, take, *PLANS[design], design.endswith("_eligible"))
            rows.extend(estimate(design, y, tags, choices, w, units))
    tables = defaultdict(list)
    for row in rows:
        tables[row["table"]].append(row)
    tables["sensitivity"] = list(comparisons(rows))
    for name in TABLES:
        if verify:
            verify_rows(name, tables[name])
        write(output / (name + ".csv"), tables[name])
    print(f"Wrote {len(rows)} endpoints and {len(tables['sensitivity'])} sensitivity comparisons.")
