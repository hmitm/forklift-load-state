"""Paired 224-pixel diagnostics for coverage, matching inputs and localization."""

import numpy as np
from scipy.stats import fisher_exact

from .plans import group_index, indices, multiplicities
from .study import MODELS, SEEDS, TABLES, check, keyed, read, write

COVERAGE = ("substantially_covered", "clearly_truncated")


def near(actual, expected):
    np.testing.assert_allclose(actual, np.asarray(expected, float), rtol=0, atol=1e-9)


def summary(series):
    return np.r_[series[0], np.quantile(series[1:], [.025, .975], method="linear")]


def sample(n, seed):
    return multiplicities(indices(n, seed))


def panel(y, predictions, weights):
    """Include the observed sample as row zero and average the 25 fit scores."""
    labels = y[:, None, None]
    draws = np.vstack([np.ones(len(y)), weights])

    def counts(mask):
        return (draws @ mask.reshape(len(y), -1)).reshape(len(draws), 25, 3)

    tn = counts((predictions == 0) & (labels == 0))
    tp = counts((predictions == 1) & (labels == 1))
    errors = counts(predictions != labels)
    check(np.all(tn + errors > 0) and np.all(tp + errors > 0), "Undefined subset Macro-F1")
    return 100 * (tn / (2 * tn + errors) + tp / (2 * tp + errors)).mean(axis=1)


def delta(scores):
    return scores[:, 2] - scores[:, 1]


def transitions(y, predictions, weights, cohort, coverage):
    correct = predictions == y[:, None, None]
    dd, exp = correct[:, :, 1], correct[:, :, 2]
    changes = [~dd & exp, dd & ~exp, dd & exp, ~dd & ~exp]
    rates = np.column_stack([mask.mean(1) for mask in changes])
    fields = ("rescue_pct", "harm_pct", "both_correct_pct", "both_wrong_pct", "net_rescue_pp")
    for row in read(TABLES / "transitions_224.csv"):
        if row["cohort"] != cohort or row["coverage"] != coverage:
            continue
        take = np.ones(len(y), bool) if row["stratum"] == "all" else y == int(row["stratum"] == "loaded")
        check(take.sum() == int(row["n"]), "Incorrect transition sample size")
        draws = np.vstack([np.ones(len(y)), weights])[:, take]
        series = 100 * (draws @ rates[take]) / draws.sum(1)[:, None]
        series = np.column_stack([series, series[:, 0] - series[:, 1]])
        result = dict(cohort=cohort, coverage=coverage, stratum=row["stratum"], n=int(take.sum()))
        for j, name in enumerate(fields):
            names = [name + suffix for suffix in ("", "_low", "_high")]
            stats = summary(series[:, j])
            near(stats, [row[key] for key in names])
            result.update(zip(names, stats, strict=True))
        yield result


def nested_change(y, predictions, adequate, draws):
    """Restrict each full-sample draw in place to preserve the paired comparison."""
    subset = panel(y[adequate], predictions[adequate], draws[:, adequate])
    return delta(subset) - delta(panel(y, predictions, draws))


def merged_events(y, p, groups):
    index, n = group_index(groups)
    check(n == 369, "Expected 369 merged external events")
    weights = sample(n, [20261004, 1])[:, index]
    scores = panel(y, p, weights)
    series = dict(zip(("Raw", "DD", "Exp"), scores.T, strict=True))
    for row in read(TABLES / "merged_events_224.csv"):
        terms = row["quantity"].split("-")
        values = series[terms[0]] - series[terms[1]] if len(terms) == 2 else series[terms[0]]
        point, low, high = summary(values)
        near([point, low, high], [row[k] for k in ("estimate", "lower", "upper")])
        yield dict(quantity=row["quantity"], estimate=point, lower=low, upper=high)


def diagnostics(folder, truth, margins, output):
    annotations = keyed(read(folder / "subgroups.csv",
                             ("split", "image_id", "coverage", "identical", "merged")))
    check(annotations.keys() == set().union(*truth.values()), "Subgroup cases disagree with panel")
    ref = {(r["split"], r["subset"]): r for r in read(TABLES / "diagnostics_224.csv")}
    profiles = {(r["cohort"], r["coverage"]): r for r in read(TABLES / "subgroup_profiles_224.csv")}
    results, changes = [], []

    def compare(split, name, values):
        target = ref.pop((split, name))
        stats = summary(values)
        near(stats, [target[k] for k in ("estimate_pp", "lower_pp", "upper_pp")])
        results.append(dict(split=split, subset=name, estimate_pp=stats[0],
                            lower_pp=stats[1], upper_pp=stats[2]))

    for j, split in enumerate(("A_test", "B416")):
        ids = sorted(truth[split])
        rows = [annotations[i] for i in ids]
        check(all(r["split"] == split and r["identical"] in ("True", "False") for r in rows),
              "Invalid subgroup split or identical flag")
        locations = {image: n for n, image in enumerate(truth[split])}
        scores = margins[split][[locations[i] for i in ids]]
        # Each model and seed has Raw, DD and Exp at 224 followed by the same three at 448.
        p = scores.reshape(len(ids), len(MODELS) * len(SEEDS), 6)[:, :, :3] > 0
        y = np.array([truth[split][i][0] for i in ids])
        group = np.array([r["coverage"] for r in rows])
        check(set(group) == (set(COVERAGE) if j == 0 else {*COVERAGE, "inadequate"}),
              "Invalid coverage categories")
        adequate = group != "inadequate"
        streams = np.random.SeedSequence([20261002, j]).spawn(4)
        pair = []
        for t, name in enumerate(COVERAGE):
            sel = group == name
            w = sample(sel.sum(), streams[t + 1])
            means = panel(y[sel], p[sel], w)
            effect = delta(means)
            compare(split, name, effect)
            pair.append(effect)
            cohort = "A_test" if j == 0 else "B407"
            changes.extend(transitions(y[sel], p[sel], w, cohort, name))
            profile = profiles[cohort, name]
            near(means[0], [profile[k] for k in ("raw_pct", "dd_pct", "exp050_pct")])
            a, b = int(y[sel].sum()), int((1 - y[sel]).sum())
            check((a, b) == (int(profile["loaded"]), int(profile["empty"])), "Wrong subgroup counts")
            other = y[~sel & adequate]
            near(fisher_exact([[a, b], [other.sum(), (1 - other).sum()]]).pvalue,
                 profile["fisher_two_sided_vs_other_group"])
        compare(split, "truncated_minus_covered", pair[1] - pair[0])
        for t, name in enumerate(("identical", "nonidentical")):
            sel = np.array([r["identical"] == str(t == 0) for r in rows])
            check(sel.sum() == int(ref[split, name]["n"]), "Incorrect matching-input subset")
            means = panel(y[sel], p[sel], sample(sel.sum(), [20261003, j, t]))
            compare(split, name, means[:, 2] - means[:, 0])
        if split == "B416":
            check(adequate.sum() == 407, "Incorrect number of adequate localizations")
            subset = panel(y[adequate], p[adequate], sample(407, streams[3]))
            compare(split, "adequate", delta(subset))
            # The paired sensitivity interval uses the first Round 2 child stream.
            change = nested_change(y, p, adequate, sample(416, streams[0]))
            compare(split, "adequate_minus_all", change)
            write(output / "merged_events.csv", list(merged_events(y, p, [r["merged"] for r in rows])))
    check(not ref and len(changes) == 12, "Incomplete diagnostic comparisons")
    write(output / "diagnostics.csv", results)
    write(output / "transitions.csv", changes)
