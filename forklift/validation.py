"""Rank per-side expansion on A validation and check both seed rosters."""

import itertools
import statistics

from .study import EXPANSIONS, MODELS, ORIGINAL_SEEDS, SEEDS, TABLES, check, read, write

ROSTERS = {"selection": ORIGINAL_SEEDS, "retrospective": SEEDS}


def best_expansion(scores):
    """Prefer the smaller expansion on an exact tie."""
    return max(scores, key=lambda alpha: (scores[alpha], -alpha))


def is_better(candidate, incumbent, epoch, incumbent_epoch):
    """Compare validation results in the order used for checkpoint selection."""
    def key(metrics, n):
        return (metrics["macro_f1"], metrics["balanced_accuracy"], -metrics["loss"], -n)
    if incumbent is None or incumbent_epoch is None:
        return True
    return key(candidate, epoch) > key(incumbent, incumbent_epoch)


def rank(path, output, verify=False):
    views = ["raw", "dd"] + [f"exp{x:03d}" for x in EXPANSIONS]
    expected = {(name, *fit) for name, seeds in ROSTERS.items()
                for fit in itertools.product(MODELS, views, seeds)}
    shared = {}
    rows = read(path, ("roster", "model", "view", "seed", "macro_f1"))
    for row in rows:
        key = row["model"], row["view"], int(row["seed"])
        fit = (row["roster"], *key)
        check(fit in expected, "Duplicate or unexpected validation fit")
        expected.remove(fit)
        value = float(row["macro_f1"])
        check(0 <= value <= 1, "Validation Macro-F1 must be a fraction")
        check(shared.setdefault(key, value) == value, "The overlapping fits disagree")
    check(not expected and len(shared) == 770, "Incomplete validation rosters")
    result = []
    winners = {}
    for name, seeds in ROSTERS.items():
        scores = {}
        for alpha in EXPANSIONS:
            view = f"exp{alpha:03d}"
            means = [statistics.mean(shared[m, view, s] for s in seeds) for m in MODELS]
            geometric = 100 * statistics.geometric_mean(means)
            scores[alpha] = geometric
            result.append(dict(roster=name, alpha=alpha / 100, geometric_pct=geometric,
                               arithmetic_pct=100 * statistics.mean(means)))
        winners[name] = best_expansion(scores) / 100
    if verify:
        reference = {(r["roster"], float(r["alpha"])): r
                     for r in read(TABLES / "validation_sweep.csv")}
        for row in result:
            ref = reference[row["roster"], row["alpha"]]
            for field in ("geometric_pct", "arithmetic_pct"):
                check(abs(row[field] - float(ref[field])) < 1e-9, "Validation curve mismatch")
        for row in read(TABLES / "validation_selected_25.csv"):
            value = shared[row["model"], "exp050", int(row["seed"])]
            check(abs(value - float(row["macro_f1_fraction"])) < 1e-9,
                  "Validation score mismatch")
        check(set(winners.values()) == {0.5}, "Unexpected expansion ranking")
    write(output / "validation_sweep.csv", result)
    return winners
