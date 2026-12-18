"""Reconstruct the fixed PCG64 index streams and paired image multiplicities."""

import numpy as np

from .study import DRAWS, SETS, check


def indices(n, seed):
    check(n > 0, "Empty resampling population")
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(n, size=(DRAWS, n), dtype=np.int32)


def multiplicities(draw):
    """Turn a draw of n indices into n counts without losing repeated groups."""
    check(draw.ndim == 2 and draw.dtype.kind in "iu", "Expected a matrix of integer indices")
    count, n = draw.shape
    check(n and count and draw.min() >= 0 and draw.max() < n, "Invalid resampling indices")
    bins = draw.astype(np.int64) + n * np.arange(count)[:, None]
    return np.bincount(bins.ravel(), minlength=count * n).reshape(count, n)


def group_index(groups):
    """The study assigns zero-based indices in increasing group-name order."""
    check(all(groups), "Missing scene or event group")
    lookup = {group: i for i, group in enumerate(sorted(set(groups)))}
    return np.array([lookup[group] for group in groups]), len(lookup)


def paired_plans(split, rows):
    ids = sorted(rows)
    group, count = group_index([rows[i][1] for i in ids])
    j = tuple(SETS).index(split)
    image = indices(len(ids), [20261005, j])
    cluster = indices(count, 2026092403 if j == 0 else [20261004, 0])
    return dict(ids=np.array(ids), group=group, image=image, cluster=cluster)


def weights(plan, split, variant, rows, draws=DRAWS):
    """Align a supplied count matrix by ID, then check the sampling unit."""
    ids = list(plan[split + "_ids"])
    check(len(ids) == len(rows) and set(ids) == set(rows), "Draw IDs disagree with manifest")
    w = plan[split + "_" + variant]
    check(w.shape == (draws, len(rows)) and w.dtype.kind in "iu"
          and w.min() >= 0 and w.max() <= len(rows), "Invalid draw counts")
    position = {image: j for j, image in enumerate(ids)}
    w = w[:, [position[i] for i in rows]]
    if variant == "image":
        check(np.all(w.sum(axis=1) == len(rows)), "Incorrect image draw totals")
    else:
        check(variant == "cluster", "Unexpected sampling unit")
        first = {}
        for j, (_, group) in enumerate(rows.values()):
            k = first.setdefault(group, j)
            check(np.array_equal(w[:, k], w[:, j]), "A cluster was split in a draw")
        totals = w[:, list(first.values())].sum(axis=1)
        check(np.all(totals == len(first)), "Incorrect group totals")
    return w.astype(float)


def make_weights(split, rows, plan, supplied=None):
    """Generate both analysis matrices and optionally validate archived draws."""
    matrices = {}
    for unit in ("image", "cluster"):
        counts = multiplicities(plan[unit])
        if unit == "cluster":
            counts = counts[:, plan["group"]]
        normalized = {split + "_ids": plan["ids"], split + "_" + unit: counts}
        result = weights(normalized, split, unit, rows)
        if supplied is not None:
            archived = weights(supplied, split, unit, rows)
            check(np.array_equal(result, archived), f"Wrong {split} {unit} draw stream")
            result = archived
        matrices[unit] = result
    return matrices
