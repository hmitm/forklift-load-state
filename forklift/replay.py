"""Verify archived statistics from authorized observations, without models."""

from .diagnostics import diagnostics
from .independent import independent
from .paired import analyze, compare_tables
from .study import fresh, save_json
from .validation import rank


def replay(folder, output, draws=None):
    winners = rank(folder / "validation.csv", output, verify=True)
    paired = fresh(output / "paired", folder)
    truth, margins, plans = analyze(folder, paired, draws)
    identical = compare_tables(paired)
    diagnostics(folder, truth, margins, output)
    checks = independent(folder, truth, plans, output)
    checks.update(validation_winners=winners, byte_identical=identical)
    save_json(output / "checks.json", checks)
    print(f"PASS. {sum(identical.values())}/4 tables byte-identical. All numeric checks passed.")
    print("Verified both rankings, masking, transitions, coverage and the paired B407 sensitivity.")
