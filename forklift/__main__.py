"""Screen boxes, construct images, analyze observations or run a single fit."""

import argparse
from pathlib import Path

from .study import MASKS, MODELS, SEEDS, SIZES, VIEWS, fresh


def parser():
    root = argparse.ArgumentParser(prog="python3 -m forklift", description=__doc__)
    actions = root.add_subparsers(dest="command", required=True)

    def command(name, purpose):
        sub = actions.add_parser(name, help=purpose, description=purpose)
        sub.add_argument("--output", required=True, type=Path, help="New directory outside the repository")
        return sub

    def verify(sub):
        sub.add_argument("--verify", action="store_true", help="Check against the frozen tables")

    def images(sub):
        sub.add_argument("--cases", required=True, type=Path, help="Image manifest CSV")
        sub.add_argument("--images", required=True, type=Path, help="Root of the original image files")
        sub.add_argument("--view", required=True, choices=VIEWS + MASKS)

    screen = command("screen", "Select and score stored detections for all five detectors.")
    screen.add_argument("--candidates", required=True, type=Path, help="Annotated candidate CSV")
    screen.add_argument("--detections", required=True, type=Path, help="Detector JSON Lines, optionally gzipped")
    screen.add_argument("--members", type=Path, help="Check GLIP-T matches against this membership CSV")
    verify(screen)
    rank = command("rank", "Compute the two A validation curves and rank expansion ratios.")
    rank.add_argument("--validation", required=True, type=Path, help="Validation roster CSV")
    verify(rank)
    paired = command("paired", "Compute the complete paired analysis for both test sets.")
    verify(paired)
    replay = command("replay", "Verify the panel independently, including masks and diagnostic analyses.")
    for sub in (paired, replay):
        sub.add_argument("--records", required=True, type=Path, help="Directory of input CSVs")
        sub.add_argument("--draws", type=Path, help="Optional archive of paired multiplicities in NPZ format")
    crossed = command("crossed", "Rebuild the training and inference view comparisons.")
    crossed.add_argument("--records", type=Path, required=True, help="Checkpoint list and predictions")
    verify(crossed)
    coverage = command("coverage", "Recompute paired coverage and class contrasts at both resolutions.")
    coverage.add_argument("--records", type=Path, required=True, help="Matched records and subgroups")
    verify(coverage)
    images(command("views", "Write one unresized view per supplied image."))
    train = command("train", "Fit one classifier on A training and select on A validation using CUDA.")
    train.add_argument("--sha256", required=True, help="Expected SHA-256 of the initialization weights")
    infer = command("infer", "Evaluate one selected classifier on A test and B416 using CUDA.")
    infer.add_argument("--test-view", choices=VIEWS, help="Evaluation input only, defaults to --view")
    infer.add_argument("--selection", required=True, type=Path, help="Selection JSON binding this fit to its weights")
    for sub in (train, infer):
        images(sub)
        sub.add_argument("--model", required=True, choices=MODELS)
        sub.add_argument("--seed", required=True, type=int, choices=SEEDS)
        sub.add_argument("--size", required=True, type=int, choices=SIZES)
        sub.add_argument("--weights", required=True, type=Path, help="Initialization or selected weights")
    return root


def execute(args):
    if args.command == "screen":
        from .screen import screen
        screen(args.candidates, args.detections, fresh(args.output), args.members, args.verify)
    elif args.command == "rank":
        from .validation import rank
        winners = rank(args.validation, fresh(args.output), args.verify)
        for roster, alpha in winners.items():
            print(f"Best expansion for {roster} = {alpha:.2f}")
    elif args.command == "paired":
        from .paired import analyze, compare_tables
        output = fresh(args.output, args.records)
        analyze(args.records, output, args.draws)
        if args.verify:
            exact = compare_tables(output)
            print(f"PASS. All four tables agree numerically. {sum(exact.values())} byte-identical.")
    elif args.command == "replay":
        from .replay import replay
        replay(args.records, fresh(args.output, args.records), args.draws)
    elif args.command == "crossed":
        from .crossed import analyze
        analyze(args.records, fresh(args.output, args.records), args.verify)
    elif args.command == "coverage":
        from .coverage import analyze
        analyze(args.records, fresh(args.output, args.records), args.verify)
    elif args.command == "views":
        from .views import export_views
        export_views(args.cases, args.images, args.view, fresh(args.output, args.images))
    else:
        from .classifier import run
        run(args)


def main():
    interface = parser()
    args = interface.parse_args()
    try:
        execute(args)
    except (ImportError, OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        interface.error(str(error))


if __name__ == "__main__":
    main()
