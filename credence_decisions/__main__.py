"""Run an offline policy comparison from a demo or intervention log."""

import argparse
import json
from pathlib import Path

from .demo import DEMO_COSTS, demo_cases
from .policy import evaluate
from .records import read_cases, write_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", choices=DEMO_COSTS)
    source.add_argument("--input", type=Path, help="Intervention records in JSONL")
    parser.add_argument("--test-input", type=Path, help="Optional separate JSONL test partition")
    parser.add_argument("--groups", type=int, default=300, help="Number of synthetic groups")
    parser.add_argument("--cost", action="append", default=[], metavar="ACTION=VALUE")
    parser.add_argument("--budgets", nargs="+", type=float, default=[0, 1, 3, 6])
    parser.add_argument("--abstain-loss", type=float)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-demo", type=Path)
    parser.add_argument("--include-decisions", action="store_true")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path")
    args = parser.parse_args()
    if args.test_input and not args.input:
        parser.error("--test-input requires --input")
    if args.export_demo and not args.demo:
        parser.error("--export-demo requires --demo")
    costs = dict(DEMO_COSTS[args.demo]) if args.demo else {}
    try:
        for entry in args.cost:
            kind, value = entry.split("=", 1)
            costs[kind] = float(value)
        cases = list(demo_cases(args.demo, args.groups, args.seed)) if args.demo else (
            read_cases(args.input)
        )
        result = evaluate(cases, args.budgets, costs, args.abstain_loss,
                          args.test_fraction, args.seed, args.include_decisions,
                          test_cases=read_cases(args.test_input) if args.test_input else None)
        result["settings"] = {
            "source": f"synthetic {args.demo}" if args.demo else str(args.input),
            "costs": costs,
            "seed": args.seed,
            "test_fraction": None if args.test_input else args.test_fraction,
            "test_input": str(args.test_input) if args.test_input else None,
            "abstain_loss": args.abstain_loss,
        }
        if args.export_demo:
            write_cases(args.export_demo, cases)
        output = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
