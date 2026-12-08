"""Run real-data WiCE and ChaosNLI decision-policy baselines on CPU."""

import argparse
import json
import math
from pathlib import Path

from .chaosnli_experiment import run_chaosnli
from .policy import evaluate
from .records import write_cases
from .research_data import load_chaosnli, load_wice
from .wice_experiment import fit_wice, wice_cases


def evaluate_wice(args):
    base, train, test = (load_wice(args.data, split) for split in ("train", "dev", "test"))
    if args.limit is not None:
        base, train, test = (partition[:args.limit] for partition in (base, train, test))
    slots = max(len(claim.subclaims) for claim in [*base, *train, *test])
    models = fit_wice(base, args.initial, args.extra, args.seed, args.members)
    options = (models, args.initial, args.extra, args.retrieval, slots)
    return list(wice_cases(train, *options)), list(wice_cases(test, *options)), {
        "base_train_cases": len(base),
        "data_splits": "WiCE train for base predictor, dev for policy fitting, test for evaluation",
        "retrieval": args.retrieval,
        "initial_sentences": args.initial,
        "additional_lexical_sentences": args.extra,
        "uncertainty": "bootstrap variance and mean within-head predictive entropy",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for task in ("wice", "chaosnli"):
        command = tasks.add_parser(task)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--records-dir", type=Path)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--members", type=int, default=5)
        command.add_argument("--limit", type=int, help="Limit dataset rows for a quick check")
        default_cost, default_budgets = (0.02, [0, 0.5, 1, 2]) if task == "wice" else (
            0.001, [0, 0.025, 0.05, 0.1]
        )
        command.add_argument("--cost", type=float, default=default_cost)
        command.add_argument("--budgets", nargs="+", type=float, default=default_budgets)
        command.add_argument("--abstain-loss", type=float)
        command.add_argument("--include-decisions", action="store_true")
        if task == "wice":
            command.add_argument("--retrieval", choices=("oracle", "lexical"), default="oracle")
            command.add_argument("--initial", type=int, default=1)
            command.add_argument("--extra", type=int, default=3)
        else:
            command.add_argument("--prior-strength", type=float, default=3.0)

    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        if args.task == "wice":
            if args.initial < 0 or args.extra < 1:
                raise ValueError("Initial sentence count must be nonnegative and extra count positive")
            train, test, settings = evaluate_wice(args)
            action = "retrieve"
        else:
            if not math.isfinite(args.prior_strength) or args.prior_strength <= 0:
                raise ValueError("Prior strength must be positive and finite")
            examples = load_chaosnli(args.data)[:args.limit]
            train, test, settings = run_chaosnli(examples, args.seed, args.members, args.prior_strength)
            action = "review"
            settings.update({
                "data_splits": "premise-grouped 50/25/25 base predictor, policy fit, evaluation",
                "prior_strength": args.prior_strength,
                "uncertainty": "bootstrap variance and entropy regressor trained on vote counts",
            })
        report = evaluate(
            train, args.budgets, {action: args.cost}, args.abstain_loss,
            include_decisions=args.include_decisions, test_cases=test,
        )
        best_available = [min(case.losses.values()) for case in test]
        report["intervention_diagnostics"] = {
            "cases_with_a_helpful_action": sum(
                best < case.losses["predict"] for best, case in zip(best_available, test, strict=True)
            ),
            "best_observed_loss_without_cost_or_budget": sum(best_available) / len(test),
        }
        report["settings"] = {
            "task": args.task, "seed": args.seed, "cost": args.cost,
            "ensemble_members": args.members, "abstain_loss": args.abstain_loss,
            **settings,
        }
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.records_dir:
            args.records_dir.mkdir(parents=True, exist_ok=True)
            write_cases(args.records_dir / "policy-fit.jsonl", train)
            write_cases(args.records_dir / "policy-test.jsonl", test)
        print(f"Wrote {args.output} for {len(test)} held-out cases")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
