"""Run the lexical-offset experiments (E0--E8) and build figures/tables.

Examples
--------
python run_lexical_experiments.py --experiments all
python run_lexical_experiments.py --experiments e1 --dataset cebab
python run_lexical_experiments.py --experiments e2 e8 plots
"""

from __future__ import annotations

import argparse
import time

from lexical_offsets import experiments as E


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments_pos", nargs="*", default=[])
    parser.add_argument("--experiments", dest="experiments_opt", nargs="+", default=[],
                        choices=["e0", "e1", "e1s", "e2", "e3", "e4", "e5", "e6",
                                 "e7", "e8", "e9", "tables", "plots", "all"])
    parser.add_argument("--dataset", default="cebab", choices=["cebab", "imdb_cad"],
                        help="dataset for E1/E5")
    parser.add_argument("--e7-pairs", type=int, default=120)
    parser.add_argument("--e2-max-contexts", type=int, default=160)
    args = parser.parse_args()
    valid = {"e0", "e1", "e1s", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9",
             "tables", "plots", "all"}
    todo = list(args.experiments_pos) + list(args.experiments_opt)
    bad = [x for x in todo if x not in valid]
    if bad:
        parser.error(f"invalid experiment(s): {bad}")
    if not todo:
        parser.error("provide at least one experiment (e.g. --experiments all)")
    run_all = "all" in todo
    if run_all:
        todo = ["e0", "e1", "e1s", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9",
                "tables", "plots"]
    for name in todo:
        t0 = time.time()
        print(f"\n=== {name} ===", flush=True)
        if name == "e0":
            E.run_e0()
        elif name == "e1":
            if run_all or args.dataset == "cebab":
                E.run_e1("cebab")
            if run_all or args.dataset == "imdb_cad":
                E.run_e1("imdb_cad")
        elif name == "e1s":
            from lexical_offsets.sensitivity import run_e1_sensitivity
            run_e1_sensitivity()
        elif name == "e2":
            E.run_e2(max_contexts=args.e2_max_contexts)
        elif name == "e3":
            E.run_e3()
        elif name == "e4":
            E.run_e4()
        elif name == "e5":
            E.run_e5(args.dataset)
        elif name == "e6":
            E.run_e6()
        elif name == "e7":
            E.run_e7(n_pairs=args.e7_pairs)
        elif name == "e8":
            E.run_e8()
        elif name == "e9":
            from lexical_offsets.e9 import run_e9
            run_e9()
        elif name == "tables":
            from lexical_offsets.tables import make_all
            make_all()
        elif name == "plots":
            from lexical_offsets.plots import make_all
            make_all()
        print(f"    done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
