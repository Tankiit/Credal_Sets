# Lexical-offset experiments (E0–E9)

This directory is the `arr_october` branch plus the lexical-offset experiments
from the rewrite plan.  The code lives in `lexical_offsets/`, the runner is
`run_lexical_experiments.py`, and all outputs are under `results/lexical/` and
`figures/lexical/`.

## Run

```bash
python run_lexical_experiments.py --experiments all
# or a subset
python run_lexical_experiments.py --experiments e1 --dataset cebab
python run_lexical_experiments.py --experiments e2 e8 plots
```

`data/`, `cache/`, and `.hf/` are symlinked to the parent workspace so the
experiments reuse the existing CEBaB/CAD downloads and MPNet snapshot.  A full
run from cached embeddings takes about a minute.

## Read

- [`results/lexical/REPORT.md`](results/lexical/REPORT.md) — full results, caveats, paper recommendation.
- [`results/lexical/PAPER_NOTES.md`](results/lexical/PAPER_NOTES.md) — abstract, captions, reviewer Q&A.
- [`results/lexical/INDEX.md`](results/lexical/INDEX.md) — output map.
- [`figures/lexical/fig1_context_transplant.png`](figures/lexical/fig1_context_transplant.png) — headline figure.
- [`lexical_offsets/README.md`](lexical_offsets/README.md) — definitions and caveats.

## Status

All E0–E9 ran to completion in this clone; the summaries are byte-identical to
the parent workspace run.  E9 is the pre-registered lexical-context regression:
it is negative for the coarse valence-shifter/head-noun features. See
`results/lexical/PIVOT_E9.md`.  The new files are currently uncommitted.
