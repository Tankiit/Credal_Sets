# Lexical-offset experiments

This package implements the E0--E8 experiments in the rewrite plan.  The unit
of analysis is a **human lexical edit**: a CEBaB or CAD-IMDb original and its
counterfactual, represented by the frozen mean-pooled MPNet sentence embedding
`h`.

## Definitions

- `h(x)`: mean-pooled last hidden state of `sentence-transformers/all-mpnet-base-v2`
  at `max_length=384` (the encoder used by the existing concept models).
- `C(h) = W h + b`: a linear concept probe, one-vs-rest logistic regression on
  the 8 CEBaB (or 16 IMDB-C) binary concepts.  The probe is trained on CEBaB
  train *originals* (1,495 reviews), never on the test edits.
- `ker(C) = {d : W d = 0}`: the probe kernel; `P = W^T (W W^T)^+ W` projects
  onto the visible row space.  For an offset `d = h(x') - h(x)`,
  `d_vis = P d`, `d_ker = (I - P) d`; the probe change is `W d = W d_vis`
  (the bias cancels).
- Task instrument: a ridge regression on the task label (`1..5` stars for
  CEBaB; `0/1` sentiment for CAD), trained on the same split.  It gives an
  exact additive task decomposition `u·d = u·d_vis + u·d_ker`, where
  `u` is the linear task direction.  A multinomial logistic task probe is used
  as a robustness check (Spearman 0.91 with the ridge probe).
- `task_kernel_frac = |u·d_ker| / (|u·d_vis| + |u·d_ker|)`.

## Setup

```bash
python download.py cebab imdb_cad          # writes data/{cebab,imdb_cad}
# The encoder is loaded from .hf/models/mpnet (a local MPNet snapshot).
# Override with LEXICAL_ENCODER=/path/to/model if needed.
```

The first run embeds and caches each split under `cache/lexical/`; later runs
reuse the cache.

## Run

```bash
python run_lexical_experiments.py --experiments all
python run_lexical_experiments.py --experiments e1 --dataset cebab
python run_lexical_experiments.py --experiments e2 e8 e9 plots
```

Outputs:

- `results/lexical/e0_*`: edit typology, 200-pair human-check sample, summary.
- `results/lexical/e1_*`: per-pair endpoints, summary by typology/aspect/goal.
- `results/lexical/e2_*`: context-transplant rows, pair summaries, range-matched
  control, grammar sample, kernel vectors.
- `results/lexical/e3_*`: negation/antonym template and natural triples.
- `results/lexical/e4_*`: scalar intensity ladders.
- `results/lexical/e5_*`: withheld-probe ablation.
- `results/lexical/e6_*`: CAD replication.
- `results/lexical/e7_*`: token-span vs sentence pooling check.
- `results/lexical/e8_*`: static vs contextual prediction.
- `results/lexical/e9_*`: lexical-context regression (pre-registered; negative for the coarse features).
- `results/lexical/PIVOT_E9.md`: what the E9 result means for the lexical-semantics pivot.
- `results/lexical/table*.md|csv`: paper-ready tables.
- `figures/lexical/fig1..4*.png|pdf`.

## Important caveats

- The **aspect-specific** kernel (`task_ker_aspect`) is the right instrument for
  lexical semantics; the full 8-concept kernel mixes the other aspects and can
  anti-correlate with human ratings. E9 tests the aspect kernel.
- E9 is a negative result for coarse negation/contrast/irrealis/head-noun
  features: they add no held-out variance beyond length and probe change. See
  `results/lexical/PIVOT_E9.md`.

- The task effect is a *linear task-probe* effect, not a causal effect on a
  particular trained model.
- The concept probe is one linear readout; the kernel is probe-relative.  The
  paper should say "the kernel of this probe", not "the meaning the model
  cannot represent".
- Context transplants are local adjective substitutions in natural carriers.
  Most are grammatical; some are semantically odd because the rest of the
  clause is unchanged.  The `e2_grammar_sample.csv` is the audit sheet.
- The raw antonym/near-synonym difference in kernel SD is largely an
  effect-size difference.  `e2_summary.json["range_matched"]` contains the
  probe-range matched control; report it alongside the raw contrast.
