# The lexical-semantics pivot: E9 result

Pre-registration: [`E9_PREREG.md`](E9_PREREG.md) (written before feature extraction and fitting).
Data: [`e9_context_features.csv`](e9_context_features.csv), [`e9_pair_metrics.csv`](e9_pair_metrics.csv), [`e9_summary.json`](e9_summary.json), [`e9_summary.md`](e9_summary.md).

## What was pre-registered

I predicted the following ordering of kernel share:

1. contextual valence shifters (`but`/`although`, irrealis/modal) — most kernel;
2. scalar intensity — mostly kernel;
3. negation markedness — mixed, with a substantial visible component;
4. head-noun dependence — least kernel / most mixed.

The reason: the probe is a linear, binary, aspect-supervised readout of mean-pooled MPNet. It is supervised for coarse polarity and aspect, not degree, scope, or selectional composition.

The falsification criterion was explicit: **if the lexical features add approximately zero held-out ΔR² over length, the context dependence is not lexical, and the paper should go back to being a probing paper.**

## What was tested

1,594 E2 transplants (28 substitutions), after dropping rows without an aspect-specific decomposition. Features:

- `in_negation_scope` (109 rows), `under_contrast` (261), `irrealis_modal` (18), `intensifier_nearby` (400);
- interactions with source polarity: `neg_x_pos` (96), `contrast_x_pos` (189), `irrealis_x_pos` (12), `intens_x_pos` (149);
- head-noun one-hot (top 8 specific nouns, plus other);
- `inv_length` and `probe_delta_aspect` controls.

Models are within-substitution 5-fold CV — each substitution is its own fixed effect, so a feature cannot win by proxying for *which* word was changed. Targets are the **aspect-specific** kernel and visible components (`task_ker_aspect`, `task_vis_aspect`) and the total task effect.

## Result

| target | R² length | R² + lexical (no probe) | ΔR² vs length [95% CI] | R² length + probe | R² + lexical + probe | ΔR² vs length + probe [95% CI] |
|---|---:|---:|---|---:|---:|---|
| **aspect kernel** | −0.006 | −0.074 | **−0.069 [−0.180, +0.012]** | 0.094 | 0.025 | **−0.068 [−0.186, +0.012]** |
| aspect visible | 0.097 | 0.953 | 0.950 | −0.003 [−0.013, +0.003] |
| total | 0.117 | 0.632 | 0.567 | −0.065 [−0.177, −0.010] |
| |aspect kernel| | 0.055 | 0.117 | 0.031 | −0.086 [−0.200, −0.003] |

The lexical features do **not** add held-out variance; the point estimate is negative both against the pre-registered length-only baseline (ΔR² = −0.069 [−0.180, +0.012]) and against length + probe magnitude (ΔR² = −0.068 [−0.186, +0.012]). The univariate tests are also null:

| feature | ΔR² aspect kernel | ΔR² aspect visible |
|---|---:|---:|
| negation scope | −0.001 | +0.000 |
| contrast | −0.006 | −0.000 |
| irrealis | −0.002 | −0.000 |
| intensifier | −0.009 | −0.002 |
| negation × positive source | +0.000 | +0.000 |
| contrast × positive source | +0.003 | −0.000 |
| irrealis × positive source | −0.001 | −0.000 |
| intensifier × positive source | −0.002 | −0.000 |

Pooled drop-one ΔR² for the aspect kernel: `probe_delta_aspect` +0.327; the largest lexical feature (`head_ambiance`) +0.005; everything else ≤0.003.

## Prediction vs result

The prediction was **not supported**. None of the four phenomena explains a measurable share of the aspect-kernel variance beyond length and the probe-visible change. The only positive univariate point estimate is contrast × positive source (+0.003), which is noise-level.

This is not because the aspect kernel is meaningless. It is semantically meaningful:

- E1, all edits: aspect kernel vs human star change **rho = 0.503**; full 8-concept kernel vs human **rho = −0.363**.
- E1, single-word substitutions: aspect kernel vs human **0.70**; antonyms **0.63**.
- E3 natural negations: aspect kernel vs human **0.601**; full kernel **−0.411**; visible **0.727**; total **0.743**.

The full-probe kernel is a bad object for lexical semantics because it mixes the edited aspect with the other three aspects; it can anti-correlate with the human target even when the aspect-specific kernel tracks it. **The aspect-specific kernel is the right instrument for the pivot.**

## Why the features may have failed

1. **They are surface heuristics, not annotations.** Scope is a six-token clause window; contrast is sentence-level; head noun is a lexicon lookup. A dependency parse or human labels could do better.
2. **Rare features are underpowered.** `irrealis_modal` occurs in 18 rows (1.1%); `modal_nearby` in 6. The test cannot rule out an irrealis effect.
3. **The carrier's other content may dominate.** The kernel offset is computed from the whole sentence representation; the substituted adjective is one token. The aspect kernel may reflect the rest of the review's sentiment, which these local features do not describe.
4. **The four phenomena may be the wrong level of description.** The kernel variance may be driven by lexical content, syntax, or review-specific evaluation that is not captured by coarse valence-shifter categories.

## What this means for the paper

The pivot experiment failed its own falsification test. The honest options:

**Option A — go back to the probing paper.** Keep E1/E2/E3 as a measurement paper: aspect probes miss ~50% of the task effect; the missed part is semantically meaningful and carries negation markedness, but not the annotated context features. This is a defensible paper, but it is not the explanatory lexical-semantics paper the pivot wanted.

**Option B — a narrower lexical-semantics paper.** Make E3 the main result (negation markedness in encoder representations, located in the aspect kernel, tracking human ratings) and E4 the second result (scalar intensity, once it uses published scales). Drop the claim that valence shifters explain E2 variance. The paper becomes "negation and scales in sentence encoders," not "a theory of contextual sentiment composition."

**Option C — invest in annotation before deciding.** Human-label 300–500 E2 carriers for negation scope, contrast, irrealis, and head noun; add a dependency parser; then rerun E9. If the parser/human features also add ~0, the negative result is strong and Option A/B is the paper. If they add variance, the pivot is alive.

## Falsification sentence for the paper

> The lexical features add no held-out variance beyond length and the probe-visible change (ΔR² = −0.07 [−0.19, +0.01] for the aspect kernel). On this operationalization, the context dependence of the kernel is not explained by negation scope, contrast, irrealis, intensification, or head-noun category. We therefore do not claim that these four phenomena explain the probe-invisible part; we report the negative test.
