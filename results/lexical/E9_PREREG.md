# E9 pre-registration: which lexical-semantic phenomena live in the kernel?

**Written before running the E9 regression.** 2026-12-05, after the E0–E8 runs and before extracting/fitting the carrier features.

## L0 question

Of the four lexical-semantic phenomena — negation markedness, contextual valence shifters, scalar intensity, head-noun dependence — which do I expect to land mostly in `ker(C)` rather than in the probe-visible part, and why?

## Prediction (ranked by expected kernel share)

1. **Contextual valence shifters** (`but`/`although` contrast, irrealis/modal `would have been`, negation scope): **most kernel**.
2. **Scalar intensity** (adjective strength): **mostly kernel**, with a small visible component.
3. **Negation markedness** (`not good` ≈ `bad`, `not bad` < `good`): **mixed**, with a substantial visible component.
4. **Head-noun dependence** (same adjective, different noun): **least kernel / most mixed**, because the probe has separate food/service/ambiance/noise dimensions.

## Why

The probe is a **linear, binary, aspect-supervised readout of a mean-pooled representation**. That architecture has three relevant biases:

- **It is supervised for coarse polarity and aspect identity, not degree.** Binary labels give it no reason to encode scalar intensity; intensity should therefore be concentrated in the kernel. E4 already shows offset norm and kernel norm increasing with intensity (median |rho| 0.80), while the probe score orders intensity less reliably (0.65).
- **It can learn the sign of negation from labelled negated reviews.** E3 already shows `not good` ≈ `bad` at the probe level (−11.2 vs −11.7). So negation is not blind; the *markedness asymmetry* (`not bad` weaker than `good`) is a magnitude effect, and magnitude is where the probe is weakest. I expect markedness to be partly visible (sign) and partly kernel (asymmetry).
- **It has no compositional scope operator.** Contrast and irrealis change how much the target word contributes, and can flip its contribution; a linear bag-of-context readout can pick up a main effect of "but" or "would" but not the target-word × scope interaction, especially after mean pooling. This is the phenomenon with the weakest architectural support, hence the strongest kernel prediction.
- **It has explicit aspect dimensions.** Cross-aspect head nouns (food vs service) should be visible; within-aspect selectional effects (*cold beer* vs *cold soup*) are not supervised and should be kernel. The feature is therefore mixed by construction.

## Test

- Data: the 1,644 E2 transplants (1,767 CEBaB carriers, 28 substitutions).
- Features (surface heuristics, documented in `lexical_offsets/context_features.py`):
  `in_negation_scope`, `under_contrast`, `irrealis_modal`, `head_noun_group`, `intensifier_nearby`, `inv_length` control.
- Models: within-substitution 5-fold CV, out-of-fold R²:
  - M0: `target ~ inv_length`
  - M1: `target ~ inv_length + lexical features`
  - M2: `target ~ inv_length + lexical features + context_aspect`
  - M0b: `target ~ inv_length + context_aspect`
  - ΔR² = R²(M1) − R²(M0); ΔR²_aspect = R²(M2) − R²(M0b).
- Targets: `task_ker` (kernel), `task_vis` (probe-visible), `task_delta_exact` (total).
- Substitution is held constant by fitting within each substitution; this is equivalent to a saturated substitution fixed effect and prevents lexical features from proxying for which word was changed.
- Report held-out ΔR² with bootstrap CIs over substitutions, and drop-one feature ΔR².

## Falsification criterion

If the lexical features add **approximately zero held-out ΔR² over length** for the kernel target, the context dependence is not lexical-semantic, and the paper should revert to a probing paper. I will write that sentence in the results regardless of the direction.

## Secondary check

For the 42 natural CEBaB negations in E3, compare the probe task effect and the kernel component to the **human star change**. If the kernel part does not track human ratings, the lexical-semantics framing is weaker.
