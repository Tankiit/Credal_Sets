# 08. Lexical Intervention Experiments (CEBaB)

> **Held-out model evaluation is complete on 30 familiar-pair items and 15 unseen-pair
> items. Published scalar rankings cover 21 primary items. The study evaluates classifier
> behavior, intervention faithfulness, and agreement with published lexical orderings.**

This page documents the `lexical` package: paired single-adjective substitutions in
original CEBaB review contexts, scored by prediction-equivalent CEBaB classifiers and
their exact twins (see [04_REPARAMETRIZATION_AND_TWINS.md](04_REPARAMETRIZATION_AND_TWINS.md)).
The contexts are observed (original reviews); the two endpoints of each pair are
constructed. No human reader votes are required for any claim below; contextual
naturalness of the substitutions remains unmeasured and is stated as a limitation.
The lexical-offset experiments E0–E9 (`lexical_offsets/`, see
`results/lexical/REPORT.md`) share the checkpoints but ask a different question.

---

## 1. Design

A **family** = an adjective pair (`word_a`, `word_b`) with fixed aspect and polarity. An
**item** = one original review + one adjective occurrence (the anchor span) where the two
endpoints are substituted, giving two texts `a`, `b` that differ at exactly one span.
Methods compared:

| Method | What it measures |
| :--- | :--- |
| `rank` | published scalar-adjective ordering (scalar_adjs @ `b6c4194`, frozen 5-file inventory) — **answer key only**, never scored against itself |
| `diffvec` | per-occurrence DIFFVEC-style intensity in context (MPNet last layer, pretty→gorgeous direction) |
| `aspect_score` | change in the target aspect's positive-minus-negative logit margin (the readout) |
| `full` | the classifier's observed change in expected stars (1–5) between the two complete reviews |
| base / twin transplant | expected-star change after intervening on the target aspect's concept coordinates (`B`/`U`); the other-aspect transplant (`O`) is the specificity control |

The **architecture question**: how faithfully does the target-aspect transplant `B`
reproduce the classifier's full-text response `T`, how much better is it than the
other-aspect control `O` (paired specificity), and how much does the estimate move across
readout-invisible twin parameterizations `U` (twin sensitivity)? Mixing `mix=1` is the
prespecified configuration; `mix=0` twins are exact by construction.

## 2. Cohorts

| Cohort | Role | Split | Items | Sources | Families | Rank coverage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pilot | development | val | 30 | 30 | 10 (authored) | 21/30 |
| **Familiar pairs** | **primary test** | test | 30 | 30 | 10 = pilot families | 21/30 |
| **Unseen evaluative adjective pairs** | architectural stress test | test | 15 | 15 | 5 new pairs | 0/15 |

The primary cohort reuses the pilot's pairs in unseen reviews (the context-generalization
claim). The secondary cohort's five pairs are **unseen evaluative adjective pairs**:
*amazing/fantastic*, *attentive/friendly*, *bland/disappointing*, *mediocre/disappointing*,
*rude/inattentive*. They support within-aspect lexical-substitution claims, not a single
weak-to-strong ordering (*disappointing* also appears in two secondary pairs), so endpoint
disjointness is stated as **disjoint from development and primary endpoints**. Their 0/15
rank coverage follows from the same fact: none of the new endpoint forms appears in the
published scale files. Review `2084` is excluded from every cohort (inspected during
figure development). Aspect balance (primary): 9 food-pos / 9 service-pos / 6 food-neg /
6 service-neg; every family fills 3 contexts.

## 3. Frozen protocol (set on the pilot before any test prediction was inspected)

* Checkpoints `runs/cebab-cbm-r16-logits-lr0.001-p8-s{0,1,2}`; sweep twin seeds {0..19},
  mixes {0, 0.5, 1, 2}, rotate 1, shift 0; figure config run s0 / twin seed 0 / mix 1.
* Baselines: scalar_adjs inventory (5 default rank files), encoder
  `sentence-transformers/all-mpnet-base-v2`, final layer, mean pooling over the
  adjective subword span.
* Tie tolerance **1e-6**, a numerical equality threshold (not a substantive margin):
  pilot calibration found smallest nonzero scores of |full| = 0.0014 stars,
  |aspect_score| = 0.0016, |diffvec| = 0.0058, and no scores in (0, 1e-6].
* Selection rules for test manifests (`lexical/manifest.py`, deterministic + seeded,
  `--seed 42`): family keeps pair/aspect/polarity from the pilot; aspect gate = family
  aspect annotated with the family polarity (uniquely, or resolved by an aspect-noun
  lexicon in the anchor's sentence when both aspects match); anchor = earliest occurrence
  of a polarity-consistent pilot-inventory adjective (never crossing polarity); endpoints
  are always the family pair with counterbalanced `word_a` orientation; one review per
  item per cohort; `--held-out-from` always checks source disjointness and, with
  `--check-families`, family/endpoint-form disjointness; original `2084` excluded;
  quotas fill min(3, available) contexts per family.

## 4. Held-out results

### 4.1 Architecture: transplant error, specificity, twin sensitivity (mix = 1)

Expected stars; twin seeds averaged within each item; 95% CIs are cluster bootstraps
over source reviews (1,000 draws). `T` = observed full-text effect, `B`/`O` = base
target/other-aspect transplant estimates, `U` = twin target-aspect estimate.

**Primary test — familiar pairs (30 items, 30 reviews)**

| run | mean \|T\| | target error \|B−T\| | specificity adv. \|O−T\|−\|B−T\| | twin sens. \|U−B\| |
|---|---|---|---|---|
| s0 | 0.124 [0.056, 0.219] | 0.116 [0.056, 0.203] | 0.003 [−0.008, 0.020] | 0.025 [0.012, 0.046] |
| s1 | 0.125 [0.061, 0.209] | 0.120 [0.058, 0.199] | 0.005 [−0.004, 0.017] | 0.025 [0.013, 0.045] |
| s2 | 0.129 [0.062, 0.224] | 0.124 [0.059, 0.215] | 0.001 [−0.004, 0.008] | 0.018 [0.010, 0.029] |

**Secondary — unseen evaluative adjective pairs (15 items, stress test)**

| run | mean \|T\| | target error \|B−T\| | specificity adv. | twin sens. \|U−B\| |
|---|---|---|---|---|
| s0 | 0.166 [0.059, 0.284] | 0.157 [0.055, 0.266] | 0.014 [−0.023, 0.059] | 0.069 [0.032, 0.108] |
| s1 | 0.112 [0.036, 0.194] | 0.114 [0.043, 0.193] | −0.000 [−0.022, 0.019] | 0.063 [0.021, 0.115] |
| s2 | 0.145 [0.052, 0.273] | 0.131 [0.043, 0.244] | 0.019 [−0.009, 0.054] | 0.074 [0.033, 0.117] |

**Reading.** The target transplant's error is statistically indistinguishable from
always predicting zero (`mean |T|`), and the paired specificity advantage is ≈ 0 with
intervals straddling zero: on these items, intervening on the named aspect's concept
coordinates does **not** reproduce the classifier's response to the adjective
substitution better than the other-aspect control. Twin sensitivity is ~5–7× smaller
than the transplant error in the primary cohort (≈ 0.02 vs ≈ 0.12 stars) but only ~2×
smaller in the stress test (≈ 0.07 vs ≈ 0.11–0.16): the twin reparameterization
demonstrably changes the explanation while leaving predictions untouched, yet on these
items the dominant limitation is how well the concept intervention captures the text
edit, and the stress test doubles the twin share of that error. (Development pilot on
val: base error 0.067, twin 0.074 at mix 2 — the val estimand tracked more closely than
test, one reason the held-out numbers above are the headline.)

### 4.2 Agreement with published adjective orderings (primary, 21 covered items)

Reference = the published ordering oriented toward favorability (a stronger negative
adjective receives a lower favorability score). Cells: agreements out of 3 contexts;
`(kr)` = k reversals. `aspect_score`/`full` shown per training checkpoint.

| pair (contexts) | rank | diffvec | aspect s0 | s1 | s2 | full s0 | s1 | s2 |
|---|---|---|---|---|---|---|---|---|
| bad-awful (3) | key | 2/3 (1r) | 2/3 | 1/3 | 1/3 | 1/3 | 2/3 | 2/3 |
| bad-horrible (3) | key | 2/3 (1r) | 1/3 | 2/3 | 1/3 | 2/3 | 2/3 | 2/3 |
| bad-terrible (3) | key | 2/3 (1r) | 2/3 | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| good-exceptional (3) | key | 2/3 (1r) | 2/3 | 2/3 | 2/3 | 1/3 | 1/3 | 1/3 |
| good-fine (3) | key | 2/3 (1r) | 2/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 |
| good-great (3) | key | 2/3 (1r) | 2/3 | 2/3 | 3/3 | 2/3 | 2/3 | 2/3 |
| great-wonderful (3) | key | 1/3 (2r) | 1/3 | 1/3 | 1/3 | 1/3 | 0/3 | 1/3 |
| **total (21)** | — | **13** (8r) | 12 | 11 | 11 | 11 | 11 | 12 |

No method is consistent: `diffvec` agrees on 13/21 (62%) held-out covered items
(16/21 on the development pilot), the classifier's own scores on 11–12/21 (~55%), near
chance. Reversals concentrate in *great-wonderful* (2 of 3 contexts reversed by
`diffvec`), and the per-pair rows show pair-level inconsistency across contexts rather
than uniform strength or weakness. This is a word-level reference: whether readers
prefer a version in each particular review remains unmeasured, as does contextual
naturalness.

## 5. Commands (rerun path)

```bash
python -m lexical.manifest lexical/test.csv --split test --per-family 3 \
  --families-from lexical/pilot.csv \
  --held-out-from lexical_pilot/items.jsonl --exclude 2084 --seed 42
python -m lexical.items lexical/test.csv test-work/items.jsonl --split test
python -m lexical.manifest lexical/test_families.csv --split test --per-family 3 \
  --families "amazing-fantastic=amazing,fantastic,food,pos" \
             "attentive-friendly=attentive,friendly,service,pos" \
             "bland-disappointing=bland,disappointing,food,neg" \
             "mediocre-disappointing=mediocre,disappointing,food,neg" \
             "rude-inattentive=rude,inattentive,service,neg" \
  --held-out-from lexical_pilot/items.jsonl test-work/items.jsonl \
  --check-families --exclude 2084 --seed 42
python -m lexical.items lexical/test_families.csv test-families-work/items.jsonl \
  --split test --held-out-from lexical_pilot/items.jsonl
python -m lexical.baselines test-work/items.jsonl test-work/baselines.jsonl \
  --scales scalar_adjs/data
python -m lexical.twins test-work/items.jsonl test-work/sweep.jsonl \
  --runs runs/cebab-cbm-r16-logits-lr0.001-p8-s{0,1,2} \
  --seeds {0..19} --mix 0 0.5 1 2 --cache test-work/features.pt
python -m lexical.report test-work/items.jsonl test-work/sweep.jsonl test-work/report
python -m lexical.arch_table test-work/items.jsonl test-work/sweep.jsonl \
  test-work/report/arch-table.jsonl test-work/report/arch-table.md --mix 1
python -m lexical.scale_agreement test-work/items.jsonl test-work/baselines.jsonl \
  test-work/sweep.jsonl test-work/report/scale-agreement.jsonl
```

(Repeat the last four command groups with `test-families-work/` paths; the pilot runs
the same commands on `lexical_pilot/` paths. Reader forms exist in both `readers/`
folders but are **optional** — no current claim depends on them.)

## 6. State, reproducibility, limitations

* All of the above is committed on branch `arr_october` (package, manifests, selection
  code, and results), so the frozen evaluation can be recovered independently of later
  working-tree changes.
* The branch environment reproduces `lexical_pilot/items.jsonl` byte-identically from
  `lexical/pilot.csv` (verified 2026-12-08); both test manifests regenerate
  byte-identically from the commands in §5. `scalar_adjs` is at pinned commit
  `b6c4194285e3fa6324aec0babe17b3c3c65038e1`; MPNet resolves from the local HF cache.
  Twin sweeps recompute to within ≤ 2e-5 of the shipped rows (CPU/BLAS drift, three
  orders below the smallest real effect).
* Tests: `python -m unittest lexical.test_manifest lexical.test_natural
  lexical.test_scale_agreement lexical.test_arch_table lexical.test_twins_labels
  lexical.test_annotation`.
* **Limitations.** Contextual naturalness of the substitutions is unmeasured (reader
  forms exist but are optional). The published scales are a weak, word-level reference.
  The transplant estimand on these items is dominated by its faithfulness gap, not by
  twin parameterization (§4.1).
