# Lexical interventions in prediction-equivalent CEBaB classifiers

This package lives at the repository root of the `arr_october` branch (committed).
Run all commands from the repository root. `lexical_pilot/` holds the validation
outputs; the held-out test cohorts and their results are in `lexical/test.csv`,
`lexical/test_families.csv`, `test-work/`, and `test-families-work/` (see
`wiki/08_LEXICAL_EXPERIMENTS.md`). The unfilled reader CSVs are optional.

## Data and setup

Thirty candidate pairs were authored from distinct original CEBaB validation
reviews, with 15 food and 15 service items. Ten adjective pairs occur in three
contexts each. Anchor offsets refer to the branch's standardized review text.
A and B can both differ from the original anchor. Each pair differs at exactly
one span. Polarity is an intended stimulus property. The held-out test
evaluation is complete (see `wiki/08_LEXICAL_EXPERIMENTS.md`); the validation
pilot is development data. The contexts are observed and the two endpoints are
constructed — these are controlled adjective substitutions in original CEBaB
review contexts, not human-authored edits. Contextual naturalness is unmeasured;
the reader forms below are optional and no current claim depends on them.

Use the repository's existing Python environment (PyTorch, transformers,
datasets and NumPy), plus matplotlib for reporting. To rebuild with the
branch's CEBaB loader and the published scale inventory:

```bash
python download.py cebab
git clone https://github.com/ainagari/scalar_adjs.git scalar_adjs
git -C scalar_adjs checkout b6c4194285e3fa6324aec0babe17b3c3c65038e1
python -m lexical.items lexical/pilot.csv work/items.jsonl --split val
python -m lexical.annotate forms work/items.jsonl work/readers --readers 3
```

## Experiment 1. Collect votes (optional)

No current claim depends on reader votes; this step is kept for follow-up work.
Give each reader their own CSV. Ask “Which version evaluates the named aspect
more favorably?” Enter A, B, TIE or UNSURE in more_favorable. Ask “Do both
versions sound natural in context?” Enter yes or no in both_natural. Preserve
IDs and text. Randomization balances presentation order per item to within one
reader. After all three forms are complete:

```bash
python -m lexical.annotate aggregate work/items.jsonl work/votes.jsonl work/readers/*.csv
```

Aggregation restores canonical orientation before counting votes. Naturalness
and direction use strict majorities of all readers. A split vote stays unresolved.
No review-level stars are reused as lexical judgments.

## Experiment 2. Compare lexical methods

```bash
python -m lexical.baselines work/items.jsonl work/baselines.jsonl --scales scalar_adjs/data
```

This scores contextual target-token vectors with an adapted DIFFVEC direction.
The default uses the same pretrained MPNet encoder as the classifier, the final
hidden layer, mean pooling over the adjective's subword span, and a direction
averaged over pretty → gorgeous in three fixed frames. This is a per-occurrence
adaptation, distinct from reproducing a published BERT benchmark score.
Use --encoder bert-base-uncased and a prespecified --layer for a BERT comparison.
Record any change to seed frames, layer or scale selection before test evaluation.
The signs for negative pairs are reversed to predict favorability. The
context-free comparator uses five evaluative scales in the upstream Crowd and
Wilkinson resources. Rank ties are retained, absent or conflicting comparisons
are unscored. The pilot had coverage on 21/30 items. To change the inventory,
supply --rank-files followed by paths relative to scalar_adjs/data.
The aspect-logit margin and full classifier rating are emitted by the next step.

## Experiment 3. Score the interventions

```bash
python -m lexical.twins work/items.jsonl work/smoke.jsonl \
  --runs runs/cebab-cbm-r16-logits-lr0.001-p8-s0 --seeds 0 --mix 0 1 \
  --cache work/features.pt

python -m lexical.twins work/items.jsonl work/sweep.jsonl \
  --runs runs/cebab-cbm-r16-logits-lr0.001-p8-s{0,1,2} \
  --seeds {0..19} --mix 0 0.5 1 2 --cache work/features.pt

python -m lexical.report work/items.jsonl work/sweep.jsonl work/report \
  --votes work/votes.jsonl --baselines work/baselines.jsonl
```

Two vote-free analyses cover the current claims. The headline architecture
table reports, per training checkpoint at the prespecified mix, the zero
baseline mean |T|, target transplant error mean |B−T|, the paired specificity
advantage mean(|O−T|−|B−T|) computed within each item before bootstrapping, and
twin sensitivity mean |U−B|:

```bash
python -m lexical.arch_table work/items.jsonl work/sweep.jsonl \
  work/report/arch-table.jsonl work/report/arch-table.md --mix 1
```

Agreement with the published orderings (the rank lookup is the answer key and is
not scored against itself) is computed on rank-covered items:

```bash
python -m lexical.scale_agreement work/items.jsonl work/baselines.jsonl \
  work/sweep.jsonl work/report/scale-agreement.jsonl
```

The sweep commands use Bash brace expansion. To generate an architecture
report before annotation, omit --votes and --baselines. The reports include:

* architecture.jsonl — mean base and twin absolute error against the full-text
  effect and mean absolute base–twin gap in expected stars. Within each training
  checkpoint and mixing setting, average across paired twin seeds per item,
  then bootstrap source reviews (1,000 draws). Intervals quantify review sampling
  conditional on these seeds.
* paired-effects.pdf — base and twin estimates share an x-coordinate (the
  full-text effect). The initial plot uses training seed 0, twin seed 0,
  mixing 1 and rotation 1. Set --figure-run, --figure-seed, --figure-mix and
  --figure-rotate to select another prespecified configuration.
* lexical.jsonl — counts of directional agreement, reversal, numerical ties
  and uncovered items, on all eligible pairs and on common rank coverage.
  Divide agree by agree + reverse + tie to obtain covered-item accuracy.
  Reader-majority ties, unresolved items and majority-unnatural items are
  reported separately in reader_summary.jsonl. context_orders.jsonl aligns
  reader preferences by word identity across repeated contexts.

Each raw sweep row is one (item, training checkpoint, twin seed, mixing)
combination. Its base and twin dictionaries contain target-aspect, matched
other-aspect, all-aspect, residual-only and median-label effects. The median
effect compares two matched annotation overwrites on the same source. The raw
rows also contain the full-text effect, per-coordinate changes and aspect margin.
All effects use B minus A. For numerical ties the report uses 1e-6 by default;
the underlying scores have method-specific units. Calibrate any practical
indifference thresholds on development data and freeze them before testing.

The runner checks ordinary task-logit and aspect-logit equivalence at both
endpoints, identity transplantation, zero-mixing invariance, additivity of
all-aspect and residual-only changes in class-logit space, and recovery of the
base intervention after transporting the edit through the exact twin map.
It uses each twin's own residual. It calls the native logit head on continuous
transplants; the CBM label-overwrite interface would threshold those values.

## Experiment 4. Evaluate new adjective families

Create a CSV with the header in pilot.csv. Choose original test reviews by their
info.original_id, supply exact Python character offsets into the branch's
standardized text and two single-word adjective replacements. Choose fresh
endpoint forms, group any inflected or related forms into consistently named
families, and reuse each word pair across several contexts. The automatic check
rejects shared source IDs, declared families and case-folded endpoint forms;
review family/lemma assignments manually. Run:

```bash
python -m lexical.items lexical/test.csv test-work/items.jsonl --split test \
  --held-out-from lexical_pilot/items.jsonl
```

Then repeat the reader, baseline, twin and report commands with test-work paths.
Keep the test manifest, scale inventory, thresholds and twin configurations fixed
before inspecting predictions. This package supplies the validation pilot.

### Deterministic manifest generation (added after the pilot)

`lexical.manifest` authors held-out test manifests with frozen selection rules,
reproducible from a seed; `lexical.test_manifest` unit-tests them. Each family
keeps the pair, aspect and polarity it had in the pilot. A review enters a
family's pool when its food/service annotation carries the family polarity for
that aspect — uniquely, or resolved by an aspect-noun lexicon in the anchor's
sentence when both aspects match. The edit anchors on the earliest occurrence of
a polarity-consistent pilot anchor adjective (positive: delicious, excellent,
good, great; negative: bad, horrible, mediocre, poor, terrible; the family's
endpoints included); anchors never cross polarity. Endpoints are always the
family pair, `word_a` orientation counterbalances per context, one review yields
at most one item per cohort, original `2084` is excluded everywhere, and quotas
fill `min(3, available)` contexts per family. The test cohorts shipped with this
branch were generated with `--seed 42`:

```bash
python -m lexical.manifest lexical/test.csv --split test --per-family 3 \
  --families-from lexical/pilot.csv \
  --held-out-from lexical_pilot/items.jsonl --exclude 2084 --seed 42
python -m lexical.manifest lexical/test_families.csv --split test --per-family 3 \
  --families "amazing-fantastic=amazing,fantastic,food,pos" \
             "attentive-friendly=attentive,friendly,service,pos" \
             "bland-disappointing=bland,disappointing,food,neg" \
             "mediocre-disappointing=mediocre,disappointing,food,neg" \
             "rude-inattentive=rude,inattentive,service,neg" \
  --held-out-from lexical_pilot/items.jsonl test-work/items.jsonl \
  --check-families --exclude 2084 --seed 42
```

Development calibration froze the report tie tolerance at 1e-6: on the pilot,
the smallest nonzero directional scores are |full| = 0.0014 expected stars,
|aspect_score| = 0.0016 and |diffvec| = 0.0058, so the default tolerance only
ties exact numerical zeros.

`lexical.natural` (paused, data not shipped) builds the follow-up cohort of
human-authored single-adjective CEBaB edits: a fixed, documented filter over the
directional test edits, with per-endpoint polarity annotations so reversals keep
a nonzero median overwrite contrast. Its frozen selection criteria and
extension lexicon are documented in the module.

## Reproducibility

The included run used the three branch checkpoints, all-mpnet-base-v2,
CPU inference, rotation 1, shift 0 and the seeds/mixes above. The contextual
baseline used the same MPNet weights from a local mirror. The full standard
validation split was reconstructed from CEBaB's public validation parquet
using the branch's label filtering and text normalization. The item builder
uses the repository loader directly. Re-run the annotation-order regression
check with `python -m unittest lexical.test_annotation`.

Resources: [CEBaB](https://huggingface.co/datasets/CEBaB/CEBaB),
[scalar-adjective data and method](https://github.com/ainagari/scalar_adjs),
[Garí Soler & Apidianaki, 2020](https://aclanthology.org/2020.emnlp-main.598/).
