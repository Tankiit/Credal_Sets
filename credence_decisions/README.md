# CREDENCE decision policies

This extension uses concept-level uncertainty to choose whether to predict, request an intervention, or abstain. It learns the expected loss of each available action from logged outcomes. Each intervention may target a named concept. Evaluation compares seven feature sets using the same learner, group split, action costs, and intervention budget caps.

For real-data claim verification and NLI runs, use the [WiCE and ChaosNLI experiment guide](EXPERIMENTS.md).

## Run the demos

Run these commands from the repository root with Python 3.10+ and the NumPy and scikit-learn dependencies from the repository requirements.

```bash
python -m pip install 'numpy>=1.24' 'scikit-learn>=1.3'
python -m credence_decisions --demo sentiment --budgets 0 1 3 6 --output sentiment.json
python -m credence_decisions --demo qa --budgets 0 1 3 6 --abstain-loss 0.35 \
  --include-decisions --output qa.json
python -m unittest credence_decisions.test_ambigqa credence_decisions.test_decisions -v
```

The demo outcomes are generated from synthetic rules to exercise the policy. They provide no benchmark evidence for CREDENCE. Use `--export-demo demo.jsonl` to inspect the input format.

## Load AmbigQA for a QA experiment

Use the [AmbigNQ light release](https://github.com/shmsw25/AmbigQA#dataset-contents).
The loader uses the official train and validation splits and runs with Python’s standard library.

```bash
curl -fL https://nlp.cs.washington.edu/ambigqa/data/ambignq_light.zip -o ambignq_light.zip
python -m credence_decisions.ambigqa --source ambignq_light.zip --split train \
  --output ambigqa-train-pairs.jsonl
python -m credence_decisions.ambigqa --source ambignq_light.zip --split validation \
  --output ambigqa-validation-pairs.jsonl
```

Omit `--source` to download the light archive for a single invocation. A local
archive, extracted directory, or JSON array of records also works. Use
`--view questions` for one record per source question, including single-answer
annotations. The default `--view pairs` exports one original/clarified pair per
annotated interpretation, with stable IDs, original question groups, and the
answer aliases specific to that interpretation. Independent reference
annotations remain separate, even when they contain similar rewrites.

The pairs can drive an intervention replay. Run the same predictor on the
`original` text and on the `clarified` text, then score both answers using
the same branch’s `aliases`. The clarified variant simulates the intended
interpretation being supplied in full. Fetch evidence separately if you want to
evaluate retrieval. Keep aliases in the scorer and estimate the uncertainty
scores from the original question before choosing any action. Reference annotations
list acceptable interpretations and answers. They do not measure how frequently users intend each interpretation.

For policy evaluation, write the resulting predictions and losses into the
intervention record format below. Read `group` from the pairs to keep variants
of the same source question together. The loader supplies references for QA
scoring, while action outcomes and uncertainty scores come from your predictor.

## Run the CEBaB review experiment

The exporter uses a CEBaB checkpoint produced by the frozen-encoder path in `credence.py`. Use the repository's full dependencies for this step. Train a checkpoint if you do not already have one.

```bash
python credence.py --dataset cebab --label_type ternary --output_dir results_decision_model
python -m credence_decisions.export_cebab \
  --checkpoint results_decision_model/cebab_best_model.pt --output cebab-review.jsonl
python -m credence_decisions --input cebab-review.jsonl --cost verify=0.06 \
  --budgets 0 1 3 6 --include-decisions --output cebab-policy.json
```

For each review, the exporter reads the frozen predictor’s concept scores and replays asking for a single aspect judgment. It averages the task error over available individual aspect responses. Positive and negative responses update the chosen concept, and unknown responses leave the prediction as it was. Rating-worker judgments define task loss. Aspect workers who also rated the review are excluded from the replay. A concept with no eligible votes is recorded as producing no change, so the set of available actions does not reveal which concepts were annotated. This estimates the value of replaying the CEBaB annotation process. It leaves questions about how a fresh reviewer would behave open.

The exporter uses the original held-out CEBaB test data. The policy evaluator splits those records by `original_id`, keeping each original review and its edits in one partition. The policy fit and its test set both come from this held-out partition of the base predictor.

## Add a different task

Write one JSON object per line. Each case lists the prediction loss and the loss under each feasible intervention. Action names can be task-wide, such as `retrieve`, or target a named concept, such as `clarify:entity`.

```json
{"id":"q-001","group":"question-family-01","confidence":0.74,"concepts":{"entity":{"eu":0.04,"au":0.71,"lower":0.20,"upper":0.79,"sensitivity":0.93}},"losses":{"predict":1.0,"retrieve":0.8,"clarify:entity":0.0}}
```

```bash
python -m credence_decisions --input qa-interventions.jsonl \
  --cost retrieve=0.06 --cost clarify=0.12 --budgets 0 1 3 6 --output qa-policy.json
```

- Use a common loss scale in `[0, 1]`. For QA, one option is error with respect to the intended interpretation. Give question rewrites and evidence variants the same group ID.
- Compute all features before acting. `adapter.decision_inputs` reads CREDENCE's concept disagreement, ambiguity, bounds, and linear classifier weights. Sensitivity is the absolute difference in weights between the top two labels, per unit concept change. For another predictor, supply a pre-action sensitivity measure in the same schema.
- Keep a stable set of concept names within each experiment. Log actions whenever they were feasible, with loss measured after the action. The benchmark expects replayable outcomes for all such actions, so logs containing only the action historically chosen would require a separate evaluation design.
- For a QA pilot, vary question specificity and evidence availability independently, answer with and without each intervention, and score each response against the intended interpretation. Retrieve evidence for all annotated interpretations of the ambiguous variant so evidence availability does not reveal the intended interpretation.

## How to read the report

- **Confidence** uses maximum task softmax probability. Every model can learn an action-kind and target-concept prior. **Sensitivity** adds the per-concept task sensitivity. **EU** and **AU** add just the corresponding score to that sensitivity baseline. **Joint** adds both, **joint pooled** uses averages and maxima, and **joint credal** also includes interval widths.
- Each action kind has its own ridge model trained to predict loss. During evaluation, action losses are hidden from the policy. It greedily allocates the batch budget by estimated net gain per unit cost, with at most one intervention per case.
- An optional `--abstain-loss` prices deferral in the same units as task loss. The intervention budget excludes that penalty. The report lists task loss, loss plus intervention cost, coverage, answered risk, actual spend, and action counts. Compare both loss and actual spend because policies may use different fractions of a shared cap.
- Enable `--include-decisions` to compare each policy's action on the same case. Run separate abstention penalties if you want to examine a range of coverage levels.
