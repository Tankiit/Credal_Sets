# WiCE and ChaosNLI experiments

The decision policy learns expected task loss for each action. The provided
CPU baselines train on real data and produce intervention logs. The original
CREDENCE model is available in the repository. The WiCE and ChaosNLI commands
here use lightweight bootstrap ensembles so you can establish a repeatable
baseline before training a larger model.

## Setup

Run from the root of this checkout. Python 3.10+ and Git are sufficient for setup.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r credence_decisions/requirements.txt
mkdir -p data outputs

git clone https://github.com/ryokamoi/wice.git data/wice
git -C data/wice checkout ddeb6c183665e2a20c5f03c5aa07f03888b9870f

git clone https://github.com/easonnie/ChaosNLI.git data/ChaosNLI
git -C data/ChaosNLI checkout 2a999dc4a672df4ef87b9c7134247201352dee81
python data/ChaosNLI/scripts/download_data.py --output-dir data/chaosnli
```

## 1. Run WiCE claim verification

```bash
python -m credence_decisions.research wice --data data/wice --retrieval oracle \\
  --output outputs/wice-oracle.json --records-dir outputs/wice-oracle-records
python -m credence_decisions.research wice --data data/wice --retrieval lexical \\
  --output outputs/wice-lexical.json --records-dir outputs/wice-lexical-records
```

The train split fits the verifier, dev fits the decision policy, and test evaluates
it. Every subclaim starts with the same lexical retrieval rule. One intervention
can request additional evidence for one subclaim. Oracle mode replays adding an
annotated evidence set. Lexical mode adds the next-ranked sentences from the
same document. Both use a shared fixed action cost. The decision layer sees
only scores computed before the intervention. For a subclaim with no annotated
supporting evidence, the oracle replay leaves its prediction as it was.

The CPU verifier uses word overlap, digit coverage, and other simple features.
It outputs three subclaim probabilities. For the claim-level baseline, products
of the all-supported and all-unsupported subclaim probabilities give the two
extreme classes. The remaining mass is assigned to partial support. The
evaluation target is the official claim label, with zero–one loss. This
aggregation is a modeling assumption that you can replace.

WiCE's two inputs are **bootstrap variance** and **mean within-model predictive
entropy**. The second is a proxy for ambiguity. The experiment does not
identify annotation-derived aleatoric uncertainty on WiCE.

## 2. Run ChaosNLI review replay

```bash
python -m credence_decisions.research chaosnli \\
  --data data/chaosnli/chaosNLI_snli.jsonl --output outputs/chaosnli-snli.json
python -m credence_decisions.research chaosnli \\
  --data data/chaosnli/chaosNLI_mnli_m.jsonl --output outputs/chaosnli-mnli.json
```

The seed controls a premise-grouped split of roughly 50% for the base
predictor, 25% for policy fitting, and 25% for test. Run the SNLI and MNLI
releases separately. The base models are TF–IDF logistic regression with bootstrap
resampling and a separate vote-entropy regressor trained on the same base
training partition. Test-case disagreement comes from a held-out vote panel.

Each evaluation item has a review pool and a disjoint scoring panel sampled
without replacement from the published vote counts. The review action averages
the effect of requesting one vote and updating the predicted distribution with
a fixed prior strength. Both actions are scored with expected scaled
multiclass Brier loss against the scoring panel. This tests uncertainty about
the distribution of judgments under the ChaosNLI protocol.

## 3. Compare decision policies

Each report includes seven feature sets, a prediction-only baseline and an
observed best-action diagnostic without cost or a budget. Compare confidence
plus sensitivity (`sensitivity`) against `eu`, `au`, and `joint`, looking at
realized loss, spending and action counts. The `budget` is a batch spending cap,
while `--cost` is the price of one intervention in the same units as task loss.
Defaults differ by task because changing one prediction in WiCE and changing a
probability distribution in ChaosNLI have different effects on loss.

Use `--include-decisions` for per-case actions. Record a range of costs and
budgets before comparing models. Use `--seed` to rerun the analysis with
different base bootstraps and, for ChaosNLI, different premise and vote splits.
Report the baseline differences even if adding the scores yields no improvement.

## Use your own model or retrieval outputs

Both research commands accept `--records-dir`. This exports the development
and test cases in the same schema used by the existing decision evaluator.
Replace the uncertainty features and observed losses with your model's
pre-intervention scores and the losses you measure after each feasible action.
For WiCE, keep the same claim IDs and test split across models. A stronger
entailment model can score the initial and revised evidence before the policy
is fitted.

```bash
python -m credence_decisions --input outputs/wice-oracle-records/policy-fit.jsonl \\
  --test-input outputs/wice-oracle-records/policy-test.jsonl --cost retrieve=0.02 \\
  --budgets 0 0.5 1 2 --output outputs/wice-policy-replay.json
```

Use the [AmbigQA loader](README.md#load-ambigqa-for-a-qa-experiment) for the QA
pipeline pilot. The dataset files are fetched separately from this codebase.
