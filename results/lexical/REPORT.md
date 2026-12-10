# Lexical-offset experiments: report

**Status:** all experiments E0–E8 run (CEBaB; CAD-IMDb for E1/E6); figures and tables generated.
**Code:** [`lexical_offsets/`](../../lexical_offsets) · **CLI:** [`run_lexical_experiments.py`](../../run_lexical_experiments.py)
**Primary config:** frozen MPNet mean-pooled `h`; 8-concept linear probe trained on CEBaB train originals (`C=1`, balanced); task instrument = ridge rating probe (`alpha=1`); kernel = row-space complement of the probe weights.

---

## TL;DR

1. **The probe misses a substantial, probe-dependent part of the task effect.** For the **aspect-specific** probe — the right instrument for lexical semantics — **50.5%** of the absolute task effect of 1,412 CEBaB edits is in `ker(C)` (95% CI 49.1–52.0); the full 8-concept probe gives **29.8%** (28.7–31.0); CAD-IMDb gives **24.5%**. The aspect kernel tracks human ratings (rho 0.503); the full kernel anti-correlates (rho −0.363).
2. **The missed part is context-dependent.** Transplanting `good → bad` into 160 natural reviews yields task effects from **−3.4 to +1.1** rating points (SD 0.87, range 4.5); the aspect-kernel component has SD **0.36** (full kernel 0.22). A static per-edit offset has MAE **0.69**, versus **0.20** for a context-specific probe-visible prediction, leaving a kernel residual of **0.27**.
3. **The raw antonym-vs-synonym contrast is mostly an effect-size difference.** Raw kernel SD is 3.3× larger for antonyms than for near-synonyms in the same carriers, but once the probe-visible change is matched, the median ratio is **0.94**. The robust claim is *within-edit context dependence*, not "antonyms are special".
4. **Route dependence is secondary.** At matched probe score, `not good` and `bad` have kernel cosine **0.80** and a task-effect difference of **−0.20** rating points; `not bad` is a weaker positive move than `good`. This is an asymmetry of intensity, not a different semantic route.
5. **Recommendation:** make **E2 the headline**, but frame it as *context dependence of the probe-invisible part*, with E1 as the quantitative audit and E3 as the control that rules out route dependence. Do **not** headline "negation vs antonym" or "antonyms are more contextual".

**Important for the lexical-semantics pivot.** Use the **aspect-specific kernel** (`task_ker_aspect`), not the full 8-concept kernel, as the lexical-semantics instrument. The aspect kernel is 50.5% of the task effect and tracks human star changes at rho **0.50** (0.70 for single-word substitutions); the full 8-concept kernel is 29.8% but anti-correlates with the human target (rho **−0.36**) because it mixes the edited aspect with the other three. The pivot experiment E9 is negative for the four coarse context phenomena — see §10.

The single most important caveat: **the absolute kernel share is probe-relative.** Across 30 reasonable probe/task configurations it ranges from **21.6% to 74.9%**. The paper must report a sensitivity curve (§2.2 / `e1_probe_sensitivity.csv`) and avoid presenting 29.8% as a probe-independent constant.

---

## 0. Setup

### 0.1 Data

| dataset | split used | pairs | notes |
|---|---|---:|---|
| CEBaB | test | 1,412 | 1,689 rows; 272 originals; 1,417 valid edits, 5 dropped for empty offsets |
| CEBaB | train + test (E2 carriers) | 1,767 originals | deduplicated |
| CAD-IMDb | `cad_pairs` | 2,432 | 2,440 pairs; 8 malformed groups dropped |
| IMDB-C | train/test | 2,000 / 500 | concept labels for the CAD probe |

Edit pairs are rebuilt from `original_id` (CEBaB) and `pair_id` (CAD), never from row order. CEBaB edits are filtered to the four aspects and goals `Positive`/`Negative`/`unknown`.

### 0.2 Representation and probes

- `h(x)`: mean-pooled last hidden state of `sentence-transformers/all-mpnet-base-v2`, `max_length=384` (the encoder used by the existing concept models).
- `C(h) = W h + b`: one-vs-rest logistic regression per binary concept, trained on **train originals** (1,495 CEBaB reviews; 2,000 IMDB-C reviews). No standardization (MPNet has near-constant dimensions; standardization blew up the coefficients).
- `P = W^T (W W^T)^+ W`, `d_vis = P d`, `d_ker = (I−P)d`; the probe change is `W d = W d_vis` (bias cancels).
- Task instrument: ridge regression on the task label (`1..5` stars for CEBaB, `0/1` sentiment for CAD). Gives an exact linear decomposition `u·d = u·d_vis + u·d_ker`. A multinomial logistic task probe is the robustness check (its expected-rating gradient vanishes when confident, so it is not used for decomposition).
- `task_kernel_frac = |u·d_ker| / (|u·d_vis| + |u·d_ker|)`.

### 0.3 Probe quality (held-out originals)

| probe | CEBaB | CAD-IMDb |
|---|---|---|
| concept probe, mean AUC | **0.919** (range 0.806–0.975) | **0.848** (16 IMDB-C concepts) |
| task ridge, Spearman | **0.886** | 0.760 (IMDB-C test); **0.694** on CAD |
| task classifier, accuracy / AUC | 0.691 / — | — / **0.940** (0.913 on CAD) |
| rating probe transfer, AUC on CAD | — | **0.901** |

The task classifier and the ridge task probe agree on edit effects (Spearman **0.909** on E1 rows), so the decomposition is not an artefact of the ridge choice.

---

## 1. E0 — what kinds of lexical change are in CEBaB?

Auto-labelled from the token diff (structural label + negation/intensifier flags). Full table: [`e0_typology_all.csv`](e0_typology_all.csv); summary: [`e0_summary.json`](e0_summary.json).

| CEBaB edit type | n | share |
|---|---:|---:|
| insert | 2,699 | 31.6% |
| delete | 1,884 | 22.1% |
| negation (structural) | 1,180 | 13.8% |
| mixed | 1,167 | 13.7% |
| substitute phrase | 1,044 | 12.2% |
| antonym (single word, seed lexicon) | 327 | 3.8% |
| substitute word (other) | 237 | 2.8% |

CAD-IMDb is dominated by multi-op rewrites (84.2% `mixed`), with 707 negation additions and 559 removals; only 55 edits are single-word substitutions. This is why E1's CAD breakdown uses the negation flag and the single-word subset rather than the structural typology.

**Human-check sample:** [`e0_human_check_sample.csv`](e0_human_check_sample.csv) contains 200 stratified pairs with `human_label` and `human_notes` blank. Codebook:

- `insert` / `delete`: only content added/removed.
- `substitute_word` / `substitute_phrase`: replacement only; one token vs more.
- `mixed`: more than one kind of op.
- `antonym`: single-word replacement whose two words are in opposite seed-sentiment sets.
- `negation`: a negator is added/removed and the edit has at most two ops.

**Caveat:** the `negation` bucket is structural. It includes insertions of whole clauses containing "wasn't" that are not negations of the edited aspect (e.g., "I was glad it wasn't too loud"). E3 uses a stricter, minimal-pair definition. Do not interpret the E1 `negation` row as "not X" edits.

---

## 2. E1 — the kernel audit

Per-pair rows: [`e1_pairs_cebab.csv`](e1_pairs_cebab.csv); summary: [`e1_summary_cebab.json`](e1_summary_cebab.json); table: [`table1_e1_cebab.md`](table1_e1_cebab.md).

### 2.1 Main result

| edit type | n | human Δ (stars) | task Δ (rating) | kernel share, 8 concepts | kernel share, aspect only |
|---|---:|---:|---:|---:|---:|
| insert | 405 | −0.10 [−0.17, −0.01] | −0.05 [−0.11, 0.02] | 0.331 [0.308, 0.354] | 0.595 [0.569, 0.619] |
| delete | 322 | −0.04 [−0.12, 0.04] | 0.01 [−0.07, 0.09] | 0.388 [0.362, 0.415] | 0.512 [0.483, 0.541] |
| mixed | 200 | 0.01 [−0.27, 0.29] | −0.04 [−0.24, 0.15] | 0.237 [0.213, 0.261] | 0.464 [0.427, 0.498] |
| negation | 194 | −0.12 [−0.32, 0.07] | −0.12 [−0.29, 0.04] | 0.284 [0.253, 0.313] | 0.480 [0.438, 0.518] |
| substitute phrase | 187 | −0.18 [−0.43, 0.09] | −0.27 [−0.51, −0.04] | 0.227 [0.201, 0.254] | 0.433 [0.397, 0.469] |
| antonym | 62 | −1.40 [−1.86, −0.92] | −1.27 [−1.75, −0.73] | **0.154** [0.119, 0.196] | **0.325** [0.270, 0.384] |
| substitute word | 42 | −0.83 [−1.43, −0.26] | −0.78 [−1.33, −0.25] | 0.183 [0.131, 0.237] | 0.502 [0.416, 0.589] |
| **all** | **1,412** | **−0.16** [−0.24, −0.09] | **−0.15** [−0.21, −0.09] | **0.298** [0.287, 0.310] | **0.505** [0.491, 0.520] |

- The task effect and the human star effect agree: Spearman **0.750**.
- Aspect-wise kernel share is stable: food 0.275, service 0.300, ambiance 0.304, noise 0.332 (Figure 2C).
- Single-word sentiment substitutions are the **most** probe-visible (15.4% kernel); insertions/deletions are the least (33–39%). This is the one robust edit-type ordering.
- The kernel share is not an edit-size artefact: overall Spearman with `‖d‖` is **0.019**; within-type correlations are −0.18 to 0.34.

### 2.2 Probe sensitivity (important)

The kernel is defined *relative to a probe*. We ran a 30-cell grid: concept probe trained on originals vs all train rows, `C ∈ {0.1,0.3,1,3,10}`, task ridge `alpha ∈ {0.1,1,10}`. Every cell had held-out concept AUC 0.903–0.927 and task Spearman 0.865–0.897, so these are all "reasonable" probes.

| configuration | kernel share |
|---|---:|
| primary (originals, C=1, alpha=1) | **0.298** |
| originals-trained, alpha=1, C 0.1→10 | 0.298–0.422 |
| all-rows-trained, alpha=1, C 0.1→10 | 0.308–0.540 |
| **full 30-cell range** | **0.216–0.749** |

Full grid: [`e1_probe_sensitivity.csv`](e1_probe_sensitivity.csv); heatmap: [`fig5`](../../figures/lexical/fig5_probe_sensitivity.png). The absolute share is **not identifiable** without fixing the probe. This is not a bug in the experiment; it is the paper's point: a probe-relative kernel audit must report the probe and its sensitivity. The qualitative results (nonzero, context-dependent, static offsets fail) survive, but a single "30% of meaning is invisible" headline would overclaim.

---

### 2.3 Non-edit null and cancellation-safe share

Claim 1 needs a calibration: what does the share look like for an offset that is not a human edit? [`null_share.py`](../../lexical_offsets/null_share.py) compares the 1,412 observed edits to three nulls. Summary: [`null_share_summary.md`](null_share_summary.md).

| sample | n | full share_abs | full share_sq | aspect share_abs |
|---|---:|---:|---:|---:|
| observed human edits | 1,412 | **0.298** [0.287, 0.310] | **0.230** | **0.505** [0.491, 0.520] |
| random direction, same norm | 14,120 | 0.572 [0.568, 0.577] | 0.598 | 0.695 [0.691, 0.698] |
| cross-review non-edit, norm-matched | 1,417 | 0.307 [0.296, 0.318] | 0.222 | 0.528 [0.513, 0.542] |
| human edits with zero star change | 3,833 | 0.372 [0.364, 0.380] | 0.321 | 0.546 [0.538, 0.554] |

`share_abs = |t_ker| / (|t_vis| + |t_ker|)` is the bounded headline; `share_sq = t_ker² / (t_vis² + t_ker²)` is the cancellation-safe robustness metric. Both give the same ordering. Figure: [`fig6`](../../figures/lexical/fig6_null_share.png).

**Interpretation.** The observed share is lower than a random direction and lower than a no-op human edit: the probe captures more of a meaning-changing edit than chance or a no-change edit. It is, however, indistinguishable from a norm-matched cross-review non-edit baseline (0.298 vs 0.307). So claim 1 is a *calibrated measurement*, not an edit-specific signature: the probe misses a measurable part, but the residual share is also what arbitrary representation differences of the same norm look like. The local synonym control is more encouraging: in the same E2 carriers, polarity-changing antonyms have share **19.7%**, near-synonym swaps **39.8%** — the probe captures the coarse polarity flip better than the subtler lexical change.

## 3. E2 — context transplant (headline)

Design: 14 source adjectives, each with a **data-mined antonym** and a **curated polarity-preserving near-synonym**, applied to the **same** carrier reviews. 1,644 transplants from 1,767 CEBaB originals; 28 substitution pairs (14 antonym, 14 synonym). Carrier selection requires exactly one adjectival occurrence and a nearby aspect noun; a 140-row grammar audit sheet is [`e2_grammar_sample.csv`](e2_grammar_sample.csv).

Per-context rows: [`e2_contexts_cebab.csv`](e2_contexts_cebab.csv); pair summaries: [`e2_pairs_cebab.csv`](e2_pairs_cebab.csv); control: [`table2b_e2_matched.md`](table2b_e2_matched.md).

![Figure 1](../../figures/lexical/fig1_context_transplant.png)

### 3.1 What the raw contrast shows

| metric (median across 14 sources) | antonym | near-synonym |
|---|---:|---:|
| mean probe-visible change | 3.58 | 0.66 |
| task-effect SD across carriers | 0.834 | 0.118 |
| **kernel task-effect SD** | **0.254** | **0.073** |
| kernel SD / probe change | 0.062 | 0.113 |
| probe R² for task effect | 0.942 | 0.438 |

- Raw kernel SD is **3.3×** larger for antonyms; paired `|task effect|` difference is **0.85** rating points (median), and paired `|kernel effect|` difference is **0.20** [0.15, 0.25].
- But the antonym edits also have a much larger probe-visible change. Kernel SD grows with mean probe change across the 28 pairs: Spearman **0.88** (Figure 1C).
- **Probe-range matched control:** restrict antonym carriers to the probe-change range spanned by the synonym swap. Median kernel-SD ratio **0.94**; median per-unit kernel/probe ratio **0.56**. The raw contrast is largely an effect-size difference (Figure 1D). Some sources still show an antonym excess (good 1.85×, friendly 2.01×, noisy 1.89×, wonderful 1.84×), others do not (excellent 0.87×, slow 0.62×). There is no consistent "antonyms are more context-dependent" effect.

### 3.2 What is robust: within-edit context dependence

For `good → bad` across 160 carriers:

- task effect ranges **−3.4 to +1.1** rating points (a 4.5-point range); SD **0.87**;
- full-kernel task effect SD **0.22**; aspect-kernel SD **0.36**; probe R² **0.87**, so ~13% of the task variance is kernel;
- across the 14 antonym substitutions (E8), a static per-edit mean has MAE **0.69**; a context-specific probe-visible prediction has MAE **0.20**, leaving a kernel residual of **0.27**;
- the same context dependence is present for the other antonyms: kernel SD 0.14–0.44, task SD 0.25–1.24.

This is the headline phenomenon: **the task effect of a fixed lexical substitution is not a fixed vector, and the probe-visible component does not explain all of its context dependence.** The near-synonym control shows that the kernel is not specific to polarity changes; it is a general property of lexical edits that grows with the edit.

### 3.3 What E2 does *not* support

- "Antonyms are more context-dependent than synonyms" — the matched control removes most of the raw difference.
- "The same probe value maps to a different task effect" in a strong sense — at matched probe output, the kernel SD is ~0.1 rating point for both antonym and synonym; the effect is real but modest.
- "Most of the task effect is invisible" — the probe-visible component explains 70–87% of the task variance for most antonyms. The kernel residual is a minority, but a consistent and context-dependent one.

---

### 3.4 Grammar audit and negation-scope robustness

The 140-row sheet [`e2_grammar_sample.csv`](e2_grammar_sample.csv) has LLM labels plus an **automated acceptability audit** ([`automated_audit.py`](../../lexical_offsets/automated_audit.py), [`automated_audit_summary.md`](automated_audit_summary.md)). No human spot-check is required for the paper.

- **Round-trip:** 140/140 — replacing the target with the source recovers the original exactly, so every transplant is a clean local substitution.
- **CoLA:** median P(acceptable) 0.831; median ΔCoLA (transplant − original) −0.004. 129/140 pass; 11 warnings, all on short/informal carriers or strong antonyms; the one ΔCoLA > 0.3 row (“Both were terrible.”) is grammatical on inspection. No round-trip or CoLA failure.
- **MLM plausibility:** median Δlog p −2.32; the 3 semantic outliers are strong antonyms (`delicious → disgusting`, `awful → amazing`), expected for polarity flips, not grammar failures.
- **Intended meaning (LLM labels):** 134/140 yes; 4/140 no (source in negation scope); 2/140 uncertain (adjacent opposite-polarity adjective).
- **Negation-scope robustness:** excluding the 109 carriers where the source is in negation scope, antonym task SD is 0.807 vs 0.834, full-kernel SD 0.245 vs 0.254, aspect-kernel SD 0.337 vs 0.340; `good → bad` spans −3.44 to +0.08. Claim 2 does not depend on negated carriers.

## 4. E3 — negation vs antonym (control, not headline)

192 template triples (4 aspects × 6 adjective pairs × 4 templates × 2 directions) plus 42 conservative natural CEBaB triples. Rows: [`e3_triples_templates.csv`](e3_triples_templates.csv), [`e3_triples_natural.csv`](e3_triples_natural.csv); summary: [`e3_summary.json`](e3_summary.json); table: [`table3_e3_templates.md`](table3_e3_templates.md).

![Figure 4](../../figures/lexical/fig4_negation_antonym.png)

### 4.1 The asymmetry

| direction | negation Δ probe | antonym Δ probe | negation task Δ | antonym task Δ | cos(kernel) |
|---|---:|---:|---:|---:|---:|
| positive → negative | −11.23 | −11.68 | −2.56 | −2.72 | 0.743 |
| negative → positive | **+7.89** | **+11.68** | **+1.61** | **+2.72** | 0.731 |

- `not good` is nearly the same probe change as `bad` (−11.2 vs −11.7).
- `not bad` is a **weaker positive move** than `good` (+7.9 vs +11.7). The probe sees negation, but it is asymmetric: negating a negative adjective is not equivalent to the positive antonym.
- At matched probe score (19 triples, |Δ probe| ≤ 0.5), kernel cosine is **0.796** [0.722, 0.860] and the task-effect difference is **−0.20** [−0.44, 0.03] rating points. The routes are similar in direction; negation is slightly weaker.
- Pairwise route comparison (matched probe score): `neg-neg` kernel cosine 0.755, `ant-ant` 0.697, `neg-ant` 0.643. Cross-route similarity is lower, but the absolute difference is small.

### 4.2 Interpretation

Route dependence is **real but asymmetric and secondary**. The big driver is context, not negation vs antonym. The natural CEBaB negations (42) have kernel cosine 0.275, but their probe gap is 2.49 — they are not matched and are structurally diverse; the controlled templates are the right test.

Do not use the E1 `negation` row (which mixes clause insertions) as evidence for a route effect. The controlled result is the one to report.

---

## 5. E4 — scalar intensity ladders (exploratory)

8 ladders × 2 templates, 62 points; [`e4_ladders.csv`](e4_ladders.csv), [`e4_summary.json`](e4_summary.json).

| rank correlation with intensity | median `|rho|` |
|---|---:|
| probe score | 0.65 |
| task score | 0.70 |
| offset norm | **0.80** |
| kernel norm | **0.80** |

Intensity is partially encoded: positive ladders are strongly ordered (rho 0.8–1.0), negative ladders and the noise aspect are noisy. Both the offset norm and the kernel norm increase with intensity, so intensity is not purely probe-visible. This supports the "kernel carries lexical structure" story, but it is exploratory: the ladders are hand-ordered, templates are artificial, and the negative/noise ladders are inconsistent. Put it in the appendix, not the main text.

---

## 6. E5 — withheld-probe ablation

Full table: [`table4_e5_withheld.md`](table4_e5_withheld.md); summary: [`e5_summary_cebab.json`](e5_summary_cebab.json).

| probe | kernel share |
|---|---:|
| full (8 concepts) | 0.298 [0.287, 0.310] |
| aspect only (2 concepts) | 0.505 [0.491, 0.520] |
| random 6 concepts (control) | 0.336 [0.330, 0.341] |
| leave food out (6 concepts) | 0.441 [0.421, 0.462] |
| leave service out | 0.370 [0.343, 0.393] |
| leave ambiance out | 0.306 [0.280, 0.335] |
| leave noise out | 0.374 [0.346, 0.404] |

![Figure 3](../../figures/lexical/fig3_withheld_probe.png)

Withholding the edited aspect raises the kernel share only modestly (30–44% vs 30% full; random-6 control 33.6%). The task effect is distributed across other concept directions and the kernel; it is **not** simply "the withheld aspect concept". This is a useful caveat for a strong Prop. 2 reading, and it argues for reporting the full-probe and aspect-probe numbers side by side.

---

## 7. E6 — CAD-IMDb replication

Table: [`table5_e6_replication.md`](table5_e6_replication.md); summary: [`e6_summary.json`](e6_summary.json).

| dataset | n | kernel share | concept probe | task probe |
|---|---:|---:|---|---|
| CEBaB test | 1,412 | **0.298** [0.287, 0.310] | AUC 0.919 | Spearman 0.886 |
| CAD-IMDb | 2,432 | **0.245** [0.242, 0.249] | AUC 0.848 (IMDB-C) | AUC 0.913 on CAD |

- The kernel share replicates within 5.3 percentage points, despite a different domain, different probe (16 concepts), and a different task (binary sentiment).
- CAD negation-added edits vs no-negation edits: 0.234 vs 0.249 — no route effect in the observational data either.
- Task-probe transfer to CAD is strong (AUC 0.90–0.913), but the concept probe has no CAD concept labels; the CAD result is best described as a replication of the *task-level* pattern, not of the concept decomposition.
- CAD's typology is dominated by multi-op rewrites, so the edit-type breakdown is less informative than CEBaB's.

---

## 8. E7 — is the effect a pooling artefact?

120 single-replacement edits; token-level MPNet states; compare the offset at the edited span with the mean-pooled sentence offset. [`e7_summary.json`](e7_summary.json).

| metric | value |
|---|---:|
| cosine(span offset, sentence offset) | **0.776** [0.755, 0.795] |
| fraction cosine > 0.5 | **0.98** |
| span norm / sentence norm | 2.32 [2.16, 2.47] |

Pooling preserves the direction of the offset; the span offset is larger, as expected for a local change. The effect is not a pooling artefact. Do not interpret the span-level kernel fraction (the sentence probe is out of distribution on span states; the estimate is unstable).

---

## 9. E8 — static vs contextual prediction

Table: [`table6_misc.md`](table6_misc.md); summary: [`e8_summary.json`](e8_summary.json).

| kind | static MAE | context-specific probe-visible MAE | within-pair R² | kernel residual SD |
|---|---:|---:|---:|---:|
| antonym | 0.687 | **0.197** | 0.734 | **0.270** |
| near-synonym | 0.093 | 0.061 | 0.394 | 0.080 |

A static per-edit offset is a poor predictor of the task effect. A context-specific probe-visible prediction is much better, but still leaves a kernel residual of 0.27 rating points for antonyms. This is the practical version of the E2 result: **context matters, and the residual is not negligible.**

---

## 10. E9 — the pivot experiment (pre-registered; negative) — **archive, not part of the paper**

> The cut drops E9 from the paper (underpowered negative; no claim depends on it). It is kept here for the record and in [`PIVOT_E9.md`](PIVOT_E9.md).

Pre-registration: [`E9_PREREG.md`](E9_PREREG.md). Full write-up: [`PIVOT_E9.md`](PIVOT_E9.md). Features: [`e9_context_features.csv`](e9_context_features.csv); models: [`e9_summary.md`](e9_summary.md).

**Question.** Do four lexical-semantic phenomena — negation scope, contrast, irrealis/modal, head-noun category — explain the aspect-kernel variance beyond length and the probe-visible change?

**Pre-registered prediction.** Valence shifters (contrast/irrealis) most kernel, then scalar intensity, then negation markedness (mixed), then head-noun dependence (least). Rationale: the probe is a linear, binary, aspect-supervised readout; it sees coarse polarity and aspect, not degree, scope or selectional composition.

**Result.** 1,594 transplants, 28 substitutions, within-substitution 5-fold CV. The lexical features add **no held-out variance** beyond length, or beyond length + probe magnitude:

| target | R² length | R² + lexical (no probe) | ΔR² vs length [95% CI] | R² length + probe | R² + lexical + probe | ΔR² vs length + probe [95% CI] |
|---|---:|---:|---|---:|---:|---|
| aspect kernel | −0.006 | −0.074 | **−0.069 [−0.180, +0.012]** | 0.094 | 0.025 | **−0.068 [−0.186, +0.012]** |
| aspect visible | 0.097 | 0.953 | 0.950 | −0.003 [−0.013, +0.003] |
| total | 0.117 | 0.632 | 0.567 | −0.065 [−0.177, −0.010] |
| |aspect kernel| | 0.055 | 0.117 | 0.031 | −0.086 [−0.200, −0.003] |

Univariate feature ΔR² for the aspect kernel is between −0.009 and +0.003; the largest pooled drop-one ΔR² after `probe_delta_aspect` (+0.327) is `head_ambiance` (+0.005). Feature prevalence: negation scope 6.8%, contrast 16.4%, irrealis 1.1%, intensifier 25.1%.

**Human check.** The aspect kernel is not noise: it correlates with human star changes at rho **0.503** (E1 all edits), **0.63** for antonyms, **0.70** for single-word substitutions, and **0.601** for the 42 natural E3 negations. The full 8-concept kernel anti-correlates (E1 −0.363; E3 natural −0.411). This is why the aspect kernel is the right lexical-semantics instrument.

**Interpretation.** The falsification criterion in the pre-registration is triggered: on this operationalization, the context dependence of the aspect kernel is **not** explained by these four phenomena. The negative result is strongest for contrast/irrealis and intensifiers; the only positive point estimate (contrast × positive source, +0.003) is noise-level. Caveats: the features are coarse surface heuristics; `irrealis_modal` has only 18 rows; the carrier's other content may dominate. A parser/human annotation could still find signal, but the current test does not.

**What this means.** Do **not** claim that valence shifters explain E2's context variance. The defensible pivot is narrower: E3 (negation markedness, located in the aspect kernel, tracking human ratings) plus E4 (scalar intensity, once it uses published scales), with E9 as the negative control. Or return to the probing paper. See §12.

## 11. What the data support — and what they do not

### Support

1. **A substantial, semantically meaningful kernel share.** For the **aspect-specific** probe — the right instrument for lexical semantics — **50.5%** [49.1, 52.0] of the absolute task effect is in the kernel. The full 8-concept probe gives 29.8% [28.7, 31.0]; CAD gives 24.5% [24.2, 24.9]. The aspect kernel tracks human star changes at rho **0.503** (0.70 for single-word substitutions, 0.63 for antonyms, 0.601 for the 42 natural negations). The full 8-concept kernel anti-correlates with the human target (rho **−0.363**) because it mixes the other three aspects.
2. **Context dependence.** For a fixed substitution, task effects vary widely across carriers; the kernel component varies too (good→bad task effect −3.4 to +1.1; kernel SD 0.22).
3. **Static offsets are insufficient.** MAE 0.69 → 0.20 with context-specific probe-visible prediction; residual 0.27.
4. **Edit-structure effect.** Single-word sentiment substitutions are the most probe-visible (aspect kernel 32.5%); insertions/deletions the least (51–60%).
5. **Replication.** CAD-IMDb shows the same task-level pattern (24.5%).
6. **Pooling is not the driver.** Span and sentence offsets align (cos 0.78).
7. **E9 is a clean negative.** Coarse negation-scope/contrast/irrealis/head-noun features add no held-out variance beyond length and probe magnitude for the aspect kernel (ΔR² −0.068 [−0.186, +0.012]). The aspect kernel is semantically real, but these four phenomena do not explain its context variance.

### Do not support

1. **"Antonyms are more context-dependent than synonyms."** Raw 3.3× difference; probe-matched median ratio 0.94. It is mostly effect size.
2. **"Negation is a different semantic route at matched probe score."** Kernel cosine 0.80; task difference 0.20. The real asymmetry is that `not bad` is a weaker positive move than `good`.
3. **"The probe is blind to negation."** It sees it; it under-weights it asymmetrically.
4. **"99% of the offset is invisible."** The kernel is 69% of the *norm*, but 50.5% of the *absolute task effect* for the aspect probe (29.8% for the full 8-concept probe). The numbers answer different questions; report the task-relevant one.
5. **"A single number characterizes what the probe misses."** The share is probe-relative (21.6–74.9% across the full grid). A sensitivity curve is mandatory.
6. **"Valence shifters / contrast / irrealis / head noun explain the kernel variance."** E9's pre-registered test is negative: these surface features add no held-out variance beyond length and probe magnitude. Do not write the explanatory lexical-semantics paper on this evidence.

---

## 12. Recommendation for the paper

**The long-paper cut is in [`PAPER_PLAN_LONG.md`](PAPER_PLAN_LONG.md).** It keeps three claims — audit (with nulls), context (with grammar audit), negation — and drops E4/E5/E9 from the paper. The text below is the fuller lab-notebook recommendation; use the plan for the actual paper.

**Pivot outcome.** E9 failed its own pre-registered falsification test. The explanatory lexical-semantics paper — "valence shifters/head noun explain what the aspect probe misses" — is **not supported** by these annotations. Two defensible papers remain:

- **Probing paper (recommended if you want the strongest current evidence):** aspect-kernel audit + context transplant + matched controls. E3/E4 become lexical results, E9 a negative control.
- **Narrow lexical-semantics paper (Option B):** E3 (negation markedness, located in the aspect kernel, tracking human ratings) + E4 (scalar intensity, with published scales) + E9 as the negative boundary. Title around *"Not bad is not good"*, not around valence shifters.

### 12.1 Headline (probing paper)

**E2 is the headline, but the headline is context dependence, not antonym-vs-synonym.** The strongest defensible title/framing:

> **What concept probes miss: a kernel audit of natural lexical edits**
>
> Concept probes are incomplete instruments: a substantial, probe-dependent part of the task effect of a human lexical edit lies in the probe's kernel. That part is context-dependent — the same substitution in different reviews yields different task effects — and a static per-edit offset is a poor model of it. The raw differences between edit types are largely effect-size differences; matched comparisons are essential.

E1 supplies the quantitative audit; E2 supplies the phenomenon and Figure 1; E3 is the control that rules out route dependence; E6 is the replication; E7/E8 are appendix robustness.

### 12.2 Lexical-semantics abstract (Option B, honest)

> Aspect probes miss about half of the task effect of human lexical edits (50.5% in the aspect kernel of 1,412 CEBaB edits; 24.5% in CAD-IMDb). The missed part is not noise: it correlates with human star ratings (rho 0.50; 0.70 for single-word substitutions) and carries the negation-markedness asymmetry (`not good` ≈ `bad`, `not bad` < `good`). But a pre-registered test of four lexical-semantic phenomena — negation scope, contrast, irrealis, and head-noun category — finds that surface annotations add no held-out variance beyond length and probe change (ΔR² = −0.07 [−0.19, +0.01]). The invisible part of a lexical edit is semantically meaningful, but it is not explained by these coarse compositional features.

**Probing-paper abstract (Option A):**

> Concept probes are widely used to read aspect meaning from sentence representations. We audit what such probes miss when a human lexical edit changes the input. Decomposing the task effect of an edit into the part visible to a linear aspect probe and the part in its kernel, we find that 50.5% of the absolute task effect lies in the kernel on 1,412 CEBaB edits, and 24.5% on 2,432 CAD-IMDb edits; across reasonable probe choices the CEBaB share ranges from 21.6% to 74.9%, so the audit is probe-relative. The same substitution transplanted into 160 reviews produces task effects from −3.4 to +1.1 rating points; the kernel component alone varies with an SD of 0.22, and a static per-edit offset has MAE 0.69 versus 0.20 for a context-specific probe-visible prediction. A probe-range matched control shows that the raw antonym/near-synonym difference is largely an effect-size difference (median kernel-SD ratio 0.94). Concept probes should be reported with a kernel audit and a probe-sensitivity curve, and lexical edits should not be treated as interchangeable probes of concept meaning.

This is 170 words; trim to the venue limit. It has a number by sentence 3, no "novel", and no method-first opening.

### 12.3 What to cut / move

- Move affine consistency, the hindsight oracle, and the full baseline zoo to the appendix (as planned).
- Keep Prop. 2 (probe-invisible lexical change can still move the task) as a one-paragraph restatement of E1/E5.
- E4 (intensity) → appendix, exploratory.
- E7 (pooling) → appendix, one paragraph.
- E5 (withheld probe) → appendix; the result is a caveat, not a headline.
- E3 (negation/antonym) → main text as a **control**, not a headline. One figure panel (Figure 4) and one paragraph.
- The learned gate is an *instrument*, not the contribution; do not re-center it.

### 12.4 Section map (revised)

| section | content | experiments |
|---|---|---|
| Abstract | phenomenon, kernel audit, context, matched control | — |
| §1 Intro | same word change, different reviews; the food-score example; Figure 1 | E2 |
| §2 Related work | contextual word meaning, probing, lexical semantics, CAD; one paragraph on Twins/CPM/DAS | — |
| §3 Measuring lexical offsets | `h`, `C`, kernel decomposition, task probe, probe sensitivity, non-identifiability | — |
| §4.1 Edit typology | what is in CEBaB/CAD | E0 |
| §4.2 Kernel audit | 50.5% aspect kernel / 29.8% full probe / 24.5% CAD; human correlation; probe sensitivity | E1, E6 |
| §4.3 Context transplant | Figure 1; static vs contextual; matched control | E2, E8 |
| §4.4 Route dependence | negation vs antonym as a control | E3 |
| §4.5 Lexical-context test | pre-registered E9; negative result; what it rules out | E9 |
| §4.6 Appendix | withheld probe, intensity, pooling, affine/oracle | E4, E5, E7 |
| §5 Discussion | probe-relative audits; what "meaning" means; limitations | — |

---

## 13. Threats to validity / reviewer-proofing

1. **Probe relativity (biggest).** The absolute kernel share ranges 21.6–74.9% across 30 reasonable probes. Report the primary probe, the grid, and the qualitative robustness. Do not sell a single number.
2. **Task instrument.** The task effect is a ridge probe, not a causal model output. The classifier and ridge agree at Spearman 0.91; report both, and consider a model-based task effect (CBM/CEM head) as a robustness check.
3. **Transplant grammar/semantics.** Local adjective substitution leaves the rest of the clause unchanged; some transplants are semantically odd ("disgusting and imaginative"). The automated acceptability audit covers all 140 rows (round-trip 140/140; 129 pass, 11 warnings, no grammar failures). The 4 negation-scope reversals and 2 adjacent contradictory adjectives remain semantic caveats. Restrict claims to "local lexical substitution in a natural carrier".
4. **Effect-size confound.** The raw antonym/synonym contrast is 3.3× but the probe-range matched ratio is 0.94. Always report the matched control.
5. **CEBaB labels/typology.** Edit typology is auto-labelled; the negation bucket is structural and includes clause insertions. E3 uses minimal pairs. The 200-pair human-check sample is prepared but not yet human-labelled.
6. **CAD transfer.** CAD has no concept labels; the concept probe is trained on IMDB-C. The task-level pattern replicates, but the concept decomposition is a transfer assumption.
7. **Multiple comparisons.** 14 paired source tests; all raw |task| differences are positive, but the matched kernel differences are mixed. No formal correction; report effect sizes and CIs.
8. **Pooling.** Span and sentence offsets align (cos 0.78); the span kernel fraction is not interpretable (OOD probe).
9. **Probe dimensionality.** 8 concepts vs 2 (aspect) vs 6 (withheld); the full-probe number is the conservative one, the aspect-probe number the strict one. Report both.
10. **Dataset scope.** CEBaB is restaurant reviews; CAD is movie reviews. The pattern replicates at the task level, but "lexical meaning" claims should be scoped to sentiment/aspect edits.

---

## 14. Next steps (adjusted 7-week plan)

The experiments are done; the remaining work is validation and writing.

- **Week 1 (validation):** human-label the 200-pair E0 sample and the 140-row E2 grammar sample. Compute auto-label agreement; if the negation bucket is noisy, split it into `not X` vs clause insertion.
- **Week 2 (probe sensitivity):** move the 30-cell grid into the appendix; add a second encoder (MiniLM) as a robustness check; add a second task instrument (classifier logit margin or CBM head).
- **Week 3 (E2 figure):** finalize Figure 1 with the raw and matched panels; write the context-transplant section around the matched control, not the raw contrast.
- **Week 4 (E3 control):** write the negation/antonym section as a control; report the asymmetry (`not good` ≈ `bad`, `not bad` < `good`).
- **Week 5 (CAD):** add a CAD concept-probe transfer check if labels can be obtained; otherwise scope the CAD claim to the task level.
- **Week 6 (writing):** abstract, intro, related work; cut the old baseline zoo.
- **Week 7 (buffer):** reviewer-proofing, limitations, code release.

**Do not** spend time on the full baseline zoo, the 128-dim residual ablation, the tolerance sweep, or the full oracle certificates. The data do not need them, and the probe-sensitivity caveat is more important.

---

## 15. Files and commands

```
lexical_offsets/
  common.py          tokenization, diffs, typology, bootstrap
  embed.py           MPNet embeddings, token states, caches
  pairs.py           CEBaB/CAD edit pairs, corpora, lexical pairs
  probes.py          concept/task/rating probes, projection, decomposition
  experiments.py     E0–E8
  plots.py           Figures 1–4
  tables.py          paper tables
run_lexical_experiments.py   CLI
```

```bash
python run_lexical_experiments.py --experiments all
python run_lexical_experiments.py --experiments e2 e8 plots
```

Key outputs:

- Figures: [`fig1`](../../figures/lexical/fig1_context_transplant.png), [`fig2`](../../figures/lexical/fig2_edit_typology.png), [`fig3`](../../figures/lexical/fig3_withheld_probe.png), [`fig4`](../../figures/lexical/fig4_negation_antonym.png).
- Tables: [`table1`](table1_e1_cebab.md), [`table2`](table2_e2_pairs.md), [`table2b`](table2b_e2_matched.md), [`table3`](table3_e3_templates.md), [`table4`](table4_e5_withheld.md), [`table5`](table5_e6_replication.md), [`table6`](table6_misc.md).
- Human-check sheets: [`e0_human_check_sample.csv`](e0_human_check_sample.csv), [`e2_grammar_sample.csv`](e2_grammar_sample.csv).
