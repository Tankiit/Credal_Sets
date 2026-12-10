# Paper notes: abstract, captions, and reviewer Q&A

These notes are derived from [`REPORT.md`](REPORT.md) and [`PIVOT_E9.md`](PIVOT_E9.md). They are meant to be copied into the paper draft, not read as a separate result.

---

## 2026-12-05 long-paper cut (use this)

The paper is **audit → context → negation**, three claims:

1. **Probes miss a measurable part** — 29.8% full-probe kernel share on 1,412 CEBaB edits; 24.5% CAD; probe-sensitivity 21.6–74.9%. Calibrated by non-edit nulls: random direction 57.2%, human no-op 37.2%, norm-matched cross-review 30.7%, observed 29.8%. The share is not trivial geometry, but it is similar to a cross-review baseline; wording must reflect that. Local synonym control: antonym share 19.7% vs near-synonym 39.8%.
2. **The missed part depends on context** — E2 transplant + matched control; `good → bad` task effect −3.4 to +1.1; static MAE 0.69 vs contextual 0.20, kernel residual 0.27. Automated acceptability audit: 140/140 round-trip, 129/140 pass, 11 warnings (short/informal carriers, strong antonyms), no grammar failures; no human spot-check. Excluding 109 negation-scope carriers leaves the result unchanged.
3. **Negation is asymmetric** — `not good` ≈ `bad` (−11.2 vs −11.7 logit; task −2.56 vs −2.72), `not bad` < `good` (+7.9 vs +11.7; task +1.61 vs +2.72); matched kernel cosine 0.80.

Full plan, section map, and long-paper abstract: [`PAPER_PLAN_LONG.md`](PAPER_PLAN_LONG.md). E4, E5, E9 are not in the paper. E7 is one sentence (cos 0.78).

---

## Archive note: E9 and the lexical-semantics pivot (not in the paper)

The pre-registered E9 test ([`E9_PREREG.md`](E9_PREREG.md)) asked whether negation scope, contrast, irrealis, intensifier and head-noun category explain aspect-kernel variance beyond length and probe change. The answer is **no**: within-substitution 5-fold CV gives ΔR² = **−0.069 [−0.180, +0.012]** against the pre-registered length-only baseline, and **−0.068 [−0.186, +0.012]** against length + probe magnitude, for the aspect kernel; univariate features are between −0.009 and +0.003; pooled drop-one ΔR² after `probe_delta_aspect` (+0.327) is at most +0.005. The falsification criterion is triggered.

This does **not** mean the aspect kernel is noise. It is semantically meaningful: the aspect kernel correlates with human star changes at rho **0.503** (0.70 for single-word substitutions; 0.601 for natural negations), while the full 8-concept kernel anti-correlates (rho **−0.363**). Use the **aspect kernel** for lexical semantics, not the full kernel.

**What this changes:**

- Do not write the explanatory paper "valence shifters/head noun explain what the probe misses." The data do not support it.
- The long-paper cut above keeps **E3** as the lexical result and drops **E4** and **E9** from the paper. E9 is archive only.
- The probing paper uses the **full-probe 29.8%** as the headline; aspect-kernel numbers are robustness/appendix.
- Everywhere below that says 29.8% is the **full 8-concept kernel**; for the lexical-semantics framing the primary number is **50.5%** (aspect kernel). The probe-sensitivity range 21.6–74.9% still applies.

**Option B abstract (narrow lexical semantics; recommended if you pivot):**

> Aspect probes miss about half of the task effect of human lexical edits (50.5% in the aspect kernel of 1,412 CEBaB edits; 24.5% in CAD-IMDb). The missed part is not noise: it correlates with human star ratings (rho 0.50; 0.70 for single-word substitutions) and carries the negation-markedness asymmetry (`not good` ≈ `bad`, `not bad` < `good`). But a pre-registered test of four lexical-semantic phenomena — negation scope, contrast, irrealis, and head-noun category — finds that surface annotations add no held-out variance beyond length and probe change (ΔR² = −0.07 [−0.19, +0.01]). The invisible part of a lexical edit is semantically meaningful, but it is not explained by these coarse compositional features.

**Title options:**

- *Not bad is not good: negation markedness in the kernel of aspect probes*
- *What aspect probes miss: the semantically meaningful kernel of lexical edits*
- *The probe-invisible part of a sentiment word is real, but not a simple valence-shifter effect*

---

## Option A abstract (probing paper; pre-E9)

> Concept probes are widely used to read aspect meaning from sentence representations. We audit what such probes miss when a human lexical edit changes the input. Decomposing the task effect of an edit into the part visible to a linear concept probe and the part in its kernel, we find that 29.8% of the absolute task effect lies in the kernel on 1,412 CEBaB edits, and 24.5% on 2,432 CAD-IMDb edits; across reasonable probe choices the CEBaB share ranges from 21.6% to 74.9%, so the audit is probe-relative. The same substitution transplanted into 160 reviews produces task effects from −3.4 to +1.1 rating points; the kernel component alone varies with an SD of 0.22, and a static per-edit offset has MAE 0.69 versus 0.20 for a context-specific probe-visible prediction. A probe-range matched control shows that the raw antonym/near-synonym difference is largely an effect-size difference (median kernel-SD ratio 0.94), and a controlled negation/antonym comparison shows route dependence is smaller than context dependence. Concept probes should be reported with a kernel audit and a probe-sensitivity curve, and lexical edits should not be treated as interchangeable probes of concept meaning.

**Why this version:** it opens on the phenomenon (probing), gives a number by sentence 3, says "audit" rather than "novel method", and pre-empts the two obvious reviewer objections (probe choice, effect size). The single-number alternative below is cleaner but overclaims.

## Option A alternative abstract (single number; riskier)

> Concept probes are often used to read aspect meaning from sentence representations. We show that human lexical edits move representations along directions a concept probe cannot see, and that these directions vary with context and edit type. Using 1,412 natural edits from CEBaB and 2,432 from CAD-IMDb, we find that 29.8% of the task-relevant offset lies in the probe's kernel, higher for insertions/deletions (33–39%) than for single-word antonym substitutions (15.4%). Transplanting the same substitution into 160 reviews, the kernel part of the task effect varies with an SD of 0.22 rating points — 3.3× the variation of a near-synonym swap in the same reviews. One implication is that concept probes should be reported with a kernel audit, and lexical edits are not interchangeable probes of concept meaning.

**Do not use this without the matched control.** The 3.3× raw contrast drops to 0.94× when the probe-visible change is matched. The single-number version also hides the 21.6–74.9% probe sensitivity.

---

## Figure 1 caption (draft)

> **Figure 1. The probe-invisible part of a lexical edit is context-dependent, but it scales with the edit and is not specific to antonyms.** (A) Kernel offsets `d_ker` for `good → bad` in 160 natural carrier reviews, projected onto their first two principal components; color is the task effect in rating points. (B) Probe-visible offset versus task effect for `good → bad` (antonym) and `good → great` (near-synonym) in the same carriers; points are individual transplants, lines are binned means ± 1 SD. (C) Kernel task-effect SD versus the mean probe-visible change for 28 substitution pairs; the kernel effect grows with the edit (Spearman 0.88). (D) Probe-range matched control: antonym carriers restricted to the probe-change range of the synonym swap; the median kernel-SD ratio is 0.94, so the raw antonym/near-synonym difference is largely an effect-size difference. (E) Distribution of the task effect for the same two substitutions; `good → bad` spans 4.5 rating points, while `good → great` is concentrated near zero.

## Table 1 caption (draft)

> **Table 1. The probe-invisible share depends on the kind of lexical edit.** Kernel share is `|u·d_ker| / (|u·d_vis| + |u·d_ker|)`, i.e. the fraction of the absolute task-probe effect carried by the component of the edit orthogonal to the concept probe. Brackets are 95% bootstrap CIs over edits. The 8-concept probe supervises all CEBaB aspects; the aspect-only probe supervises only the edited aspect's two coordinates. Single-word sentiment substitutions are the most probe-visible; insertions and deletions the least.

---

## Sentences to reuse

- **Intro, first paragraph:** "The same word change can mean different things in different reviews. Replacing *good* with *bad* in *the food was good* is a polarity flip; in *we had a good time* it is a comment on the evening; in *a good value* it is a comment on price. A concept probe that reads aspect sentiment will assign all three the same direction — if it reads them at all."
- **Results, E1:** "Across 1,412 CEBaB edits, 29.8% of the absolute task effect lies in the kernel of the 8-concept probe (95% CI 28.7–31.0). The share is not an edit-size artefact (Spearman with offset norm 0.02), but it is probe-relative: a 30-cell sensitivity grid spans 21.6–74.9%."
- **Results, E2:** "For a fixed substitution, the task effect is not a fixed vector. `good → bad` spans 4.5 rating points across 160 carriers; the kernel component alone varies with an SD of 0.22, and a static per-edit mean has MAE 0.69 versus 0.20 for a context-specific probe-visible prediction."
- **Results, E2 control:** "The raw antonym/near-synonym contrast is large (kernel SD 0.254 vs 0.073), but it is an effect-size difference: restricted to the synonym probe-change range, the median kernel-SD ratio is 0.94."
- **Results, E3:** "`not good` and `bad` are nearly interchangeable at the probe level (−11.2 vs −11.7 logits), but `not bad` is a weaker positive move than `good` (+7.9 vs +11.7). At matched probe score the kernel directions agree (cosine 0.80), so route dependence is an asymmetry of intensity, not a different semantic direction."
- **Limitations:** "The kernel is defined relative to one linear probe. We report a 30-cell probe/task sensitivity grid; the absolute share is probe-relative, and the paper's claims are about the existence and context dependence of the kernel component, not about a universal percentage."

---

## Reviewer Q&A (anticipated objections)

**Q1. The kernel of an 8-dimensional probe in 768 dimensions is huge; isn't 99% of any offset in it?**
A. The *norm* share is indeed large (~69% kernel), but that is not the quantity we report. We report the share of the *task-probe effect* carried by the kernel (`|u·d_ker| / (|u·d_vis| + |u·d_ker|)`), which is 29.8% for the primary probe. The task direction is aligned with concept directions; the kernel share is the meaningful, non-trivial quantity. We report both the norm share and the task share in the appendix.

**Q2. Isn't the antonym vs synonym difference just effect size?**
A. Yes, largely. That is why we report the probe-range matched control (median ratio 0.94) and the per-unit kernel/probe ratio (0.56). The robust claim is within-edit context dependence, not antonym specificity. We thank the reviewer for forcing this control.

**Q3. Why this probe? Why 8 concepts?**
A. The primary probe is fixed a priori: 8 binary CEBaB concepts, one-vs-rest logistic regression, `C=1`, trained on train originals. We report a 30-cell sensitivity grid over concept regularization, training split, and task-probe regularization (21.6–74.9%). We also report the aspect-only 2-concept probe (50.5%) and the withheld-probe ablation. The qualitative results do not depend on the exact probe.

**Q4. Why a ridge task probe rather than the model's task head?**
A. The ridge probe gives an exact additive decomposition of the task effect and is stable; a softmax classifier's expected-score gradient vanishes when the classifier is confident. The ridge probe and a multinomial task classifier agree on the edit effects at Spearman 0.91. A model-head robustness check is future work.

**Q5. Are the transplanted sentences grammatical?**
A. The carriers are natural CEBaB reviews with exactly one adjectival occurrence; the substitution is local. An automated acceptability audit covers all 140 rows: 140/140 round-trip, 129/140 pass, 11 warnings (short/informal carriers or strong antonyms), no grammar failures. The 4 negation-scope reversals and 2 adjacent contradictory adjectives remain semantic caveats. The claims are scoped to local lexical substitution in a natural carrier.

**Q6. Is CEBaB's human star effect reliable?**
A. It is noisy, but it is the benchmark's human target. The task-probe effect and the human star effect agree at Spearman 0.75. We use the human effect as an external check, not as the main dependent variable.

**Q7. Does CAD really replicate the concept decomposition?**
A. CAD has no concept labels. The task-level pattern replicates (24.5% kernel share, task-probe transfer AUC 0.90–0.913), but the concept probe is trained on IMDB-C and transferred. We describe CAD as a task-level replication, not a full concept-level replication.

**Q8. Is 30% practically significant?**
A. The kernel residual is 0.27 rating points for antonym edits, and a static per-edit mean has MAE 0.69 versus 0.20 for a context-specific prediction. A 0.27-point residual is ~7% of the 1–5 rating scale and ~32% of the mean absolute edit effect (0.85). It is large enough to change conclusions about whether a probe has "captured" an edit.

**Q9. Isn't the negation result just the E1 negation bucket (clause insertions)?**
A. No. E3 uses controlled minimal pairs and a conservative natural subset. The observational E1 negation bucket is explicitly flagged as structural and is not used for the route claim. The controlled result is the asymmetry: `not good` ≈ `bad`, `not bad` < `good`.

**Q10. Is the effect a pooling artefact?**
A. No. Token-level edited-span offsets align with mean-pooled sentence offsets (cosine 0.78; 98% > 0.5), and the span offset is larger, as expected for a local change. The span kernel fraction is not interpreted because the sentence probe is out of distribution on span states.

---

## What to do before submission

1. The 140-row E2 grammar sheet is covered by the automated audit; no human labeling required for the paper. The 200-pair E0 sample is dropped from the paper.
2. Add the 30-cell probe-sensitivity grid to the appendix (table + one paragraph).
3. Add a second encoder (MiniLM) and, if cheap, a model-head task effect as robustness.
4. Decide whether to report the primary 29.8% in the abstract with the 21.6–74.9% range, or to lead with the context result and put the number in the results.
5. Cut the old baseline zoo, the 128-dim residual ablation, the tolerance sweep, and the full oracle certificates.
