# Long paper plan: audit → context → negation

Decision: **long paper**, three claims, one main experiment + one control each.

## The three claims

### Claim 1 — Concept probes miss a measurable part of what a lexical edit does

**Main:** E1 kernel audit on 1,412 CEBaB edits, full 8-concept probe:
**29.8%** [28.7, 31.0] of the absolute task effect is in `ker(C)`.
**Replication row:** CAD-IMDb **24.5%** [24.2, 24.9] (E6).
**Sensitivity figure:** 30-cell probe/task grid, 21.6–74.9%.

**New controls (this revision):**

- **Non-edit nulls** (`null_share.py`, [`null_share_summary.md`](null_share_summary.md)):
  - random direction, same norm: **57.2%**
  - human no-op edits (zero star change): **37.2%**
  - norm-matched cross-review non-edit: **30.7%**
  - observed human edits: **29.8%**
- **Cancellation-safe share:** `share_sq = t_ker² / (t_vis² + t_ker²)`; observed **0.230**, same ordering as `share_abs` (random 0.598, no-op 0.321, cross 0.222). The headline `share_abs` is bounded; `share_sq` is the robustness metric.
- **Local synonym control:** in the same carriers, polarity-changing antonyms have share **19.7%**, near-synonym swaps **39.8%**. The probe captures the coarse polarity flip better than the subtler lexical change.

**Wording for the paper:** the share is not a trivial geometry (lower than random/no-op/synonym), but it is not unique to edits (similar to a norm-matched cross-review baseline). Claim 1 is a measurement with a calibration, not a claim that every edit has a special kernel signature.

### Claim 2 — That missed part depends on context

**Main:** E2 transplant, 1,644 carriers, 28 substitutions, with the probe-range matched control.
- `good → bad`: task effect −3.4 to +1.1 rating points (SD 0.87); aspect-kernel SD **0.36**.
- Raw antonym vs synonym kernel SD 3.3×; matched ratio **0.94** (effect size).
- E8 folded in: static offset MAE **0.69** vs context-specific **0.20**; kernel residual **0.27**.

**New controls (this revision):**

- **Automated acceptability audit** ([`automated_audit_summary.md`](automated_audit_summary.md)): 140/140 round-trip; 129/140 pass, 11 warnings (short/informal carriers, strong antonyms); no grammar failures. The screen replaces a human spot-check. 4/140 negation-scope reversals and 2/140 adjacent contradictory adjectives remain semantic caveats (LLM labels).
- **Negation-scope robustness:** excluding the 109 carriers where the source is in negation scope, antonym task SD 0.807 vs 0.834, kernel SD 0.245 vs 0.254, aspect-kernel SD 0.337 vs 0.340; `good → bad` range −3.44 to +0.08. The claim does not depend on negated carriers.
- **Figure 1:** four panels — kernel cloud, probe-visible vs task effect, kernel SD vs probe change, probe-range matched control; plus the task-effect histogram.

### Claim 3 — Negation is asymmetric

**Main:** E3 template triples (192 triples, 24 adjective pairs, 4 aspects, 4 templates, 2 directions).
- `not good` ≈ `bad`: probe change −11.2 vs −11.7; task −2.56 vs −2.72.
- `not bad` < `good`: probe change +7.9 vs +11.7; task +1.61 vs +2.72.
- At matched probe score: kernel cosine **0.80**; task difference **−0.20** [−0.44, +0.03].
- Human check (optional, not a claim): natural CEBaB negations task-human 0.74; aspect-kernel-human 0.60.

## Section map

| section | content | experiments |
|---|---|---|
| Abstract | three claims, one number each | — |
| §1 Intro | same word change, different reviews; the three claims | — |
| §2 Related work | Horn/Colston on negation; Polanyi & Zaenen on valence shifters; scalar adjectives; CPM/DAS/ReNeLL; CAD | — |
| §3 Measuring lexical offsets | `h`, `C`, kernel decomposition, task probe, cancellation-safe share, nulls | — |
| §4.1 Claim 1 | full-probe audit, CAD row, nulls, synonym control, sensitivity figure | E1, E6, null |
| §4.2 Claim 2 | transplant, matched control, static vs contextual, grammar audit, negation-scope robustness | E2, E8 |
| §4.3 Claim 3 | negation asymmetry | E3 |
| §5 Discussion | what the kernel is and is not; probe-relative audits; limitations | — |
| Appendix A | E0 dataset table | E0 |
| Appendix B | probe-sensitivity grid | E1s |
| Appendix C | one sentence on pooling (cos 0.78) | E7 |
| Appendix D | dropped experiments: E4, E5, E9 | — |

## Drop from the paper

- **E4 intensity**: exploratory, hand-made ladders.
- **E5 withheld probe**: caveat, not a claim.
- **E7 pooling**: one sentence only.
- **E9 and power/ICC**: underpowered negative; archive in [`PIVOT_E9.md`](PIVOT_E9.md), not the paper.
- **"Aspect kernel tracks humans"**: dropped as a claim (it is a decomposition-dependent observation; see [`REPORT.md`](REPORT.md) §11).
- **Aspect-only probe as headline**: use the full-probe 29.8%; aspect numbers go to robustness/appendix.
- **200-pair E0 human check**: the typology is a dataset table, not a claim.
- **Second encoder, CBM head, human rating study**: future work.
- **Learned gate, affine consistency, oracle, baseline zoo**: off the paper entirely.

## Abstract draft (long paper)

> Concept probes are widely used to read aspect meaning from sentence representations. We show that a linear aspect probe misses a measurable part of what a human lexical edit does: 29.8% of the task effect lies in the probe kernel on 1,412 CEBaB edits, and 24.5% on 2,432 CAD-IMDb edits. The share is not a trivial geometry—it is lower than a random direction (57.2%) or a no-op edit (37.2%) and lower than a near-synonym swap in the same carriers (39.8% vs 19.7% for polarity-changing antonyms)—but it is similar to a norm-matched cross-review baseline (30.7%), so we treat it as a calibrated measurement rather than an edit-specific signature. The missed part depends on context: transplanting the same substitution into 160 reviews produces task effects from −3.4 to +1.1 rating points, and a context-specific probe-visible prediction reduces MAE from 0.69 to 0.20 while leaving a 0.27 kernel residual. Finally, negation is asymmetric: *not good* is nearly *bad*, but *not bad* is a weaker positive move than *good*. Concept probes should be reported with a kernel audit and a non-edit calibration.

## What is still needed before submission

1. The automated acceptability audit replaces the human spot-check; optionally inspect the 11 warnings.
2. Decide whether to keep the cross-review null in the main text or appendix; it is the one result that weakens the "edit-specific" reading of claim 1.
3. Finalize Figure 1 with the four panels + histogram; move the null table to Appendix B.
4. Verify the full-probe share is the one used everywhere in the main text; aspect numbers only in robustness.
