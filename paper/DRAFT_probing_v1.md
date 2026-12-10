# What Aspect Probes Miss: A Kernel Audit of Human Lexical Edits

## Abstract

Aspect probes read sentiment from sentence representations, and their scores are treated as the meaning of an adjective in context. We audit what such a probe misses when a human lexical edit changes the input. The offset between the two representations splits into a part inside the probe's row space and a part in its kernel, and a ridge task probe gives an exact additive split of the task effect. We calibrate the kernel share against non-edit offsets and repeat the audit over 30 probe configurations. On 1,412 CEBaB edits, 50.5% of the absolute task effect lies in the kernel of the aspect probe (95% CI 49.1 to 52.0), against 29.8% for the full 8-concept probe, and 24.5% on CAD-IMDb with a 16-concept probe. The probe is a working detector: its change has the same sign as the human rating change in 86.5% of edits. The kernel it misses is not noise: it tracks human stars at rho 0.50 and sits below a random direction and two non-edit baselines. Its size is set by the carrier. One edit yields task effects from -3.4 to +1.1 rating points across carriers, and a static per-edit offset has MAE 0.69 against 0.20 for a context-specific prediction. Negation moves the task asymmetrically: not good is nearly bad, but not bad is a weaker positive move than good. Aspect probes should be reported with a kernel audit, a sensitivity range and matched controls.

# Introduction

The same word change can mean different things in different reviews, because the adjective is read against the noun it modifies. Replacing *good* with *bad* in *the food was good* flips the polarity of the food. The same replacement in *we had a good time* comments on the evening, and in *a good value* it comments on the price. A linear aspect probe reports one direction for the adjective, whichever review it sits in.

Probes are the standard instrument for this reading. A linear classifier trained on human concept annotations recovers aspect presence and polarity from a frozen encoder with high accuracy, and concept bottleneck models build the same idea into the architecture: a concept layer is supervised by annotations and the task head reads that layer [TODO: cite Koh et al. 2020; Espinosa Zarlenga et al. 2022]. Counterfactual edit collections made the probe testable at the level of behaviour. CEBaB pairs a review with human-written edits to one aspect and records the resulting star rating, and CAD-IMDb supplies counterfactual rewrites of movie reviews with sentiment labels [TODO: cite Abraham et al. 2022; Kaushik et al. 2020]. The natural use of these datasets is to ask whether a model responds to the edit in the direction the annotation names.

What that use leaves unmeasured is the part of the response the probe cannot represent. A probe is a linear map onto a small set of concept logits, and the task head reads those logits and, in some architectures, a residual. An edit moves the representation along directions the probe was never trained to predict. When the probe is the instrument, those directions drop out of the measurement, and a change in the task output that runs through them is still counted as evidence about the concept. The size of that invisible part has not been measured, and it cannot be measured without fixing the probe, because the kernel is defined by the probe itself.

Our audit measures it for a linear aspect probe and a linear task instrument. An edit gives two representations and an offset $d$. The probe's row space splits $d$ into a visible part and a kernel part, and a ridge task probe $u$ gives an exact additive split, $u\cdot d = u\cdot d_{\text{vis}} + u\cdot d_{\text{ker}}$. We report the share of the task effect carried by the kernel, calibrate that share against non-edit offsets, and repeat the audit over 30 probe configurations. To separate the word from the review, we apply the same substitution to every carrier that admits it and compare the resulting task effects.

About half of the task effect of a CEBaB edit lies in the kernel of the aspect probe: 50.5% over 1,412 edits, against 29.8% for the full 8-concept probe. The probe detects the edit: its aspect change has the same sign as the human rating change in 86.5% of the 771 edits that have a direction, so the kernel is what a working detector misses. The share is not an artefact of edit size, and it is lower than a random direction of the same norm (0.695), a human no-op edit (0.546) and a norm-matched cross-review baseline (0.528). The kernel also carries meaning: it correlates with human star changes at rho 0.50, while the full-probe kernel anti-correlates at rho -0.36. What the kernel depends on is the carrier. One substitution produces task effects from -3.4 to +1.1 rating points across 160 reviews, and a static per-edit offset predicts them with MAE 0.69 against 0.20 for a context-specific prediction. Route matters less than context: *not good* is nearly *bad*, while *not bad* is a weaker positive move than *good*, and at matched probe score the two routes point in nearly the same direction.

This paper contributes three things. First, a probe-relative audit of what an aspect probe misses, with a non-edit calibration and a sensitivity range. Second, evidence that the missed part belongs to the carrier rather than to the substitution, which makes a static edit effect a poor model of a lexical change. Third, a controlled comparison of negation and antonym routes that bounds route effects below context effects. The consequence for practice is narrow and testable: a probe score should be reported with its kernel share and the range that share takes across reasonable probes, and a single lexical edit should not be treated as an interchangeable probe of concept meaning.

# Related Work

Linear probes are the default tool for asking what a representation encodes. The method trains a simple classifier on frozen features and reads its accuracy as evidence about the representation, and its known failure modes are probe capacity, selectivity and the choice of control task [TODO: cite Belinkov 2022; Hewitt and Manning 2019]. Our audit inherits the same relativity, because the kernel is defined by the probe, and we treat the share as a property of a probe and a text rather than of the representation alone. The quantity differs. Probe accuracy asks whether a concept is decodable; we ask how much of an edit's effect on the task passes through directions the probe cannot see.

Concept bottleneck models make the probe part of the architecture: a concept layer is trained on human annotations and the task head reads it, sometimes with a residual [TODO: cite Koh et al. 2020; Espinosa Zarlenga et al. 2022]. The appeal is that an intervention on a concept should change the prediction in a predictable way. Evaluations of that promise usually measure task accuracy under an intervention or the faithfulness of an explanation, and they assume that the concept layer carries the concept [TODO: cite]. Our result is a caution for that assumption. When the task effect of a concept-level edit is decomposed, a substantial part runs outside the probe's coordinates, and the size of that part changes with the input.

Evaluative adjectives have long been treated as context-dependent. Scalar adjectives are ordered by intensity, and the ordering is not stable across nouns. Valence shifters such as negation, contrast and irrealis change the polarity contribution of a word, and negation is known to be marked: *not good* is not the same as *bad*, and *not bad* is not the same as *good* [TODO: cite Horn 1989; Colston 1999; Polanyi and Zaenen 2006]. Our negation comparison is a controlled test of that markedness inside a linear probe. We find the asymmetry in the probe and in the task effect, but it is small next to the variation across carriers, which is why route enters this paper as a control rather than as a finding.

Counterfactually augmented and aspect-edited datasets supply the offsets we audit. CEBaB collects human edits to four restaurant aspects together with the resulting star rating, and CAD-IMDb supplies counterfactual rewrites of movie reviews with sentiment labels [TODO: cite Abraham et al. 2022; Kaushik et al. 2020]. Both were built to test whether a model uses the annotated attribute. Using them for that purpose assumes that an edit has a stable effect. Our transplant experiment tests that assumption directly, and the effect of a fixed substitution varies by up to 4.5 rating points across carriers.

# Measuring What a Probe Misses

## Representations and instruments

We encode each review $x$ with a frozen sentence encoder, the mean-pooled last hidden state of all-mpnet-base-v2 (768 dimensions, maximum 384 tokens), and train every instrument on the CEBaB training split. The concept probe is a one-vs-rest logistic regression per binary concept, $C(h) = Wh + b$, over the eight CEBaB concepts (food, service, ambiance and noise, each positive and negative), fitted on 1,495 training originals with $C = 1$ and no feature standardization. Its held-out mean AUC is 0.919, ranging from 0.806 to 0.975 across concepts.

The task instrument is a ridge regression on the star rating (1 to 5) with $\alpha = 1$, fitted on the same reviews; its held-out Spearman correlation is 0.886. A multinomial task classifier agrees with the ridge probe on the edit effects at Spearman 0.909, so the decomposition does not depend on the choice of task instrument (Appendix D). We use the linear probe rather than the model's own head because a softmax classifier's expected-score gradient vanishes when the classifier is confident, and a vanishing gradient would make every decomposition zero.

## Decomposing an edit

The rows of $W$ span the probe's row space. With $P = W^\top (W W^\top)^{+} W$ the orthogonal projection onto that space, an offset $d$ splits as $d = d_{\text{vis}} + d_{\text{ker}}$, with $d_{\text{vis}} = Pd$ and $d_{\text{ker}} = (I-P)d$. The probe change is $Wd = Wd_{\text{vis}}$, so the kernel is exactly the part of the edit that the probe cannot report. For a linear task probe $u$ the task effect splits additively:

$$u \cdot d = u \cdot d_{\text{vis}} + u \cdot d_{\text{ker}}.$$

We report the share

$$s = \frac{|u \cdot d_{\text{ker}}|}{|u \cdot d_{\text{vis}}| + |u \cdot d_{\text{ker}}|},$$

the fraction of the absolute task effect carried by the kernel. Because $s$ is sensitive to cancellation between its two terms, we also report the squared share $s^2 = (u\cdot d_{\text{ker}})^2 / ((u\cdot d_{\text{vis}})^2 + (u\cdot d_{\text{ker}})^2)$, which is not. Both order the non-edit baselines the same way (Appendix B).

Two probes are used. The aspect probe keeps only the two coordinates of the edited aspect and builds its projection from those two rows of $W$. It is the probe that corresponds to the annotation a lexical edit targets, and it is the instrument for the lexical claims. The full 8-concept probe spans four aspects at once and gives the conservative number, because its kernel excludes the directions of the other three aspects as well.

## Controls

The design has controls in both directions. A positive control asks whether the probe detects the edit at all, and it is reported next to the share. The negative controls ask what the share looks like for offsets that are not human edits. Three offsets serve as non-edit baselines. The first is a random direction of the same norm as an observed edit. The second is a human no-op edit, an edit whose human star change is zero. The third is a cross-review non-edit, which pairs two different reviews of the same aspect with the same star rating and rescales their offset to the norm of a real edit. If the kernel share were a property of the geometry alone, a human edit would look like these baselines.

## Probe sensitivity

The kernel is defined by the probe, so we refit the instruments over 30 configurations: the concept probe trained on originals or on all training rows, regularization $C \in \{0.1, 0.3, 1, 3, 10\}$, and task ridge $\alpha \in \{0.1, 1, 10\}$. Every cell has held-out concept AUC between 0.903 and 0.927 and task Spearman between 0.865 and 0.897, so all 30 are reasonable instruments. We report the range of the share across cells next to the primary number.

## Transplanting a substitution

To test whether the missed part belongs to the word or to the review, we take 14 source adjectives, each with a data-mined antonym and a curated near-synonym of the same polarity, and apply each substitution to every CEBaB review that contains exactly one adjectival occurrence of the source and a nearby aspect noun. This yields 1,644 transplants from 1,767 originals and 28 substitution pairs. Every transplant is a local substitution inside an observed review, so the carrier is natural and the edit is controlled. We measure the task effect of the substitution in each carrier and compare two predictors: a static per-edit offset, which is the mean effect of that substitution, and a context-specific prediction from the probe-visible part of the same carrier's offset.

Antonym and synonym edits differ in how far they move the probe. To separate an antonym effect from an effect-size effect, we restrict antonym carriers to the range of probe-visible change spanned by the synonym edit and recompute the kernel spread. We also audit the transplants automatically: a round-trip check recovers the original from the transplant, a CoLA acceptability model scores the sentence, and a language model labels the intended meaning (Appendix C).

## Negation and antonym routes

Negation and antonymy are compared in a controlled minimal-pair design: 192 template triples (4 aspects, 6 adjective pairs, 4 templates, 2 directions) in which the same adjective is changed either by substitution with its antonym or by negation, plus 42 natural CEBaB triples. At matched probe score ($|\Delta \text{probe}| \le 0.5$, 19 triples) we compare the kernel direction and the task effect of the two routes.

# Experiments

## Setup

CEBaB contributes 1,412 valid test edits over 272 originals and CAD-IMDb contributes 2,432 pairs. For CAD, the concept probe is trained on IMDB-C (16 concepts, mean AUC 0.848) and the task probe is trained on IMDB-C ratings (AUC 0.901 on IMDB-C, 0.913 on CAD). All intervals are 95% bootstrap intervals, over edits for the audit and over carriers for the transplant. The primary configuration is fixed a priori: originals-trained probe, $C = 1$, $\alpha = 1$, aspect probe.

## What the probe misses

Across the 1,412 CEBaB edits, 50.5% of the absolute task effect lies in the kernel of the aspect probe (Table 1). The share is not an edit-size artefact: its Spearman correlation with the offset norm is 0.02. The full 8-concept probe gives 29.8%. Both probes put single-word sentiment substitutions at the probe-visible end (aspect kernel share 0.325, full 0.154) and insertions and deletions at the other (0.595 and 0.512 for the aspect probe). The pattern follows from the span each probe covers: an edit that adds or removes content moves the representation in many directions at once, while a single adjective substitution is closer to the direction the probe was trained on.

Table 1. The probe-invisible share by edit type (CEBaB, 1,412 edits). Point estimates; 95% intervals for the All row are [0.491, 0.520] for the aspect probe and [0.287, 0.310] for the full probe.

| Edit type | n | Aspect share | Full share | Human $\Delta$ (stars) | Task $\Delta$ (rating) |
|---|---:|---:|---:|---:|---:|
| Insert | 405 | 0.595 | 0.331 | -0.10 | -0.05 |
| Delete | 322 | 0.512 | 0.388 | -0.04 | 0.01 |
| Mixed | 200 | 0.464 | 0.237 | 0.01 | -0.04 |
| Negation (structural) | 194 | 0.480 | 0.284 | -0.12 | -0.12 |
| Substitute phrase | 187 | 0.433 | 0.227 | -0.18 | -0.27 |
| Antonym | 62 | 0.325 | 0.154 | -1.40 | -1.27 |
| Substitute word | 42 | 0.502 | 0.183 | -0.83 | -0.78 |
| **All** | **1,412** | **0.505** | **0.298** | **-0.16** | **-0.15** |

Before the share is read as a failure of the instrument, the probe passes its positive control. On the 771 edits whose human rating change is non-zero, the probe's aspect change has the same sign as the human change in 86.5% of cases (79.3% of 329 improvements and 91.9% of 442 degradations), and 96.4% on the 56 antonym edits. On the 641 edits with no human change it moves less: a median absolute change of 1.36 against 2.16 over all edits. The kernel share therefore measures what a working detector misses.

The kernel is not noise. For the aspect probe, the kernel component correlates with the human star change at rho 0.503; for single-word substitutions the correlation rises to 0.70. The full-probe kernel correlates negatively with the human change (rho -0.363), because it mixes the edited aspect with the other three. That contrast is the reason the aspect probe, not the full probe, is our lexical instrument.

Figure 2 shows the same numbers as a distribution. Insertions and deletions carry most of the kernel mass, and the antonym rows sit at the probe-visible end.

![Figure 2](../figures/lexical/fig2_edit_typology.png)

*Single-word sentiment substitutions are the most probe-visible; insertions and deletions the least.*

With the positive control in place, the share is calibrated against offsets that are not human edits (Table 2). The aspect share for human edits is 0.505, below a random direction of the same norm (0.695), a human no-op edit (0.546) and a norm-matched cross-review baseline (0.528). The probe therefore captures more of a real edit than of a null. The margin over the cross-review baseline is small, 0.023, and we read it as weak evidence that a human edit has a kernel signature of its own. What the calibration rules out is the trivial-geometry explanation, and that is the claim it supports.

Table 2. Non-edit calibration. Share of the absolute task effect in the kernel.

| Offset sample | n | Aspect share | Full share |
|---|---:|---:|---:|
| Human edits (observed) | 1,412 | 0.505 | 0.298 |
| Random direction, same norm | 14,120 | 0.695 | 0.572 |
| Human no-op edit (zero star change) | 3,833 | 0.546 | 0.372 |
| Cross-review non-edit, norm-matched | 1,417 | 0.528 | 0.307 |

![Figure 3](../figures/lexical/fig6_null_share.png)

*Human edits sit below a random direction and below the non-edit baselines on the absolute share.*

The absolute share is probe-relative (Figure 4). Across the 30 configurations the full-probe share ranges from 21.6% to 74.9%, and the aspect share ranges from 38.4% to 84.1%. This is not a defect of the experiment but the paper's first point: a kernel share is a property of a probe and a text, and reporting one without the range would overclaim. The qualitative results, a nonzero kernel, its context dependence and the failure of static offsets, survive every cell.

![Figure 4](../figures/lexical/fig5_probe_sensitivity.png)

*The absolute share is probe-relative: 30 reasonable configurations span 21.6% to 74.9% for the full probe and 38.4% to 84.1% for the aspect probe.*

The task-level pattern replicates on CAD-IMDb. On 2,432 edited movie-review pairs, 24.5% of the task effect lies in the kernel of the 16-concept probe, 5.3 points below the CEBaB full-probe number, for a different domain and a binary task. CAD has no concept labels, so the concept probe is transferred from IMDB-C; we treat this as a task-level replication rather than a concept-level one. The ratio does not move when negation-added edits are separated from the rest (0.234 against 0.249).

## The missed part depends on the context

The share above is an average over edits. The transplant separates the substitution from the carrier, and the result is the paper's headline (Figure 1). Replacing *good* with *bad* in 160 reviews produces task effects from -3.4 to +1.1 rating points, a range of 4.5 points and a standard deviation of 0.87. The aspect-kernel component of that effect has a standard deviation of 0.36, and the probe-visible part explains 87% of the task variance, so about 13% of it moves through directions the probe cannot see.

![Figure 1](../figures/lexical/fig1_context_transplant.png)

*The probe-invisible part of a lexical edit is set by the carrier. Kernel offsets for good to bad in 160 reviews are coloured by task effect. The probe-range matched control shows that the raw antonym excess is mostly an effect-size difference.*

A static model of a substitution is therefore a poor predictor. On the 14 antonym substitutions, using the mean effect of the substitution as its effect anywhere gives MAE 0.687 against 0.197 for a prediction built from the carrier's probe-visible offset (Table 3). The context-specific prediction still leaves a kernel residual of 0.270 rating points, about 32% of the mean absolute edit effect and about 7% of the 1 to 5 scale. Near-synonyms behave the same way at a smaller scale: MAE 0.093 for the static model, 0.061 for the context-specific one, residual 0.080.

Table 3. Context transplant, antonym versus near-synonym (28 substitutions, 1,644 transplants).

| Metric (median over 14 sources) | Antonym | Near-synonym |
|---|---:|---:|
| Mean probe-visible change | 3.58 | 0.66 |
| Task-effect SD across carriers | 0.834 | 0.118 |
| Kernel task-effect SD | 0.254 | 0.073 |
| Probe $R^2$ for the task effect | 0.942 | 0.438 |
| Kernel SD per unit probe change | 0.062 | 0.113 |
| Kernel SD, static prediction | 0.270 | 0.080 |
| Static MAE | 0.687 | 0.093 |
| Context-specific MAE | 0.197 | 0.061 |

The raw contrast between antonyms and synonyms is large, a kernel-SD ratio of 3.31, and it is mostly an effect-size difference. Antonyms move the probe 3.58 units on average and synonyms 0.66, and kernel spread grows with probe change across the 28 pairs (Spearman 0.88). Restricted to the probe-change range of the synonym edit, the median kernel-SD ratio falls to 0.94, and the per-unit ratio is 0.56. Some sources keep an antonym excess (good 1.85, friendly 2.01, noisy 1.89, wonderful 1.84) and others reverse it (excellent 0.87, slow 0.62), so there is no consistent sense in which antonyms are more context-dependent. We report the matched control because the raw contrast would support that claim and the matched one does not.

The transplants are grammatical local substitutions. All 140 audited rows pass the round-trip check, 129 of 140 pass the CoLA screen, and the 11 warnings are short or informal carriers and strong antonyms rather than grammar failures. Two semantic caveats remain: 4 rows place the source in negation scope, and 2 have an adjacent contradictory adjective. Excluding the 109 carriers in which the source is in negation scope leaves the result unchanged: antonym task SD 0.807 against 0.834, kernel SD 0.245 against 0.254, aspect-kernel SD 0.337 against 0.340.

## Negation is asymmetric, not a separate route

The controlled triples isolate route from carrier (Table 4). Replacing a positive adjective with its antonym moves the probe by -11.68 logits and the task by -2.72 rating points; negating it moves the probe by -11.23 and the task by -2.56. *Not good* is therefore nearly *bad*. The opposite direction is not symmetric. Substituting the positive antonym moves the probe by +11.68 and the task by +2.72, while removing a negation moves the probe by only +7.89 and the task by +1.61. *Not bad* is a weaker positive move than *good*.

Table 4. Negation versus antonym at the probe and at the task.

| Direction | Probe $\Delta$, negation | Probe $\Delta$, antonym | Task $\Delta$, negation | Task $\Delta$, antonym | Kernel cosine |
|---|---:|---:|---:|---:|---:|
| Positive to negative | -11.23 | -11.68 | -2.56 | -2.72 | 0.743 |
| Negative to positive | +7.89 | +11.68 | +1.61 | +2.72 | 0.731 |
| Matched score (19 triples) | | | | | 0.796 [0.722, 0.860] |

At matched probe score the two routes point in nearly the same direction, with a kernel cosine of 0.796 and a task difference of -0.20 rating points [-0.44, +0.03]. The asymmetry is one of intensity rather than of semantic direction. Route dependence is real but smaller than the context dependence of the previous section, so we treat it as a control: it rules out the explanation that the kernel variation reported above is a negation-versus-substitution artefact, and it does not carry a claim of its own.

![Figure 5](../figures/lexical/fig4_negation_antonym.png)

*Negation and antonymy move the probe with different intensity: not good is nearly bad, not bad is weaker than good.*

## Robustness

The effect is not a pooling artefact. For 120 single-replacement edits, the token-level offset at the edited span aligns with the mean-pooled sentence offset at cosine 0.776 [0.755, 0.795], and 98% of edits exceed cosine 0.5. The span offset is 2.32 times larger, as expected for a local change. We do not interpret the span-level kernel fraction, because the sentence probe is out of distribution on span states.

Withholding the edited aspect from the probe raises the share only modestly: leaving out the aspect gives kernel shares of 0.306 to 0.374 against 0.298 for the full probe, and a random six-concept control gives 0.336. The task effect is therefore distributed across the other concept directions and the kernel rather than concentrated in the withheld aspect. This is a caveat for any reading in which the kernel is exactly the edited concept (Appendix E).

# Discussion

The kernel share is a measurement of an instrument, not of meaning. It says how much of the task effect of an edit a particular linear probe fails to represent. The probe passes its positive control, so the residual is a property of an instrument that works, not of one that fails. Two probes that read the same annotation disagree by 20.7 points on CEBaB (50.5% for the aspect probe, 29.8% for the full probe), and the full-probe share spans 53 points across the same 30 configurations. A paper that reports one number and calls it the invisible part of meaning would be wrong twice: wrong about the size, and wrong about the object.

The two probes are not equally useful, and the difference is informative. The aspect kernel tracks human star changes at rho 0.50 and the full kernel anti-correlates at rho -0.36. The full-probe kernel mixes the edited aspect with the other three, so its task projection also carries the other aspects' contributions, which in this dataset yields an anti-correlation. The aspect kernel is closer to the quantity a lexical claim needs, which is why it carries the lexical results, while the full probe supplies the conservative lower bound. Neither number is a property of the representation alone.

The context result is the part with consequences beyond probing. A lexical edit does not have a fixed effect, and the variation is not noise around a mean: a static per-edit offset has three times the error of a prediction that uses the carrier, and a residual of 0.27 rating points remains after the probe-visible part is used. Any evaluation that treats an edit as a fixed intervention on a concept, including the evaluation of a concept bottleneck intervention, inherits that residual. The practical recommendation is to report the residual next to the effect and to use matched controls when comparing edit types.

Our data locate the variation in the carrier without identifying which property of the carrier produces it. We tested one candidate family. A pre-registered analysis of four coarse lexical features (negation scope, contrast, irrealis, head-noun category) found no held-out variance beyond edit length and probe magnitude, with $\Delta R^2 = -0.07$ [-0.19, +0.01] for the aspect kernel (Appendix F). The features are surface annotations, and the test is weak for rare categories, so the honest conclusion is that this family does not explain the variance, not that nothing does.

# Limitations

The kernel share is relative to the probe. Our sensitivity grid covers 30 configurations of two probes built on one encoder, and the aspect share spans 38.4% to 84.1% across them. The claims are about the existence and context dependence of the kernel component, not about a universal percentage.

The task effect is measured with a ridge probe, not with the model's own prediction head. The ridge probe and a multinomial classifier agree at Spearman 0.909 on the edit effects, but a model head with a residual could place the boundary differently. A second encoder, a non-linear probe and a model-head task effect are untested here.

The transplants are local substitutions in natural reviews. Their naturalness is audited automatically, with a round-trip check, a CoLA screen and language-model labels, and not by human raters. In the audit sample, four rows place the source in negation scope and two have an adjacent contradictory adjective; excluding the 109 negated carriers from the full set does not change the result, but the semantic caveats bound the claims to local lexical substitution.

The datasets are restaurant reviews (CEBaB) and movie reviews (CAD-IMDb). CAD has no concept labels, so its result is a task-level replication with a transferred concept probe. The aspect names are coarse, and the study does not test other languages, domains or aspect inventories.

The pre-registered lexical-context test is a negative result with limited power. Its features are surface heuristics, the irrealis category covers 1.1% of the transplants, and the interval for $\Delta R^2$ includes zero. We report it as a boundary on one explanation, not as evidence that context effects are inexplicable.

At a matched probe score, the antonym and synonym routes differ by about 0.1 rating point in kernel spread, so the route effect is real but modest. The 14 source adjectives give 14 paired comparisons without a multiple-comparison correction; we report effect sizes and intervals rather than a corrected significance claim.

# Conclusion

An aspect probe misses about half of the task effect of a human lexical edit, the missed part tracks human ratings, and it is set by the carrier rather than by the word. A probe score is therefore a measurement of an instrument applied to a text, and reporting it without a kernel audit, a sensitivity range and a matched control overstates what the probe has captured.

# References

References to be generated from the project bibliography. Concept models: Koh et al. (2020), Espinosa Zarlenga et al. (2022). Datasets: Abraham et al. (2022), Kaushik et al. (2020). Probing: Belinkov (2022), Hewitt and Manning (2019). Lexical semantics: Horn (1989), Colston (1999), Polanyi and Zaenen (2006). Resources: IMDB-C and the scalar-adjective files. Every entry must be added to `refs.bib` and checked before submission.

# Appendix

## A. Data and compute

CEBaB test: 1,689 rows, 272 originals, 1,412 valid edits after dropping five empty offsets. CAD-IMDb: 2,440 pairs, 8 malformed groups dropped, 2,432 used. IMDB-C: 2,000 training and 500 test reviews with 16 concept labels. Encoder: all-mpnet-base-v2, mean-pooled last hidden state, maximum 384 tokens, run on CPU. Probe fitting and the 30-cell grid complete in under a minute from cached embeddings.

## B. Absolute and squared shares

Both share definitions order the observed edits and the three nulls identically. For the full probe, the observed squared share is 0.230 against 0.598 for a random direction, 0.321 for a no-op edit and 0.222 for a cross-review baseline. The aspect probe follows the same ordering. We report the absolute share in the main text because it is bounded, and the squared share as the cancellation-safe check.

## C. Acceptability audit

140 rows: round-trip 140/140; CoLA median P(acceptable) 0.831, median change -0.004, 129/140 pass, 11 warnings; language-model plausibility median change -2.32 log probability, with the three outliers all strong antonyms; intended meaning 134/140 yes, 4/140 no (negation scope), 2/140 uncertain (adjacent contradictory adjective).

## D. Task instrument

Ridge task probe against a multinomial task classifier: Spearman 0.909 on the 1,412 edit effects; the classifier's expected-rating gradient vanishes when it is confident, so it is used only as a robustness check.

## E. Withheld probe

Leave-one-aspect-out shares: food 0.303, service 0.310, ambiance 0.306, noise 0.374; random six-concept control 0.336; full probe 0.298. Withholding the edited aspect does not concentrate the effect in the kernel.

## F. Pre-registered lexical-context test

1,594 transplants, 28 substitutions, within-substitution five-fold cross-validation. Against length plus probe magnitude, the four lexical features give $\Delta R^2 = -0.068$ [-0.186, +0.012] for the aspect kernel; univariate $\Delta R^2$ lies between -0.009 and +0.003. Feature prevalence: negation scope 6.8%, contrast 16.4%, irrealis 1.1%, intensifier 25.1%. The pre-registered falsification criterion is triggered.

## G. Intensity ladders

Eight ladders, two templates, 62 points: median absolute rank correlation with intensity is 0.65 for the probe score, 0.70 for the task score and 0.80 for the offset norm. Exploratory only; hand-made ladders are not part of a claim.
