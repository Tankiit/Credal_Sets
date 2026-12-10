# Same Readings, Different Edits: What Linear Probes Leave Undetermined

## Abstract

Linear probes are how we read aspects of meaning from text embeddings, and their readings are treated as the meaning of a word in context. We ask what a probe reading fixes: do two representations with the same readings respond to the same edit in the same way? We build pairs of representations with identical probe readings whose internal states differ, and find that the same edit can produce different downstream effects. On CEBaB and GoEmotions the pairs disagree on a substantial fraction of edits; on Civil Comments less often, and on IMDB-CAD they nearly always agree. The disagreement appears exactly when the consumer reads the directions the probes miss; when it reads only what the probes read, the readings determine the outcome. On human-edited CEBaB pairs, one member of a pair can agree with human judgments better or worse than its partner. What the probes miss carries a large, context-dependent share of a real edit's effect: the same substitution produces different effects in different reviews, and negation moves it asymmetrically. The interpretation for NLP is that a probe reading is a property of the representation and its consumer as much as of the aspect. Probe readings should be reported with the share they miss, checked on human-edited text, and shown to hold across representations with the same readings.

# Introduction

Linear probes are how we read aspects of meaning from text embeddings (Alain and Bengio, 2017; Tenney et al., 2019; Conneau et al., 2018; Belinkov, 2022). A probe is a linear classifier trained on frozen features, and its reading is used to say what a representation knows about an aspect, to diagnose a model, and sometimes to correct a prediction (Koh et al., 2020; Shin et al., 2023). The practice assumes that a reading fixes the meaning: if two representations read the same on every probe, they should behave the same when the aspect changes.

We test that assumption for the effect of an edit, and find that they need not. An edit changes the text in a way that targets one aspect, and its effect is the change it produces in a downstream prediction. If probe readings were the whole story, two representations with the same readings would show the same effect.

We build pairs of representations with identical probe readings. One member is a linear map of the other, and the consumer on top is compensated with the inverse, so every reading and every prediction is unchanged while the internal state moves. The construction has one knob, the strength with which the readings are copied into the coordinates the probes miss. With no copying the pairs are related by a rotation of the unseen part and every edit agrees; at higher strength they can differ.

The same edit can then produce different effects. On CEBaB and GoEmotions, pairs with identical readings disagree on a substantial fraction of edits, less often on Civil Comments, and rarely on IMDB-CAD (Figure 2). The disagreement appears exactly when the consumer reads the coordinates the probes miss; when the consumer reads only what the probes read, every edit agrees at every strength, so the unseen part is the channel through which the pairs differ.

The same instability appears against human judgments: on human-edited CEBaB pairs (Abraham et al., 2022), one member of a pair can agree with human judgments better or worse than its partner (Figure 3). Some pairs are more faithful than their reference and some are less, while both members remain behaviorally indistinguishable. Agreement across representations is therefore not evidence of faithfulness.

The directions the probes miss carry content: measuring what a linear readout fails to represent when a human lexical edit changes the text, we find that a large share of the absolute task effect lies in the kernel of an aspect probe, a share set by the carrier, not the word. The same substitution produces different task effects in different reviews, and negation moves the unseen part asymmetrically. The unseen part is where pairs with the same readings differ, and it is also where a substantial, context-dependent part of the edit runs.

We contribute a construction and measurement of edit disagreement across text datasets and mixing strengths, with the consumer boundary that explains it. We also provide a human-edit benchmark showing that agreement and faithfulness diverge, and show why the unseen part stops a probe edit from reproducing a text edit even when two representations agree. The practical recommendation is to evaluate edits against human-edited text and to report the result across representations with the same readings.

# Related Work

Linear probes are the default instrument for asking what a representation encodes. A probe is trained on frozen features, and its accuracy is read as evidence about the representation (Alain and Bengio, 2017; Tenney et al., 2019; Conneau et al., 2018). INLP and amnesic probing go further and remove the probed information to test whether a behaviour depends on it, while control tasks calibrate what a probe can learn from the labels alone (Ravfogel et al., 2020; Elazar et al., 2021; Hewitt and Liang, 2019). The known failure modes are probe capacity, selectivity and the choice of control. Our audit inherits the same relativity: a reading is defined by a probe, and we treat the share it misses as a property of a probe and a text rather than of the representation alone.

Concept-based explanations score a prediction by the presence of human-named concepts (Kim et al., 2018). Concept-based models put a consumer on top of probes. A concept layer is a linear readout of an internal representation, trained on human annotations, and the task head reads that layer, sometimes with a residual (Koh et al., 2020; Espinosa Zarlenga et al., 2022). For text, bottlenecks have been built on pretrained language models, generated iteratively, and scaled to large models (Tan et al., 2023; Ludan et al., 2024; Sun et al., 2025; Kalampalikis et al., 2026). The choice of which concepts to correct and how the replacement is chosen changes how effective a correction is (Shin et al., 2023), and interventions have been extended to deployed language models through concept-specific subnetworks (Tan et al., 2024); those studies hold the model fixed and vary the procedure, while we hold the procedure fixed and vary the representation. An edit to a concept is then read as an explanation of the prediction. Our result qualifies that practice at its root: an edit effect is not identified by the readings, because two representations can agree on every reading and still respond differently, so a single model's edit table is not evidence about the concept alone.

The non-identifiability of internal representations is familiar from probing and from causal abstraction (Belinkov, 2022; Geiger et al., 2024). Unsupervised disentanglement is not identifiable without inductive biases (Locatello et al., 2019), and identifiable latent-variable models are identified up to specified transformations (Khemakhem et al., 2020). Probing work has shown that a readout can be accurate while the representation is not unique; abstraction work has asked when two networks implement the same causal structure. We turn that observation into a test for probe readings. Two representations are exact on the readings and different on the internal state, so any quantity that depends on the internal state can move while the readings stay fixed.

Leakage. Concept representations can carry information beyond the named concepts, and the head can use it (Mahinpei et al., 2021; Margeloiu et al., 2021); recent work quantifies this with scores computed on the representation (Parisini et al., 2026; Makonnen et al., 2025). Leakage asks what information a representation carries. We ask whether the response to an edit is determined when an unread channel is readable by the consumer, which happens even if the channel holds only a copy of the readings.

Faithfulness. Explanation evaluation separates faithfulness to the model from plausibility to humans (Jacovi and Goldberg, 2020); our two targets inherit that distinction, with the classifier's response to the edited text as the faithful quantity and human ratings as the plausible one.

Lexical semantics supplies the external referee. Evaluative adjectives are context-dependent, scalar adjectives are ordered by intensity, and valence shifters such as negation, contrast and irrealis change a word's polarity contribution (Horn, 1989; Colston, 1999; Polanyi and Zaenen, 2006), and negation remains a failure mode for pretrained language models (Kassner and Schütze, 2020; Hossain et al., 2020). Human-edited collections made this measurable: CEBaB records human edits to restaurant aspects together with the resulting star rating, and counterfactually augmented data records rewrites with sentiment labels (Abraham et al., 2022; Kaushik et al., 2020). We use those edits as the ground truth that a probe edit is asked to reproduce.

# Probe Readings and Edit Effects

## Probes and the unseen part

A probe is a linear readout of a representation (Belinkov, 2022; Alain and Bengio, 2017). We encode a text $x$ as $h(x) \in \mathbb{R}^{d}$ with a frozen sentence encoder (Reimers and Gurevych, 2019; Song et al., 2020), and a probe is a matrix $W \in \mathbb{R}^{K \times d}$ with readings $p = \sigma(Wh(x) + b)$. The probe supervises $K$ binary aspects, and its readings are what a downstream consumer can observe.

An edit gives an offset $d$ between the representations of the original and edited texts. The row space of $W$ is the part of the offset the probes see, and its orthogonal complement is the part they miss. With $P = W^\top (WW^\top)^{+} W$, the offset splits as $d = d_{\text{vis}} + d_{\text{ker}}$, with $d_{\text{vis}} = Pd$ and $d_{\text{ker}} = (I-P)d$. A consumer is any map that reads the readings and, in general, some coordinates of the representation. The question of this paper is what such a consumer can infer about the edit from the readings alone.

## Consumers of probe readings

A concept model is a probe setup with a consumer on top. In a CBM (Koh et al., 2020), the concept layer is a linear readout of an internal representation, $s = W_s \phi(h(x)) + b_s$, where $\phi$ is the model's trained trunk; the task head is linear in the state $z = [s; \rho]$, with $\rho$ a residual that the concept loss does not constrain. A CEM (Espinosa Zarlenga et al., 2022) represents each concept by a pair of embeddings, scores them, and lets the head read the embeddings themselves.

The correspondence to a probe is structural rather than an identity of weights. The CBM's readout is linear on the trunk, while the lexical probes of Section 4.4 are linear on the encoder; they share the readout structure, not their parameters. What carries over is what the argument uses: the readout is linear, and the consumer may read coordinates that the readout ignores.

Our construction maps the internal state with an affine map,
$$g(s, \rho) = (s, A\rho + Ms + t),$$
with $A$ invertible, and compensates the consumer with its inverse, $E' = g \circ E$ and $H' = H \circ g^{-1}$. For every input,
$$H'(E'(h(x))) = H(g^{-1}(g(E(h(x))))) = H(E(h(x))),$$
so every reading and every prediction is unchanged while the internal state moves. The map leaves $s$ untouched and copies it into the unseen coordinates through $M$; we write $M = \mu M_0$ with a fixed direction $M_0$ and a strength $\mu$. With $\mu = 0$ the pair is related by a rotation and shift of the unseen part, and a probe edit gives the same prediction in both. With $\mu > 0$ the unseen part contains a transformed copy of the original readings, and an edit leaves that copy unchanged. We call two such representations twins, and the proofs are in Appendix B.

Two properties matter. First, the construction is exact: readings and predictions agree with the reference model to floating-point precision (maximum logit difference 9.2e-5, maximum reading difference 2.1e-6 across our sweep). Second, the internal state is not preserved: linear CKA (Kornblith et al., 2019; Soares et al., 2026) between the reference and twin states falls to 0.907 on CEBaB at strength 1, and to 0.795 at strength 2, while the outputs stay identical.

What plays the role of the unseen part depends on the consumer. In a CBM with a residual head, the consumer reads the residual that the readout ignores, so an edit can leave a stale copy there. In a CEM the consumer reads the concept embeddings themselves, including the directions the scoring layer ignores, so there is no separate unread channel that an edit can leave stale; a score-preserving transformation is cancelled on both endpoints. That is why the CEM row of Table 1 is flat at every strength.

Figure 1 shows the construction on one CEBaB review. Both models read the original review, and the human edit supplies the food reading that drives the edit, while each model's unseen part stays fixed. The reference model's expected rating increases and its predicted class changes; the twin's expected rating decreases slightly and its predicted class stays the same.

![Figure 1](../figures/twins/fig1_schematic.png)

*Same readings, different responses to an edit. Both models read the original review. Annotations from its human-edited version determine the food reading, while the other readings and each model's own unseen part remain fixed. The reference model's expected rating increases and its predicted class changes; the twin's expected rating decreases slightly and its predicted class stays the same. The twin's unseen part keeps the original readings, which the edit does not reach. The example is CEBaB original_id 2211, edit 2211000002, model seed 0, twin seed 0.*

## The gap

Proposition 1 (intervention gap). For the twin, the edited logits differ from the reference by
$$D_{S,v}(x) = H'(I_{S,v}(g(z(x))))-H(I_{S,v}(z(x))) = W_\rho A^{-1} M_{:,S}(s_S(x)-v).$$
The gap vanishes for every input and every replacement $v$ if and only if $W_\rho A^{-1} M_{:,S} = 0$. The intuition is the stale copy: the twin's unseen part retains $Ms$ from the original readings, the compensated consumer cancels it before the edit, and the edit leaves it unchanged. The gap depends on whether the consumer reads the retained contribution. The statement characterizes equality of logits; class predictions can still agree when the logits differ. A proof is in Appendix B.

## Restoring a reference edit

Transforming the edit together with the state, $I^{(g)}_{S,v} = g \circ I_{S,v} \circ g^{-1}$, replaces $s_S$ with $v$ and updates the unseen part,
$$\rho' \leftarrow \rho' + M_{:,S}(v-s_S),$$
using the pre-edit value of $s_S$. The updated twin reproduces the chosen reference edit exactly. It restores the reference model's output, and with it whatever agreement that reference has with the text. Agreement across representations and faithfulness to the text remain different requirements.

## Real edits

Human-edited pairs give the ground truth for what an edit should do. We use 1,002 CEBaB test pairs (Abraham et al., 2022). Each pair records an original review, an edited review, the aspect that the human edit targets, the human star labels of both texts, and the human effect, the difference between the two labels. The model's edit effect is computed on the original text: the two readings of the edited aspect are set to the annotations of the edited review, and the expected rating change is the effect. We repeat that computation for the twin. Agreement is the Spearman correlation between the edit effects and the human effects over the 1,002 pairs. This is agreement with human judgments, not the classifier's response to the edited text, which twins share by construction.

## What the probes miss

The unseen part is not empty, and its content is measurable. For a linear consumer $u$, the task effect of an offset splits exactly, $u\cdot d = u\cdot d_{\text{vis}} + u\cdot d_{\text{ker}}$. The share carried by the unseen part is
$$s = \frac{|u\cdot d_{\text{ker}}|}{|u\cdot d_{\text{vis}}| + |u\cdot d_{\text{ker}}|}.$$
The aspect probe keeps the two coordinates of the edited aspect and defines $P$ on its row space; the full probe keeps all eight aspects. The share is calibrated against non-edit offsets and checked over 30 probe configurations, and the probe passes a positive control: its change has the same sign as the human rating change in 86.5% of the 771 edits that have a direction. The transplant experiment separates the substitution from the carrier: 14 source adjectives, each with an antonym and a near-synonym, are applied to every CEBaB review that contains the source, giving 1,644 transplants. The same substitution in different reviews then yields a range of task effects, which is the quantity a probe edit would have to reproduce.

## Controls

The design has controls in both directions. At strength 0 the pair is related by a rotation and shift of the unseen part, so every edit must agree, and every edit does. The positive control for the lexical audit is the probe's sign agreement with the human change. The negative controls are a random direction of the same norm, a human no-op edit, and a cross-review non-edit. Together they separate a real effect from a geometry artefact.

# Experiments

## Setup

Four text datasets are used: CEBaB (Abraham et al., 2022; restaurant reviews, four aspects), Civil Comments (Borkan et al., 2019; toxicity), GoEmotions (Demszky et al., 2020; 28 emotions) and IMDB-CAD (Maas et al., 2011; Tan et al., 2023; movie reviews with counterfactual rewrites). Each dataset is trained as a CBM with a 16-dimensional residual and as a CEM, with three model seeds per configuration. Twins are drawn with three random seeds, and the strength takes four values. The agreement and the representation diagnostics are computed on the test split of each dataset (1,689 CEBaB rows, 500 IMDB-C rows; Appendix A).

## Same readings, different edits

On CEBaB, the reference model and its twin agree on 71.6% of edits at strength 1, so they disagree on 28.4% (Table 1). The corresponding disagreement is 16.7% on Civil Comments, 26.3% on GoEmotions and 3.2% on IMDB-CAD. At strength 2 the disagreement rises to 42.2%, 27.1%, 43.9% and 7.9%. This is the motivation for the rest of the paper: two representations that read the same can respond to the same edit differently.

| Dataset | 0.0 | 0.5 | 1.0 | 2.0 | Disagreement at 1.0 |
|---|---:|---:|---:|---:|---:|
| CEBaB | 1.000 | 0.829 | 0.716 | 0.578 | 28.4% |
| Civil Comments | 1.000 | 0.919 | 0.833 | 0.729 | 16.7% |
| GoEmotions | 1.000 | 0.852 | 0.737 | 0.561 | 26.3% |
| IMDB-CAD | 1.000 | 0.984 | 0.968 | 0.921 | 3.2% |
| CEM (all four) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% |

Table 1. Edit agreement between a reference model and its twin, by dataset and strength. CBM with a 16-dimensional residual, mean over the tier-0 sweep (three model seeds, three twin seeds). CEM rows are identical at every strength.

![Figure 2](../figures/twins/fig1_intervention_agreement.png)

*Pair disagreement grows with the strength. CEM twins, whose consumer reads only the readings, agree at every strength.*

The CEM row is the consumer boundary. A CEM's head reads the concept embeddings, and the same transformation acts on both endpoints, so the edit is invariant by construction. In the CBM the head reads the unseen part alongside the readings, and the twin's unseen part contains a copy of the visible information that the edit does not overwrite. That copy is the channel through which the prediction moves. The disagreement is therefore not a property of the probe layer in general; it is a property of consumers that read the unseen part.

## Real edits: agreement varies

The human test is sharper, because it asks which of the two behaviorally identical models reproduces the effect of a real edit. The reference models sit between 0.056 and 0.314 in Spearman correlation with the human effect, and the twins range from -0.005 to 0.430 (Table 2). On model seed 0 the reference is more faithful than any of its twins; on model seed 1 twin 0 is far more faithful than its reference, 0.419 against 0.056; on model seed 2 the twins bracket the reference on both sides.

| Reference model | Reference rho | Twin rho (seeds 0, 1, 2) | Disagreements |
|---|---:|---|---:|
| seed 0 | 0.289 | -0.005, 0.210, 0.022 | 264, 197, 158 |
| seed 1 | 0.056 | 0.419, 0.103, 0.211 | 239, 200, 281 |
| seed 2 | 0.314 | 0.169, 0.375, 0.430 | 211, 230, 240 |

Table 2. Spearman correlation between edit effects and the human star effect on 1,002 CEBaB edit pairs, for three reference models and three twins each. The last column gives the number of label-change disagreements out of 1,002.

![Figure 3](../figures/twins/fig2_human_faithfulness.png)

*Behaviorally identical twins differ in how well their edit effects agree with human judgments, in both directions. Diamonds are reference models, dots are twins.*

Two readings follow. First, agreement is not stable across twins: the same reference model produces explanations that agree with human judgments at 0.43 or at -0.005 depending on the twin seed. Second, agreement is not stable across training seeds either: the reference models themselves range from 0.056 to 0.314. A paper that reports one model and one edit table is reporting one draw from both distributions.

## What the probes miss

The unseen part is not a dead parameter. On the 1,412 CEBaB edits, 50.5% of the absolute task effect lies in the kernel of the aspect probe, and 29.8% lies in the kernel of the full 8-aspect probe (Table 3). The share is probe-relative: across 30 reasonable probe configurations the full-probe share ranges from 21.6% to 74.9%, and the aspect share from 38.4% to 84.1%. The aspect kernel is the meaningful one for lexical content, because it correlates with the human star change at rho 0.503 while the full-probe kernel anti-correlates at -0.363.

| Edit type | n | Aspect share | Full share |
|---|---:|---:|---:|
| Insert | 405 | 0.595 | 0.331 |
| Delete | 322 | 0.512 | 0.388 |
| Negation (structural) | 194 | 0.480 | 0.284 |
| Substitute phrase | 187 | 0.433 | 0.227 |
| Antonym | 62 | 0.325 | 0.154 |
| Substitute word | 42 | 0.502 | 0.183 |
| All | 1,412 | 0.505 | 0.298 |

Table 3. Kernel share by edit type on CEBaB (1,412 edits). The aspect probe keeps the two coordinates of the edited aspect; the full probe keeps all eight aspects.

![Figure 4](../figures/lexical/fig1_context_transplant.png)

*The unseen part of a lexical edit is set by the carrier. Kernel offsets for good to bad in 160 reviews are colored by task effect, and the matched control shows that the raw antonym excess is mostly an effect-size difference.*

The share is calibrated against offsets that are not human edits. The aspect share for human edits is 0.505, below a random direction of the same norm (0.695), a human no-op edit (0.546) and a norm-matched cross-review baseline (0.528). The probe therefore captures more of a real edit than of a null, and the margin over the cross-review baseline is small, 0.023.

What the probes miss is context-dependent. Replacing *good* with *bad* in 160 reviews produces task effects from -3.4 to +1.1 rating points, with a standard deviation of 0.87. The aspect-kernel component has a standard deviation of 0.36, and the visible part explains 87% of the task variance. A static per-edit offset, which is what a single probe edit assumes, has MAE 0.687 against 0.197 for a context-specific prediction, and the context-specific prediction still leaves a kernel residual of 0.270 rating points.

Two further measurements bound the claim. The raw antonym-versus-synonym contrast, a kernel-SD ratio of 3.31, falls to 0.94 when the antonym carriers are restricted to the probe-change range of the synonym edit, so the raw contrast is mostly an effect size. And negation is asymmetric: *not good* is nearly *bad* (-11.23 against -11.68 probe logits; -2.56 against -2.72 rating points), while *not bad* is a weaker positive move than *good* (+7.89 against +11.68; +1.61 against +2.72), with a matched kernel cosine of 0.796. The asymmetry matches what the negation literature reports for language models (Kassner and Schütze, 2020; Hossain et al., 2020). The probes read the coarse polarity flip and under-weight its negated form.

## Controls and robustness

At strength 0 the twins agree on every edit, which rules out a bug in the transformation or in the agreement metric. The lexical probe passes its positive control, with sign agreement 86.5% on the 771 edits that have a human direction and 96.4% on the 56 antonym edits. Pooling is not the driver of the lexical result: the token-level offset at the edited span aligns with the sentence offset at cosine 0.776, and 98% of edits exceed 0.5. The task-level kernel pattern replicates on CAD-IMDb (Kaushik et al., 2020; Tan et al., 2023), 24.5% on 2,432 pairs, with a transferred 16-aspect probe.

The two lines of evidence agree on the size of the unseen part. In the lexical experiment, the twin reparameterization moves the transplant estimate by 0.018 to 0.074 rating points, while the error of the transplant against the observed text effect is 0.116 to 0.157. The movement induced by the representation is smaller than the faithfulness gap by a factor of two to seven. That is the quantitative version of the paper's thesis: the representation moves the explanation, and the text moves it more.

# Discussion

An edit effect is not a property of the aspect. It is a property of the representation, its probe readings, and the consumer that reads them. Two representations can agree on every reading and disagree on 28.4% of edits, and the disagreement is largest exactly where the consumer gives the unseen part a voice. The result is not that probes are useless; it is that a reading is evidence about one representation, and the field has been treating it as evidence about the aspect (Koh et al., 2020; Shin et al., 2023).

The unseen part explains both sides of the paper. It is the part of the state that the probes leave free, so twins can move it while the readings stay fixed. It is also the part that carries the context-dependent remainder of a lexical edit, so a probe edit that changes only the visible coordinates cannot reproduce the text effect. The same object is the degree of freedom in the construction and the missing half of the explanation.

A residual update can restore a chosen reference edit. Transforming the edit with the state replaces the readings and updates the unseen part by the same mixing term (Section "Restoring a reference edit"), and the updated twin reproduces the reference output exactly. The update restores the reference model's prediction, not the text. The reference models in our human analysis themselves range from 0.056 to 0.314 in correlation with the human effect, so restoring the reference can restore a model that is far from the human judgment. Agreement and faithfulness are different requirements (Jacovi and Goldberg, 2020), and only the second is evidence about the aspect.

The kernel share is a measurement of an instrument, not of meaning. It says how much of the task effect of an edit a particular linear readout fails to represent. Two probes that read the same annotation disagree by 20.7 points on CEBaB (50.5% for the aspect probe, 29.8% for the full probe), and the full-probe share spans 53 points across 30 configurations. A paper that reports one number and calls it the invisible part of meaning would be wrong twice: wrong about the size, and wrong about the object.

The two probes are not equally useful, and the difference is informative. The aspect kernel tracks human star changes at rho 0.50 and the full kernel anti-correlates at -0.36. The full-probe kernel mixes the edited aspect with the other three, so its task projection also carries the other aspects' contributions, which in this dataset yields an anti-correlation. The aspect kernel is closer to the quantity a lexical claim needs, which is why it carries the lexical results, while the full probe supplies the conservative lower bound. Neither number is a property of the representation alone.

The context result is the part with consequences beyond probing. A lexical edit does not have a fixed effect, and the variation is not noise around a mean: a static per-edit offset has three times the error of a prediction that uses the carrier, and a residual of 0.27 rating points remains after the visible part is used. Any evaluation that treats an edit as a fixed intervention on a reading, including the evaluation of a concept-based model, inherits that residual. The practical recommendation is to report the residual next to the effect and to use matched controls when comparing edit types.

Our data locate the variation in the carrier without identifying which property of the carrier produces it. We tested one candidate family. A pre-registered analysis of four coarse lexical features (negation scope, contrast, irrealis, head-noun category) found no held-out variance beyond edit length and probe magnitude, with $\Delta R^2 = -0.07$ [-0.19, +0.01] for the aspect kernel (Appendix E). The features are surface annotations, and the test is weak for rare categories, so the honest conclusion is that this family does not explain the variance, not that nothing does.

The practical recommendation follows. Report an edit result together with the correlation between its effects and a human-edit effect, when a human-edited benchmark exists. Report the result across twins, at least across twin seeds, and say whether the consumer reads the unseen part. If it does, report the kernel share and the probe sensitivity, because that is where the freedom lives. A result that is stable across twins and aligned with human edits is evidence about the aspect; a result that is stable only within one representation is evidence about the representation.

# Limitations

The construction covers CBM and CEM consumers on four English text datasets, with three model seeds and three twin seeds. The disagreement rates are averages over that grid, and a different head, a deeper residual, or a non-linear head could change the boundary. In particular, the CEM invariance is a property of the consumers tested, not a theorem about probe readings in general.

The human analysis uses CEBaB, the only dataset here with human edit effects. The reference-model correlations themselves vary from 0.056 to 0.314 across seeds, so the comparison between a model and its twin is noisy at the level of a single pair. The nine pairs bound the variation; they do not estimate a population effect. The measure is agreement with human ratings, not agreement with the classifier's response to edited text, which twins share by construction.

The lexical measurement uses constructed substitutions in observed reviews, and its naturalness is audited automatically rather than by human raters. The kernel share is relative to the probe, with a range of 38.4% to 84.1% across configurations. The claims are about the existence, the size and the context dependence of the unseen part, not about a universal percentage.

The residual update is a construction that requires knowing the twin transformation, and it restores the reference edit rather than identifying a semantically correct one. We do not test a learned correction, and the update says nothing about which of two behaviorally equivalent models is closer to the text.

The pre-registered lexical-context test is a negative result with limited power. Its features are surface heuristics, the irrealis category covers 1.1% of the transplants, and the interval for $\Delta R^2$ includes zero. We report it as a boundary on one explanation, not as evidence that context effects are inexplicable.

# Conclusion

A probe reading does not determine what an edit does. Twins with identical readings and predictions disagree on up to 28.4% of edits, differ in how well their effects track human edits, and differ from each other by more than the text moves them. The unseen part is the degree of freedom behind both facts. Probe readings should be evaluated against human-edited text and reported across equivalent representations.

# References

References to be generated from the project bibliography: Koh et al. (2020), Espinosa Zarlenga et al. (2022), Abraham et al. (2022), Kaushik et al. (2020), Belinkov (2022), Hewitt and Manning (2019), Horn (1989), Colston (1999), Polanyi and Zaenen (2006), and the probing-removal work cited in Related Work. Every entry must be added to `refs.bib` and checked before submission.

# Appendix

## A. Data and training

CEBaB: 1,689 test rows, four aspects, 1,412 valid edit pairs. Civil Comments: toxicity, binary, class-balanced subset. GoEmotions: 28 labels reduced to the label set in the codebase. IMDB-CAD: 2,000 IMDB-C training and 500 test rows with 16 aspects, plus 2,432 CAD pairs. Models: CBM with a 16-dimensional residual and a linear head over [s; rho]; CEM with the embedding head. Three seeds per dataset and consumer, 50 epochs. Twins: rotation 1.0, shift 0.0, strength in {0, 0.5, 1, 2}, three twin seeds.

## B. Proofs

Exactness. By construction, $H'(E'(h(x))) = H(g^{-1}(g(E(h(x))))) = H(E(h(x)))$ for every input, so readings and predictions are unchanged.

Gap. Let $I_{S,v}$ overwrite $s_S$ with $v$ and hold the rest of $z$ fixed. In the twin, the state after the edit is $g(z)$ with its $S$ coordinates replaced by $v$. Expanding the linear head and using $H' = H \circ g^{-1}$ gives
$$D_{S,v}(x) = W_\rho A^{-1} M_{:,S}(s_S(x)-v).$$
The gap is zero for all $x$ and $v$ iff $W_\rho A^{-1} M_{:,S}=0$.

Restoring a reference edit. The transformed edit $g \circ I_{S,v} \circ g^{-1}$ replaces $s_S$ with $v$ and sets the unseen coordinates to $\rho' + M_{:,S}(v-s_S)$, using the pre-edit $s_S$. Substituting into the twin's head and using the compensation gives the reference logits exactly.

## C. Full grids

Table 1 gives the edit agreement means; standard deviations across seeds are 0.049 (CEBaB, strength 1), 0.091 (Civil Comments, strength 1), 0.031 (GoEmotions, strength 1), 0.009 (IMDB-CAD, strength 1). Table 2 gives the nine reference--twin pairs; the mean absolute effect gap ranges from 0.172 to 0.335 rating points, and the label-change disagreements from 158 to 281 of 1,002 pairs.

## D. Kernel share and controls

Non-edit calibration: observed 0.505 (aspect) and 0.298 (full); random direction 0.695 and 0.572; human no-op 0.546 and 0.372; cross-review non-edit 0.528 and 0.307. Probe sensitivity: 30 configurations, full 21.6% to 74.9%, aspect 38.4% to 84.1%. Positive control: 86.5% sign agreement on 771 edits with a non-zero human change, 96.4% on 56 antonyms, no-op median absolute change 1.36 against 2.16. Withheld-probe ablation: leave-one-aspect-out shares 0.303 to 0.374 against 0.298 for the full probe.

## E. Pre-registered lexical-context test

1,594 transplants, 28 substitutions, five-fold cross-validation within substitution. Against length and probe magnitude, four coarse lexical features (negation scope, contrast, irrealis, head-noun category) give $\Delta R^2 = -0.068$ [-0.186, +0.012] for the aspect kernel. The test does not explain the kernel variance, and it is underpowered for rare categories (irrealis 1.1%).
