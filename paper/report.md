# Author report: Same Predictions, Different Explanations

Companion to `DRAFT.md`. This file is not part of the paper. The previous probing-only draft is kept as `DRAFT_probing_v1.md`.

## 1. Venue and constraints

| Item | Value | Source |
|---|---|---|
| Venue | ARR long paper (ACL, EMNLP or NAACL commitment) | `arr_october` branch; confirmed with the author |
| Content limit | 8 pages, two column | ARR CFP, 2026 cycle |
| Outside the limit | references; **Limitations (required)**; Ethical considerations (optional); appendices | ARR CFP |
| Mandatory | "Limitations" section after the conclusion, before the references; Responsible NLP Checklist; AI-writing disclosure | ARR CFP |
| Anonymity | two-way; third-person self-citation; anonymised repository | ARR CFP |
| Review form | Soundness, Excitement, Reproducibility, Overall; Limitations and Societal Impact; Ethical Concerns | ARR review form |

The ACL LaTeX build in `paper/latex/` compiles to 9 pages in review mode: 7 pages of content (ending with Limitations), then references and the appendix. That is within the 8-page ARR content limit.

## 2. What changed in this revision

The paper is now built on the twin/intervention line, with the lexical audit kept as the explanation of what the residual carries. The merge changes three things:

1. **The unit of analysis moves from the probe to the model.** The old draft asked what an aspect probe misses. The new draft asks whether two behaviorally identical concept models respond identically to a concept intervention, and finds that they need not.
2. **The lexical work becomes Section 4.4.** The kernel share, the context transplant and the negation comparison are now the measurement of the residual's content, which explains why concept interventions cannot reproduce a text edit.
3. **The headline numbers change.** The twin disagreement rates (3.2% to 28.4%) and the human-faithfulness spread (-0.01 to 0.43) are the new headline; 50.5% is the explanatory measurement.
4. **The abstract and the introduction carry no numbers.** Both now state what is observed, and the abstract reports the finding per dataset (twins disagree on CEBaB and GoEmotions, less on Civil Comments, rarely on IMDB-CAD) rather than pooling the range, and it ends on what stands out and what that means for NLP. Every quantity lives in Results, the tables and the Discussion. This is the house observation-first policy, and the skill now defaults to it (see §7).

The abstract you supplied was used as the frame. One correction of substance: "a residual update can restore a chosen reference intervention" is now the exact construction from your twin paper, `rho' <- rho' + M_{:,S}(v - s_S)` after transforming the intervention, rather than a per-input rank argument. It is presented as a consistency result, not as faithfulness. See §9.

## 3. Route

| Choice | Value |
|---|---|
| Paper type | L4 re-examination (tests a practice: intervention as evidence for a concept) with L2 as secondary (twins as a tool) |
| Motivation | `belief-overturned`: behavioral equivalence is treated as identifying the explanation; it does not |
| Abstract arc | Practice → question → construction → findings (four datasets, human edits) → mechanism → stance |
| Introduction plan | `re-examination`: belief credited → question → test → findings → stance |

## 4. Claim, finding, tension, insight, handle

- **Claim**: Two text classifiers with identical predictions and identical concept probabilities can respond differently to the same concept intervention, and their intervention effects can differ in faithfulness to human edits; the residual is where both differences live.
- **Finding**: Behavioral equivalence does not identify concept interventions, and twin agreement is not faithfulness.
- **Tension**: the field uses an intervention table as evidence about a concept; the table is a property of the parameterization.
- **Insight**: the concept readout leaves the residual free, and the residual is both the twins' degree of freedom and the carrier of a context-dependent part of the text-edit effect.
- **Handle**: "twins" (in the title, used consistently).
- **Closest work**: concept bottleneck models and intervention faithfulness (Koh et al.; Espinosa Zarlenga et al.), probing non-identifiability (Belinkov; causal abstraction), human-edited evaluation (CEBaB, CAD). The checkable difference: prior work varies the model, the data or the intervention; we hold the observable behavior fixed and vary only the parameterization, then test against human edits.
- **Stance**: evaluate concept edits against human-edited text and report across twins.

## 5. Claim map

| # | Claim as written | Evidence | Strongest supported wording | Scope |
|---|---|---|---|---|
| 1 | Twins are exact | Max logit difference 9.2e-5, concept probability 2.1e-6, all 3,600 sweep rows | "unchanged to floating-point precision" | CBM/CEM, four datasets |
| 2 | Twins change the representation | CKA 0.907 (CEBaB) to 0.995 (IMDB-CAD) at mix 1; 0.795 (CEBaB) at mix 2 | "the concept layer moves" | CKA on concept layers |
| 3 | Twins disagree on interventions | Table 1: 3.2% to 28.4% at mix 1; 7.9% to 43.9% at mix 2 | "disagree on up to 28.4%" | three model seeds × three twin seeds |
| 4 | The disagreement is architecture-specific | CEM 1.000 at every mix and dataset; CBM-logits declines | "confined to heads that read the residual" | CEM vs CBM; CBM-probs not run at mix > 0 |
| 5 | Twins differ in human faithfulness | Table 2: references 0.056–0.314, twins -0.005–0.430, both directions | "agree with humans more or less than the reference" | CEBaB 1,002 pairs; nine twins |
| 6 | The residual carries a large share | 50.5% aspect, 29.8% full, 24.5% CAD | "about half" | probe-relative; 30-cell range |
| 7 | The share is context-dependent | good→bad -3.4 to +1.1; static MAE 0.687 vs 0.197; residual 0.270 | "set by the carrier" | 160 carriers for one substitution |
| 8 | Twin movement is smaller than the faithfulness gap | 0.018–0.074 vs 0.116–0.157 rating points | "two to seven times smaller" | transplantation error, CEBaB |
| 9 | A residual update can restore the reference | Transformed intervention, Eq. 4 in the method; exact by construction | "restores the reference intervention" | consistency, not faithfulness; see §9 |

Claims **not** made: twins are worse than their models (the direction varies); all concept models are unstable (CEM is invariant); a single universal kernel percentage; valence shifters explain the kernel variance.

## 6. Evidence map

| Claim | Method subsection | Experiment | Table / figure |
|---|---|---|---|
| 1, 2 | Twins | Tier-0 sweep | §4.1, Appendix B |
| 3, 4 | Twins; interventions | Tier-0 sweep | Table 1, Figure 1 |
| 5 | Human-edited pairs | 9 twin pairs | Table 2, Figure 2, Appendix C |
| 6, 7 | What the residual carries | E1, E2, E8 | Table 3, Figure 3, Appendix D |
| 8 | What the residual carries | Lexical transplant | §4.4 text |
| 9 | Discussion | Rank check of the head | §5, Appendix A |

## 7. Checker summary

`check_draft.py` on `DRAFT.md` with the default `--numbers-policy observation`: **0 errors**, 1 warning, 5 notes. The warning is the Markdown artifact "8 paragraphs start with 'figure'": the image lines and captions are floats, not prose paragraphs. The checker strips figure and table references before counting, so "Figure 2" is not a number.

| Finding | Decision |
|---|---|
| Numbers in abstract and introduction | Zero by policy. The rewrite states the observations ("twins disagree on a substantial fraction of interventions", "the disagreement grows with the strength") and keeps the quantities in Results. `--numbers-policy quantitative` restores the award-paper warning if the author ever wants numbers back. |
| "abstract makes no evaluative claim" (note) | Deliberate: the claim is a measurement and a divergence, not an outperformance. |
| "introduction refers to figures/tables beyond Figure 1 / Table 1" (note) | Figure 2 and Table 1 exist in the paper; the note is about copied numbers from notes. |
| 7 TODO placeholders | Citation placeholders. See §8. |

Style: abstract 204 words with no digits, stated as findings per dataset and closing on the interpretation for NLP; introduction 530 words, six paragraphs, no digits, no dashes, no participial tails, and the checker's antithesis and short-sentence warnings are cleared.

## 8. TODO list

1. **Citations.** No `refs.bib` in the repository. Seven `[TODO: cite …]` sites plus the reference list. Verify each key in DBLP before adding; ARR desk-rejects hallucinated citations.
2. **Author list and affiliation** for camera-ready; submission stays anonymous.
3. **Figures.** New: `figures/twins/fig1_intervention_agreement.png` and `fig2_human_faithfulness.png`, generated from `results/summary.csv` and the nine `results/twin_human_s*_t*.summary.json` files. Replace with PDF versions and check the axis label clipping in Figure 2 (the y-label is tight to the edge).
4. **Responsible NLP Checklist**: public data only; no human annotators hired; LLM used for drafting and for the automated acceptability audit in the lexical appendix, disclosed.
5. **AI-writing disclosure** in the checklist and Acknowledgements.
6. **Residual-update paragraph**: if you want it to be an experiment, the cheapest version is a least-squares residual on one edited input that reproduces the reference logits; otherwise keep it as a proposition.

## 9. The residual update

Your twin paper already contains the exact result: transforming the intervention with the state, `I^{(g)} = g circ I circ g^{-1}`, replaces `s_S` with `v` and updates `rho' <- rho' + M_{:,S}(v - s_S)` using the pre-intervention `s_S`. The updated twin reproduces the reference intervention exactly (Eq. 10-11 in the twin paper; Eq. 4 in the new method section). The new draft now uses that construction rather than the earlier per-input rank argument.

What is not in this repository is the twin paper's empirical check of the update: 480 paired evaluations, every corrected class prediction agreeing with the reference, maximum logit discrepancy `1.34e-5`. If you want that paragraph in the new paper, add it as its own result with its own N, or re-run the check on the new checkpoints; do not merge it into the 1,002-pair human analysis.

The boundary sentence stays as in the twin paper: the update restores the reference model's output, and the reference model can itself be far from the human judgment (0.056 to 0.314 in the human analysis). Consistency and faithfulness are different requirements.
## 10. Figure plan

| Figure | Content | Status |
|---|---|---|
| 1 | Schematic in the twin-paper layout: original and human-edited inputs, the identical-output banner, and Original/Twin rows with the concept overwrite, the frozen residual, H/H′ and the two outcomes | `figures/twins/fig1_schematic.drawio` (editable) + PNG/PDF preview |
| 2 | Intervention agreement versus mixing strength, four datasets plus CEM | Generated from `summary.csv` |
| 3 | Human faithfulness: reference models versus their twins | Generated from the nine summary JSONs |
| 4 | Context transplant (kernel offsets, matched control) | Existing `figures/lexical/fig1_context_transplant.png` |
| — | Kernel by edit type | Table 3 only |
| — | Probe sensitivity, nulls | Appendix D (text) |

Figure 1 is grounded in one real case: CEBaB `original_id` 2211, edit `2211000002` (food positive), model `runs/cebab-cbm-r16-logits-lr0.001-p8-s0`, twin seed 0, mixing 1.0. Reference 2.05 to 2.76 stars; twin 2.05 to 1.65; human +3. The `.drawio` file is the schema to edit; the PNG/PDF is a render of the same layout from `paper/figures/make_fig1_schema.py`. Its README records the provenance and the export settings.

## 11. Limitations text

The draft's Limitations section covers: architecture scope, human-edit dataset scope, the noise in reference-model correlations, the synthetic nature of the lexical transplants, probe relativity, and the conditional status of the residual-restoration argument.

## 12. Questions for you

1. **Human faithfulness is noisy.** The reference models themselves range from 0.056 to 0.314, so the strongest statement is about variation, not about twins being worse. The draft says this explicitly. If you want a directional claim, we need more model seeds.
2. **IMDB-CAD is nearly invariant** (3.2% disagreement at mix 1). The four-dataset range is honest, but the paper is weakest on that dataset. It may belong in the appendix, with the headline on the three datasets where disagreement is 16.7% to 28.4%.
3. **CEM invariance** is the cleanest result in the paper. It currently supports the architecture boundary. It could be promoted to a named finding ("the residual is the explanation"), at the cost of space.
4. **Title.** "Same Predictions, Different Explanations" keeps the finding; "Twins Disagree" is shorter. The current title is the former.

## 13. Work done in this revision

- Merged the twin/intervention results with the lexical audit. The old probing draft is `DRAFT_probing_v1.md`.
- Ran the 3×3 human-faithfulness sweep (three model seeds × three twin seeds) with `run_cebab_edit_effects.py`; new files `results/twin_human_s{0,1,2}_t{0,1,2}.jsonl` and their summary JSONs. The previous draft had one pair (0.286 vs -0.001); the nine pairs show the effect is bidirectional (model 0.056–0.314, twin -0.005–0.430).
- Generated two figures from existing tables (`summary.csv`, the nine summaries) with matplotlib.
- Verified the residual block rank (5 of 5) for the proposition.
- Re-ran the lexical aspect-sensitivity grid earlier; its output is `results/lexical/e1_probe_sensitivity_aspect.csv` and it is used in Appendix D.
- Imported the twin paper's formal core into the draft and the LaTeX: `g(s,rho)=(s, A rho + M s + t)`, the intervention-gap proposition, and the exact residual update, replacing the looser `B`, `R` notation.
- Wrote `KEEP_FROM_TWINS_APART.md`, the keep/change/drop map for the previous submission.
- Built the ACL LaTeX project in `paper/latex/` (`main.tex`, `sec/*.tex`, three tables, four figures, `refs.bib`) and compiled it with tectonic; 9 pages in review mode, 7 of content.
- Built the Figure 1 schema as a draw.io file plus a rendered preview, from a real CEBaB case, and renumbered the data figures (agreement now Figure 2, faithfulness Figure 3, transplant Figure 4). Added `figures/twins/README.md` with provenance and export settings.
- Added the observation-first numbers policy to the skill: `check_draft.py` takes `--numbers-policy {observation,quantitative}` (default `observation`), and the policy is documented in `SKILL.md`, `references/abstract.md`, `references/introduction.md`, `references/style-rules.md`, `references/claim-calibration.md` and the skill `README.md`.

## 14. Unverified

- Current ARR cycle limits and checklist wording: read from the 2026 CFP; re-check the target cycle.
- Citation metadata: author/year pairs are from the repository's own references and from the literature; verify in DBLP.
- `intervened_agree` aggregation: Table 1 uses `results/summary.csv`, which averages over three model seeds; the tier-0 JSONL files contain additional folds and are not the source of the table. If you want the exact aggregation statement in the paper, check `aggregate.py`.


## 15. Probe-language reframing

The paper is now framed around probe readings rather than concept bottlenecks. Title: "Same Readings, Different Edits: What Linear Probes Leave Undetermined". The abstract and introduction avoid the words concept bottleneck, intervention, twin, residual and reparameterization; the bridge is that a CBM is a linear readout with a consumer on top.

Two checks from the user, answered:

1. **The probes are not the same weights.** The CBM's concept layer is linear on a 256-d LeakyReLU trunk; the lexical probes are logistic regressions on the 768-d MPNet embedding. So the bridge is structural, not an identity: both are linear readouts of a representation, and the argument needs only linearity plus a consumer that can read coordinates the readout ignores. Section 3.2 says this explicitly ("structural rather than an identity of weights"). Making it an identity would require a linear CBM trained directly on the encoder with the same probes, which is a new run.
2. **The CEM has no separate unread channel.** Its consumer reads the concept embeddings themselves, including the coordinates the scoring layer ignores, so a score-preserving transformation is cancelled on both endpoints and an edit leaves no stale copy. That is why the CEM row of Table 1 is flat. This is stated in Section 3.2 and Section 4.2, not just in a table row.

The twin experiment is now one subsection (4.2) plus Table 1 and Figure 2; the lexical results take 4.4 and the discussion. The gap proposition and the residual update remain in the method, with proofs in Appendix B.


## 16. Citation audit

First pass: 12 references, all in Related Work; the introduction had none, and the method, setup and dataset descriptions were uncited. Second pass added the foundational and local citations. The paper now cites 38 works, all cited keys resolve, and there are no `??` in the PDF. Two were added from the older bib the author supplied (`tan2024tuningfreea`, `soares2026scalable`); the key map for merging the two bibs is in `paper/latex/BIB_KEY_MAP.md`.

| Area | Now cited |
|---|---|
| Probing foundations | Alain and Bengio (2017), Tenney et al. (2019), Conneau et al. (2018), Belinkov (2022) |
| Probing removal / control | Ravfogel et al. (2020), Elazar et al. (2021), Hewitt and Manning (2019) |
| Concept-based explanation | Kim et al. (2018), Koh et al. (2020), Espinosa Zarlenga et al. (2022) |
| Text concept models | Tan et al. (2023), Ludan et al. (2024), Sun et al. (2025), Kalampalikis et al. (2026) |
| Interventions | Shin et al. (2023) |
| Faithfulness vs plausibility | Jacovi and Goldberg (2020) |
| Leakage | Mahinpei et al. (2021), Margeloiu et al. (2021), Parisini et al. (2026), Makonnen et al. (2025) |
| Identifiability | Locatello et al. (2019), Khemakhem et al. (2020) |
| Lexical semantics / negation | Horn (1989), Colston (1999), Polanyi and Zaenen (2006), Kassner and Schutze (2020), Hossain et al. (2020) |
| Datasets | Abraham et al. (2022), Borkan et al. (2019), Demszky et al. (2020), Maas et al. (2011), Kaushik et al. (2020), Tan et al. (2023) |
| Encoder and diagnostics | Reimers and Gurevych (2019), Song et al. (2020), Kornblith et al. (2019) |

Deliberately not carried over from the twin paper: Mukherjee et al. (2026), Soares et al. (2026), Tan et al. (2023a, Glime), and Wu and Varshney (2024). They support no claim in this paper; citing them would be padding.

Metadata from the twin paper's reference list: Borkan, Demszky, Kaushik, Koh, Locatello, Khemakhem, Maas, Mahinpei, Margeloiu, Parisini, Makonnen, Reimers, Shin, Song, Tan, Zarlenga. Entries written from memory and worth a DBLP check before submission: Alain and Bengio, Tenney et al., Conneau et al., Kim et al., Jacovi and Goldberg, Kassner and Schutze, Hossain et al., plus the three noted earlier (`colston1999not`, `geiger2024finding`, `tan2023interpreting`).

The compiled paper is now 11 pages: content and Limitations through page 8, references pages 8-10, appendix page 11. The content is at the 8-page limit, so any further citation-driven growth needs a cut elsewhere.

The checker's observation-first numbers policy now ignores years inside author-year citations, so a Markdown draft with `(Koh et al., 2020)` does not trigger a numbers error. The skill copy in `~/.dsh/skills` was resynced.


## 17. Per-section map

| Section | Words | Citation sites | What it cites | State |
|---|---:|---:|---|---|
| Abstract | 219 | 0 | none, by policy | Final; no numbers, no citations |
| 1 Introduction | 514 | 3 | probing foundations, intervention practice, CEBaB | Final |
| 2 Related Work | 576 | 16 | probing, removal/control, concept explanation, text CBMs, interventions, faithfulness, leakage, identifiability, lexical semantics, negation, datasets | Final; the densest section, as it should be |
| 3 Method | 1224 | 6 | probe definition, encoder, CBM, CEM, CKA, CEBaB | Final; the gap is now Proposition 1; proofs in Appendix B |
| 4 Experiments | 1186 | 6 | four datasets, CAD, negation literature | Final; three tables, three figures |
| 5 Discussion | 729 | 2 | intervention practice, faithfulness vs plausibility | Final |
| Limitations | 295 | 0 | own scope | Final |
| 6 Conclusion | 68 | 0 | own | Final |
| Appendix | 377 | 0 | proofs; data citations live in Section 4 | Final |

Citation policy by section: the abstract cites nothing; the introduction cites only the two or three works that frame the question; Related Work carries the bulk; the method cites each borrowed definition once; experiments cite the datasets and the one prior result (negation) that the finding speaks to; the discussion cites the two claims it is arguing against; limitations and conclusion cite nothing because they contain no borrowed claims.

The method's gap is now a formal proposition (`Proposition 1`), matching the twin paper, with the proof in Appendix B. The negation asymmetry in Section 4.4 now cites the negation-in-LMs literature rather than leaving the connection implicit.
