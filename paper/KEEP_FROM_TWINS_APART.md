> Note: the new draft now uses probe language (readings, edits, consumers) instead of CBM language. The table below keeps the old names so it maps onto the previous submission.

# What to keep from *Twins Apart*

Source: `_ARR_Jan_2027__Concept_Readout.pdf` (16 pages, anonymous ACL submission), read in full.

Verdict: keep the **formal core** and the **evaluation logic** from the twin paper. The new paper adds the lexical measurement that explains *why* the residual matters; it does not replace the formal core. Most of the old paper survives, with a changed headline and two honest corrections.

## 1. Keep

| # | What | Where it goes | Why |
|---|---|---|---|
| 1 | The formal setup: `z=[s;ρ]`, `H(s,ρ)=W_s s + W_ρ ρ + b`, task + concept loss | Method §3.1 | The new draft's `B`, `R`, `W_c`, `W_r` notation was looser. Your notation matches the figure and the code (`residual_dim=16`). |
| 2 | The twin family `g(s,ρ)=(s, Aρ+Ms+t)`, `E'=g∘E`, `H'=H∘g^{-1}`, exactness for every input | Method §3.2 | This is the paper's central construction; it is cleaner than the SVD-based `B` in the previous draft, and the proof is two lines. |
| 3 | The mixing parameter `M=μM_0` and the stale-copy reading | Method §3.2, Figure 1 | The single knob that produces the whole phenomenon. The new Figure 1 already shows it as `ρ` vs `ρ′`. |
| 4 | **Proposition 1 (intervention gap)**: `D_{S,v}=W_ρ A^{-1} M_{:,S}(s_S−v)`, zero iff `W_ρ A^{-1} M_{:,S}=0` | Method §3.3 | This is the strongest theoretical result in either draft. It predicts when twins *must* agree, and it is what a theory reviewer will look for. |
| 5 | **The residual update** `ρ' ← ρ' + M_{:,S}(v−s_S)` (Eq. 10–11 in the old paper) | Method §3.4 | It is the exact mechanism behind "a residual update can restore a chosen reference intervention", and it turns the old abstract's claim into a theorem. The new draft's earlier rank argument was weaker and per-input; this one is exact and transformation-based. |
| 6 | **Two evaluation targets**: agreement with human ratings vs agreement with the classifier's text-edit effect | Method §3.5, Discussion | The sharpest conceptual distinction in the old paper. It prevents the new draft's conflation of "faithfulness" with human-rating correlation. |
| 7 | The 1,002-pair CEBaB design (272 originals, edited annotations drive the overwrite) | Method §3.5, Experiments §4.4 | Same design used in the new results; keep it identical so the numbers stay comparable. |
| 8 | The control families: vanilla, residual-only (`M=0`), probability-head, CEM | Method §3.7 | The CEM control is now the architecture boundary in the new paper. Keep the others as the invariance cases. |
| 9 | The four-dataset design (CEBaB, GoEmotions, Civil Comments, IMDB) and three seeds | Experiments §4.1 | The new repo sweep matches this design; keeping it makes both papers comparable. |
| 10 | The limitations about constructed twins, the transformation family, and post-hoc human analysis | Limitations | These are exactly the caveats a reviewer will raise, already phrased well. |
| 11 | The ethics/AI-assistance paragraphs | Back matter | ARR requires the checklist; the text is ready and honest. |
| 12 | The reference list | `refs.bib` | It contains the works the new draft cites (CEBaB, Koh, Zarlenga, Tan, Demszky, Borkan, Locatello, Khemakhem, Mahinpei, Margeloiu, Shin). Reuse it rather than rebuild. |

## 2. Change

| # | What | Old paper | New paper | Why |
|---|---|---|---|---|
| 1 | Headline | Twin disagreement + residual update | Twin disagreement **plus what the residual carries** (kernel share, context dependence) | The old paper shows *that* twins differ; the new one shows *why* it matters for lexical meaning. The kernel measurement is the new contribution. |
| 2 | Contribution 1 | "Conditions for intervention agreement" | Same proposition, **plus** the probe-relative kernel audit | The proposition is theory; the audit is the measurement that connects it to text. |
| 3 | Contribution 3 | "Agreement can vary across twins" | Same, **plus** the two-sided result (twins better and worse than their reference) | The old paper reported variation; the 3×3 sweep shows the direction is not fixed, which is a stronger statement against reading twin agreement as faithfulness. |
| 4 | Metric language | Spearman with human ratings is called one target; text-edit MAE is another | Call the Spearman "human-rating agreement", never "faithfulness" | The new draft used "faithfulness" for both; the old paper is right that they are different quantities. |
| 5 | Probability-head control | Reported invariant | Report CEM as the measured invariant; note the probability-head control needs the old paper's cohort | The repo's tier-0 sweep only ran the probability head at mixing 0, so the new paper cannot claim invariance at `μ>0` from its own data. |
| 6 | Dataset name | IMDB-C | IMDB-CAD | The repo's dataset is `imdb_cad` (IMDB-C concepts + CAD pairs). State the composition; the old paper's IMDB-C and the new IMDB-CAD are close but not identical. |
| 7 | Abstract | "A residual update can restore..." as a listed result | Keep the result, but frame it as **consistency, not faithfulness** | The old abstract's last sentence already says this; make it the explicit boundary of the update rather than a separate deliverable. |
| 8 | Numbers | Old cohort numbers (e.g., 480 paired evaluations, max 1.34e-5) | New repo numbers (28.4% disagreement, 0.056–0.430 Spearman) | Do not mix cohorts. If you keep the old residual-update check, report it as a separate verification with its own N. |

## 3. Drop

- The old paper's framing of the residual update as a *solution*. It restores the reference, and the reference can be the least faithful model; the new Discussion makes this the point.
- The old paper's claim that all three control families "preserve intervention outputs" without the new paper's scope note. Keep CEM; mark the rest as the old cohort or re-run them.
- The old Table 2 (three example reviews) as a *main* table. The new Figure 1 does that job with one example and class outcomes; the other examples can go to the appendix if wanted.
- The old abstract's sentence order (it buries the human-edit result); the new abstract ends on the interpretation for NLP.

## 4. Concrete material to move across

Equations (adapt numbering):

```latex
g(s,\rho) = (s, A\rho + Ms + t)
D_{S,v}(x) = W_\rho A^{-1} M_{:,S}\,(s_S(x)-v)
\rho' \leftarrow \rho' + M_{:,S}(v-s_S)
```

Sentences worth keeping nearly verbatim:

- "An intervention-based explanation can therefore depend on the internal parameterization even when the text-classification function and supervised concept probabilities are fixed."
- "The compensated head cancels it before intervention, but the overwrite leaves it unchanged."
- "Consistency across twins and faithfulness to text edits are distinct requirements."
- "The reference operation matches the classifier's response to an actual text change" (as the definition of the second target).

## 5. Open reconciliation before submission

1. **Text-edit faithfulness.** The old paper measures `E_text = mean |δ_int − δ_text|` (Eq. 12–13) and rank-agrees it with human-rating Spearman (old Table 1). The new paper reports only human-rating Spearman. If you want the old paper's stronger result, compute `δ_text` for the nine twins from the cached features (it is the shared classifier response to the edited text) and add one table column. This is cheap and would merge the two papers' best evidence.
2. **Residual-update verification.** The old paper has 480 paired evaluations with max discrepancy `1.34e-5`. The new paper states the update as a construction. Either cite the old verification as a separate cohort with its N, or re-run it on the new checkpoints.
3. **Probability-head control.** Re-run it at `μ>0` if you want the old claim in the new paper; otherwise scope the boundary to CEM.
4. **IMDB-C vs IMDB-CAD.** Decide one name and one dataset description; the old paper says IMDB-C, the repo says IMDB-CAD.
