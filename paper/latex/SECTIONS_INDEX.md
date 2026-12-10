# Section map: where each LaTeX part lives

The paper is assembled in `main.tex` as one `\input` per section. Each row below is a paste point: the file, the command that pulls it in, the structure inside, and the floats and labels that belong to that section.

| Section | File | Entry point | Structure | Floats and labels |
|---|---|---|---|---|
| Abstract | `sec/0_abstract.tex` | `\input{sec/0_abstract}` | `abstract` environment only | none |
| 1 Introduction | `sec/1_intro.tex` | `\input{sec/1_intro}` | `\section{Introduction}`, 7 paragraphs | none |
| 2 Related Work | `sec/2_related.tex` | `\input{sec/2_related}` | `\section{Related Work}`, 6 paragraphs incl. `\paragraph{Leakage.}` and `\paragraph{Faithfulness.}` | none |
| 3 Method | `sec/3_method.tex` | `\input{sec/3_method}` | `\section{Probe Readings and Edit Effects}` plus 7 subsections | `figure*` Figure 1 (`fig:schematic`); labels `sec:residual-update`, `sec:kernel` |
| 4 Experiments | `sec/4_experiments.tex` | `\input{sec/4_experiments}` | `\section{Experiments}` plus 5 subsections | Tables 1-3 (`tab:agreement`, `tab:human`, `tab:kernel`); Figures 2-4 (`fig:agreement`, `fig:human`, `fig:context`) |
| 5 Discussion | `sec/5_discussion.tex` | `\input{sec/5_discussion}` | `\section{Discussion}`, 8 paragraphs | none |
| Limitations | `sec/6_limitations.tex` | `\input{sec/6_limitations}` | `\section*{Limitations}`, 5 paragraphs | none |
| 6 Conclusion | `sec/7_conclusion.tex` | `\input{sec/7_conclusion}` | `\section{Conclusion}`, 1 paragraph | none |
| Appendix | `sec/A_appendix.tex` | `\input{sec/A_appendix}` | `\appendix` then 5 sections | labels `app:data`, `app:proofs`, `app:prereg` |

## Cross-references between sections

| From | Refers to | Target |
|---|---|---|
| Introduction | `Figure~\ref{fig:agreement}` | 4 Experiments, Figure 2 |
| Introduction | `Figure~\ref{fig:human}` | 4 Experiments, Figure 3 |
| Method 3.2 | `Figure~\ref{fig:schematic}` | Method, Figure 1 |
| Method 3.2 | `Table~\ref{tab:agreement}` | 4 Experiments, Table 1 |
| Method 3.2 | `Appendix~\ref{app:proofs}` | Appendix B |
| Method 3.3 | `Appendix~\ref{app:proofs}` | Appendix B |
| Discussion | `Section~\ref{sec:residual-update}` | Method 3.4 |
| Discussion | `Appendix~\ref{app:prereg}` | Appendix E |
| Experiments 4.1 | `Appendix~\ref{app:data}` | Appendix A |
| Method 3.5 | `Section~\ref{sec:kernel}` | Method 3.6 |

## Float inventory with files on disk

| Float | Environment | Image file | Caption takeaway |
|---|---|---|---|
| Figure 1 | `figure*` (full width) | `figures/fig1_schematic.pdf` | Same readings, different responses to an edit |
| Figure 2 | `figure` (column) | `figures/fig1_intervention_agreement.pdf` | Pair disagreement grows with the strength |
| Figure 3 | `figure` (column) | `figures/fig2_human_faithfulness.pdf` | Twins differ in agreement with human judgments |
| Figure 4 | `figure` (column) | `figures/fig1_context_transplant.pdf` | The unseen part of a lexical edit is set by the carrier |
| Table 1 | `table` + `resizebox` | none | Edit agreement by dataset and strength |
| Table 2 | `table` + `resizebox` | none | Spearman with the human effect, nine pairs |
| Table 3 | `table` + `\small` + `\setlength{\tabcolsep}{4pt}` | none | Kernel share by edit type |

## Citation sites by section

| Section | Cite commands | Keys |
|---|---:|---|
| Introduction | 3 | probing foundations, Koh, Shin, CEBaB |
| Related Work | 16 | all areas (see `BIB_KEY_MAP.md`) |
| Method | 6 | Belinkov, Alain, Reimers, Song, Koh, Zarlenga, Kornblith, Soares, CEBaB |
| Experiments | 6 | four datasets, CAD, Kassner, Hossain |
| Discussion | 2 | Koh, Shin, Jacovi |

## Working with the files

- Edit sections in `sec/`; `main.tex` should not need to change except for a new section.
- `all_sections.tex` is a generated snapshot of every section in order, for pasting into another document. Do not edit it; edit `sec/`.
- Rebuild: `TECTONIC_CACHE_DIR="$PWD/.tectonic" tectonic -X compile main.tex`.
- If a float moves to another section, move the whole `\begin{figure}` or `\begin{table}` block, not just the `\includegraphics`, and keep the `\label` with it.
