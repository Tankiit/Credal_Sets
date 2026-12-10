# LaTeX draft (ACL style)

Build:

```bash
cd paper/latex
TECTONIC_CACHE_DIR="$PWD/.tectonic" tectonic -X compile main.tex
```

`main.pdf` is produced next to `main.tex`. The cache directory `.tectonic/` holds the downloaded TeX bundle; it is safe to delete.

## Files

| File | Content |
|---|---|
| `main.tex` | Preamble (ACL review mode), title, inputs, bibliography |
| `sec/0_abstract.tex` | Abstract |
| `sec/1_intro.tex` | Introduction |
| `sec/2_related.tex` | Related work |
| `sec/3_method.tex` | Concept models, twins, intervention gap, residual update, human-rating agreement, kernel, controls |
| `sec/4_experiments.tex` | Setup, four result subsections, Table 1 (agreement), Table 2 (human rho), Table 3 (kernel share), Figures 2-4 |
| `sec/5_discussion.tex`, `sec/6_limitations.tex`, `sec/7_conclusion.tex` | Discussion, Limitations (required by ARR), Conclusion |
| `sec/A_appendix.tex` | Data, full grids, controls, pre-registered test |
| `refs.bib` | Ten entries; two are marked TODO verify |
| `acl.sty`, `acl_natbib.bst` | Official ACL style files |
| `figures/` | PDF figures copied from `figures/twins/` and `figures/lexical/` |

## State

- Compiles cleanly: no overfull boxes, no undefined references or citations. Nine pages in review mode: seven of content, then references and the appendix.
- Citations resolve against `refs.bib`. Two entries need verification before submission: `colston1999not` (venue) and `geiger2024finding` (venue and author order).
- Figure 1 is a full-width `figure*` and floats to page 4; the text reference is in Section 3.2.
- The appendix uses `\appendix` and appears after the bibliography, as the ACL style requires.
