# Figure files for the twins paper

| File | What it is |
|---|---|
| `fig1_schematic.drawio` | **Editable schema for Figure 1.** Open at app.diagrams.net (File > Open) or in the draw.io desktop app. |
| `fig1_schematic.png` / `.pdf` | Render of the same layout, produced by `paper/figures/make_fig1_schema.py` (matplotlib). Use for preview; export the final figure from the drawio file if you edit it. |
| `fig1_intervention_agreement.png` / `.pdf` | Figure 2: intervention agreement versus mixing strength, from `results/summary.csv`. |
| `fig2_human_faithfulness.png` / `.pdf` | Figure 3: reference versus twin Spearman with the human effect, from the nine `results/twin_human_s*_t*.summary.json` files. |

## Figure 1 structure

The layout follows the twin-paper figure:

1. **Top row.** Two cards. Left: the original review, which is the input to both models. Right: the human-edited review, which supplies the food annotations. An arrow labelled *human edit* connects them.
2. **Banner.** "Same original input: identical concept probabilities and task predictions before the edit."
3. **Original row.** The food-concept overwrite (`food_pos: on`, `food_neg: off`), `Residual ρ held fixed`, head `H`, then the two outcomes: expected rating increases, predicted class changes.
4. **Twin row.** The same overwrite, `Residual ρ′ held fixed`, head `H′`, then expected rating decreases slightly, predicted class stays the same.
5. **Note.** The twin's residual keeps the original concept values; the overwrite does not reach it.

## Provenance

Canvas 620 x 300, the proportions of a full-width ACL figure at 6.8 in; fonts are 8.5 to 10.5 px, roughly 7 to 8 pt at that width.

- CEBaB `original_id` 2211, `edit_id` 2211000002 (food, positive).
- Original review: "The food was disappointing, very bland." Food concepts before the edit: `food_pos = 0`, `food_neg = 1`.
- Human-edited review: "The food was great, very tasty." Food concepts after the edit: `food_pos = 1`, `food_neg = 0`. Human star change: +3.
- Model `runs/cebab-cbm-r16-logits-lr0.001-p8-s0`; twin mixing 1.0, twin seed 0.
- Reference: 2.05 to 2.76 stars (+0.71), predicted class 2 to 3.
- Twin: 2.05 to 1.65 stars (-0.40), predicted class 2 to 2.
- The figure shows one twin seed; twin seed 1 reaches 3.00 stars, which is the variation discussed in Section 4.

## Editing and export

1. Open `fig1_schematic.drawio`.
2. The two row backgrounds are plain rectangles; the chips, heads, outcomes and labels are separate cells, so each can be moved or restyled.
3. Keep the canvas at 620 x 300 and the fonts between 8.5 and 10.5 px if the figure must stay at 6.8 in. If you enlarge the canvas, scale the fonts with it.
4. Export as PDF or PNG at 300 dpi (`File > Export as`).

Regenerate the PNG/PDF preview after editing `paper/figures/make_fig1_schema.py`:

```bash
python3 paper/figures/make_fig1_schema.py
```
