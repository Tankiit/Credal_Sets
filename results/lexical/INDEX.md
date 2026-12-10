# Lexical-offset experiment outputs

Start here:

- [`REPORT.md`](REPORT.md) — full results, caveats, recommendation, abstract.
- [`PAPER_NOTES.md`](PAPER_NOTES.md) — abstract, figure/table captions, reviewer Q&A.
- [`PAPER_PLAN_LONG.md`](PAPER_PLAN_LONG.md) — the long-paper cut: three claims, controls, section map, abstract.
- [`PIVOT_E9.md`](PIVOT_E9.md) — archive: the lexical-semantics pivot experiment and its negative result (not in the paper).
- [`E9_PREREG.md`](E9_PREREG.md) — the pre-registered prediction, written before E9 was run.
- [`key_numbers.json`](key_numbers.json) — every headline number in one file.

Figures:

- [`fig1_context_transplant`](../../figures/lexical/fig1_context_transplant.png) — E2 headline (context dependence + matched control).
- [`fig2_edit_typology`](../../figures/lexical/fig2_edit_typology.png) — E1 kernel share by edit type.
- [`fig3_withheld_probe`](../../figures/lexical/fig3_withheld_probe.png) — E5 ablation.
- [`fig4_negation_antonym`](../../figures/lexical/fig4_negation_antonym.png) — E3 control.
- [`fig5_probe_sensitivity`](../../figures/lexical/fig5_probe_sensitivity.png) — probe-relative kernel share.
- [`fig6_null_share`](../../figures/lexical/fig6_null_share.png) — non-edit nulls and cancellation-safe share.

Tables:

- [`table1_e1_cebab.md`](table1_e1_cebab.md) — kernel share by edit type.
- [`table2_e2_pairs.md`](table2_e2_pairs.md) — per-substitution context-transplant metrics.
- [`table2b_e2_matched.md`](table2b_e2_matched.md) — probe-range matched control.
- [`table3_e3_templates.md`](table3_e3_templates.md) — negation vs antonym.
- [`table4_e5_withheld.md`](table4_e5_withheld.md) — withheld-probe ablation.
- [`table5_e6_replication.md`](table5_e6_replication.md) — CAD replication.
- [`table6_misc.md`](table6_misc.md) — E4/E7/E8.
- [`e9_summary.md`](e9_summary.md) — E9 regression tables (archive).
- [`null_share_summary.md`](null_share_summary.md) — non-edit nulls and cancellation-safe share.
- [`automated_audit_summary.md`](automated_audit_summary.md) — automated acceptability audit (round-trip, CoLA, MLM).

Audit sheets (need human labels):

- [`e0_human_check_sample.csv`](e0_human_check_sample.csv) — 200 stratified edit pairs.
- [`e2_grammar_sample.csv`](e2_grammar_sample.csv) — 140 transplanted sentences.

Code:

- [`run_lexical_experiments.py`](../../run_lexical_experiments.py) — CLI.
- [`lexical_offsets/`](../../lexical_offsets) — implementation.
