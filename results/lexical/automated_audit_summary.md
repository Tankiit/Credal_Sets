# Automated acceptability audit

Rows: 140; checks: round-trip, CoLA, RoBERTa MLM target plausibility.

- round-trip pass: 140/140
- status: {'pass': 129, 'warn': 11}
- median CoLA P(acceptable), transplant: 0.831
- median CoLA change (transplant - original): -0.004
- median MLM log-prob change: -2.317
- flags: {'cola_drop': 1, 'semantic_outlier': 3, 'cola_low': 10}

| pair | status | CoLA | ΔCoLA | ΔMLM | flags |
|---|---|---:|---:|---:|---|
| excellent->terrible | warn | 0.32 | -0.41 | -6.68 | cola_drop |
| wonderful->terrible | warn | 0.26 | +0.05 | -6.56 | cola_low |
| wonderful->great | warn | 0.22 | +0.00 | +3.13 | cola_low |
| noisy->quiet | warn | 0.28 | -0.10 | -2.78 | cola_low |
| noisy->loud | warn | 0.15 | -0.23 | -0.36 | cola_low |
| friendly->rude | warn | 0.30 | +0.02 | -5.51 | cola_low |
| friendly->kind | warn | 0.28 | +0.00 | -1.39 | cola_low |
| amazing->horrible | warn | 0.24 | -0.05 | -8.74 | cola_low |
| amazing->great | warn | 0.19 | -0.09 | -0.57 | cola_low |
| horrible->amazing | warn | 0.21 | +0.01 | -4.23 | cola_low |
| horrible->awful | warn | 0.20 | +0.00 | -1.96 | cola_low |
