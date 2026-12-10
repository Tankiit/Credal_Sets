# Reproducing the experiments

Every number, table and figure in the paper can be regenerated from this branch. The trained checkpoints, the sweep results and the per-edit CSVs are tracked; the raw datasets and the embedding cache are not, because they are large and downloadable.

## 1. Environment

```bash
git clone https://github.com/Tankiit/Credal_Sets.git
cd Credal_Sets
git checkout arr_october

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# install torch for your CUDA/CPU build, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu130
```

The encoder is `sentence-transformers/all-mpnet-base-v2`, downloaded by `transformers` on first use. Set `HF_HOME` if you want it outside the default cache. Python 3.12 was used.

## 2. Data

```bash
python download.py all      # cebab goemotions civil_comments imdb_cad
```

This writes `data/<dataset>/`. Features are embedded once and cached at `cache/<dataset>/<encoder>/<split>.pt`; the first run of any experiment pays that cost, later runs reuse it.

## 3. Checkpoints

The checkpoints used in the paper are tracked under `runs/`, two files each (`model.pt`, `metrics.json`):

- `runs/cebab-cbm-r16-logits-lr0.001-p8-s{0,1,2}` — the residual CBM used for Tables 1-2 and Figure 1.
- `runs/cebab-cem-lr0.001-p8-s{0,1,2}` — the CEM control.
- `runs/{civil_comments,goemotions,imdb_cad}-{cbm,cem}-lr0.001-p8-s{0,1,2}` — the other three datasets of Table 1.
- The modal sweep metrics for the 24-run replication live in `results/modal_artifacts/*.metrics.json`.

`runs/` is about 100 MB, so the clone is not small. If you only need the lexical results, skip it; they do not load checkpoints.

## 4. Table 1: agreement by dataset and strength

```bash
python aggregate.py --jsonl results/tier0.jsonl
```

The `TABLE AGREE` block is Table 1. Expected means at strength 1.0: CEBaB 0.7156, Civil Comments 0.8333, GoEmotions 0.7367, IMDB-CAD 0.9678; at strength 2.0: 0.5778, 0.7294, 0.5611, 0.9206. The CEM rows are 1.0 at every strength. The command also rewrites `results/link_cka_agree.pdf`.

## 5. Table 2: human-rating agreement, nine twin pairs

```bash
for s in 0 1 2; do
  for t in 0 1 2; do
    python run_cebab_edit_effects.py \
      --run runs/cebab-cbm-r16-logits-lr0.001-p8-s$s \
      --mix 1 --seed $t \
      --out results/twin_human_s${s}_t${t}.jsonl
  done
done
```

About 8 seconds per run from cached features. Spot check (`s0`, twin `t0`): `n_pairs=1002`, `model_human_spearman=0.2890`, `twin_human_spearman=-0.0054`, `mean_abs_twin_model_effect_gap=0.2652`, `label_change_disagreements=264`. The committed `results/twin_human_s0_t0.summary.json` matches.

## 6. Table 3 and the kernel numbers

```bash
python run_lexical_experiments.py --experiments e1 --dataset cebab
python run_lexical_experiments.py --experiments e6 --dataset imdb_cad
python run_lexical_experiments.py --experiments e2 e8        # context, static vs contextual
python -m lexical_offsets.sensitivity_aspect                 # aspect + full sensitivity grid
```

- E1 writes `results/lexical/e1_summary_cebab.json` and `table1_e1_cebab.md`; check `full.mean = 0.2983` (29.8%) and `aspect.mean = 0.5055` (50.5%).
- E6 writes the CAD-IMDb row; check `0.245`.
- E2/E8 produce the transplant numbers: `good -> bad` from -3.44 to +1.10, static MAE 0.687 against 0.197, residual 0.270.
- `sensitivity_aspect` writes `results/lexical/e1_probe_sensitivity_aspect.csv`; expected `primary_aspect=0.5055`, `primary_full=0.2983`, `aspect_min..max = 0.384..0.841`, `full_min..max = 0.216..0.749`.

The null calibration, the positive control and the withheld-probe numbers are printed by E1 and summarised in `results/lexical/REPORT.md`.

## 7. Figures

```bash
python paper/figures/make_fig1_schema.py    # Figure 1 (drawio + png/pdf)
python paper/figures/make_twin_figures.py   # Figures 2 and 3
python -m lexical_offsets.plots             # Figure 4 and the lexical figures
```

`make_twin_figures.py` reads `results/summary.csv` and the nine `results/twin_human_s*_t*.summary.json` files; it reproduces the committed PNGs byte for byte on the authoring machine. `make_fig1_schema.py` regenerates the editable `figures/twins/fig1_schematic.drawio` and its PNG/PDF.

## 8. The paper

```bash
cd paper/latex
TECTONIC_CACHE_DIR="$PWD/.tectonic" tectonic -X compile main.tex
```

Produces `main.pdf` (11 pages in review mode). The TeX cache is downloaded on first build and can be deleted afterwards.

## 9. Tests

```bash
python -m unittest lexical.test_manifest lexical.test_natural lexical.test_scale_agreement \
                   lexical.test_arch_table lexical.test_twins_labels lexical.test_annotation
```

## 10. Seeds and runtime

- Model seeds 0, 1, 2; twin seeds 0, 1, 2; mixing strengths {0, 0.5, 1, 2}; rotation 1.0; shift 0.0.
- Training: 50 epochs, three seeds per dataset and consumer.
- The lexical suite runs in about a minute from cached embeddings; the nine twin runs take about a minute in total; the full training replication is about 2 GPU-hours.

## 11. What is not tracked

- `data/`, `cache/`, `.hf/`: regenerated by Section 2.
- `natural-work/`: a paused cohort that no claim depends on.
- `scalar_adjs/`: the published scalar-adjective inventory used only by the intensity-ladder appendix; clone `https://github.com/ainagari/scalar_adjs` and check out `b6c4194285e3fa6324aec0babe17b3c3c65038e1` if you need it.
- Large per-edit CSVs are tracked (`results/lexical/*.csv`); the 24 files total about 13 MB.
- `results/lexical/e2_vectors/` (19 MB of carrier vectors) and the `scalar_adjs/` clone (40 MB) are gitignored; both are regenerated or cloned as above.
