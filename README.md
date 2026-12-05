# Sagittarius Stream Stellar Labels from Gaia XP

This project transfers stellar labels from APOGEE DR17 to Gaia DR3 BP/RP XP spectra and applies the selected model to candidate members of the Sagittarius stellar stream.

The predicted labels are:

- effective temperature (`TEFF`)
- surface gravity (`LOGG`)
- metallicity (`FE_H`)
- nitrogen-to-oxygen abundance (`N_O = N_FE - O_FE`)
- aluminum-to-iron abundance (`AL_FE`)

## Quick start: train and evaluate from a fresh clone (CPU, no downloads)

The full model-development data (`data/model_ready_splits.npz`, about 44,650 XP spectra) and the raw XP FITS batches are too large to commit and slow to re-download. A deterministic 4,000-star sample drawn from the same fixed partitions is committed instead:

```text
data/sample_model_ready_splits.npz   (3,000 train / 500 validation / 500 test, ~1.7 MB)
```

After the [environment setup](#environment-setup), run from the repository root:

```bash
python src/run_sample_pipeline.py --device cpu
```

This trains the baseline MLP for 10 epochs on CPU, evaluates it on the sample validation and test partitions, and checks that every expected artifact was written. It takes about 5 seconds on a laptop CPU. Outputs go to `results/sample_run/baseline_mlp/`. Use `--device cuda` on an NVIDIA GPU, `--device mps` on Apple Silicon, or `--device auto` to pick the best available device.

The validation-based Ridge and Extra Trees tuning can also be exercised on the sample (about 20 seconds on a 10-core CPU):

```bash
python src/tune_baselines.py --model all --data data/sample_model_ready_splits.npz --output-dir results/sample_run/metrics --seed 42 --jobs -1
```

Then run the test suite:

```bash
python -m pytest -q
```

Sample-run metrics demonstrate that the code path works. They are not the full 44,650-source research results reported below. To rerun, delete `results/sample_run/` first; the wrapper refuses to overwrite an existing run.

## Current results

### APOGEE-Gaia training data

- 733,901 APOGEE DR17 catalogue rows inspected
- 334,486 sources retained after quality, Gaia-ID, XP-availability, and target-warning filtering
- 48,650 XP sources targeted in the completed batch download
- 44,650 unique XP sources downloaded and accepted
- 4,000 sources unavailable after retries
- 108 normalized XP features per source: 54 BP and 54 RP coefficients
- 0 preprocessing rejections among downloaded rows

### Fixed model partitions

| Partition | Sources |
|---|---:|
| Training | 31,255 |
| Validation | 6,697 |
| Test | 6,698 |
| Total | 44,650 |

The partitions use random seed 42 and are saved under `data/splits/`.

### Models compared

Every model was tuned on the same validation partition, and the held-out test partition was used only for final reporting.

| Model | Validation-based selection | Selected setting | Standardized validation MSE |
|---|---|---|---:|
| Ridge | grid over alpha in {1e-4, ..., 1000} (8 values) | alpha = 100 | 0.459641 |
| Extra Trees (standardized targets) | 27-point grid: trees {200, 300, 500} x max_features {sqrt, 0.5, 1.0} x min_samples_leaf {1, 2, 4} | 500 trees, max_features 1.0, min_samples_leaf 1 | 0.250346 |
| Baseline MLP, hidden `(128, 128)` | early stopping (patience 25), best-epoch checkpoint | epoch 113 | **0.218281** |
| Deeper MLP, hidden `(256, 128, 64)` | early stopping (patience 25), best-epoch checkpoint | epoch 67 | 0.219965 |

The baseline MLP had the lowest validation objective and was selected. Paired bootstrap intervals over validation stars (`results/metrics/bootstrap_model_differences.csv`) show that it is clearly better than tuned Extra Trees (difference -0.032, 95% CI [-0.039, -0.024]); on the test set its MAE is lower for all five targets. Its difference from the deeper MLP is within sampling noise (-0.002, 95% CI [-0.008, +0.005]), so the smaller network was kept. The untuned settings used before PS7 (Ridge alpha 1.0; Extra Trees 300 trees, `sqrt`, leaf 2, raw targets) scored 0.461014 and 0.356090.

Extra Trees is fitted to standardized targets, like Ridge and the MLPs. A multi-output tree picks each split by the squared error summed over the five labels, so with raw targets Teff (standard deviation 579 K) outweighs the abundances (0.14 to 0.35 dex) by more than a million to one in squared error, and the splits are chosen almost entirely for Teff. An earlier version fitted raw targets: it scored 0.308776 with the same selected settings, had a lower test Teff MAE (71.8 K vs 79.4 K) and clearly worse errors for every other label. Those results are kept in `results/raw_target_extra_trees/`.

### Selected-model test results

| Target | MAE | RMSE | R2 |
|---|---:|---:|---:|
| `TEFF` | 76.323 K | 115.708 K | 0.9601 |
| `LOGG` | 0.1721 | 0.2518 | 0.9402 |
| `FE_H` | 0.0838 | 0.1281 | 0.8629 |
| `N_O` | 0.0978 | 0.1600 | 0.4787 |
| `AL_FE` | 0.0552 | 0.0837 | 0.6324 |

### Sagittarius application results

- 29,886 XP rows received predictions
- 27,106 predictions matched the final Sagittarius DR3 XP catalogue
- 2,780 predictions were retained separately for provenance auditing
- 319 matched rows were flagged outside at least one training-label range
- 26,787 matched, in-domain rows remain in the conservative science catalogue

The primary science-ready output is:

```text
results/sgr_science_catalog_in_training_domain.csv
```

## Repository layout

```text
.
├── README.md
├── report_ps7.pdf
├── requirements-ps6.txt
├── src/
│   ├── build_training_set.ipynb
│   ├── reading_catalog_ps4.ipynb
│   ├── combine_training_xp.py
│   ├── create_splits.py
│   ├── preprocessing.py
│   ├── build_model_ready_data.py   # features + labels + splits -> model-ready NPZ
│   ├── create_sample_npz.py        # builds the committed 4,000-star sample
│   ├── run_sample_pipeline.py      # quick CPU train/evaluate on the sample
│   ├── device.py                   # cpu / cuda / mps / auto selection
│   ├── models.py
│   ├── train_model.py
│   ├── tune_baselines.py           # validation grid search for Ridge and Extra Trees
│   ├── evaluate_model.py
│   ├── regenerate_comparison.py    # comparison table and figures after tuning
│   ├── bootstrap_comparison.py     # paired bootstrap CIs between models
│   ├── predict_sagittarius.py
│   └── build_sgr_catalog.py        # range flags and catalogue join for Sagittarius
├── tests/
├── data/
│   ├── README.md
│   ├── sample_model_ready_splits.npz
│   ├── splits/
│   ├── apogee_xp_batch_progress.csv
│   └── apogee_xp_download_summary.json
└── results/
    ├── baseline_mlp/
    ├── deeper_mlp/
    ├── metrics/                    # tuning grids and bootstrap intervals
    ├── figures/
    ├── model_comparison.csv
    ├── validation_model_comparison.csv
    ├── model_selection_summary.json
    ├── sgr_predictions_with_catalog.csv
    └── sgr_science_catalog_in_training_domain.csv
```

Large FITS batches, combined FITS products, `data/model_ready_splits.npz`, and the fitted tuned-baseline models (`results/tuned_baselines/`, about 1.3 GB for Extra Trees) are generated locally and excluded from Git. The committed sample is enough to run training, tuning, and evaluation; see [Quick start](#quick-start-train-and-evaluate-from-a-fresh-clone-cpu-no-downloads).

## Environment setup

The project was run with Python 3.11. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ps6.txt
```

Alternatively, with Conda:

```bash
conda create -n sgr-xp python=3.11 -y
conda activate sgr-xp
python -m pip install -r requirements-ps6.txt
```

For notebook use in VS Code:

```bash
python -m ipykernel install --user --name sgr-xp --display-name "sgr-xp"
```

## Data construction

### Sagittarius catalogue and XP products

Open and run:

```text
src/reading_catalog_ps4.ipynb
```

The notebook obtains the Vasiliev Sagittarius catalogue, maps Gaia DR2 identifiers to Gaia DR3, separates unique and ambiguous matches, retains unique DR3 sources with XP continuous spectra, and downloads XP products in restart-safe batches.

### APOGEE training metadata and XP download

Open and run:

```text
src/build_training_set.ipynb
```

The notebook:

1. loads APOGEE DR17 `allStarLite-dr17-synspec_rev1.fits`;
2. computes `N_O = N_FE - O_FE`;
3. applies the quality and target-warning policy;
4. verifies Gaia source IDs;
5. requires XP continuous availability;
6. constructs the stratified download selections; and
7. downloads XP products in restart-safe batches.

Do not rerun completed download cells unless missing batches are intentionally being retried.

## Combining downloaded APOGEE XP batches

From the repository root:

```bash
python src/combine_training_xp.py --batch-dir data/apogee_xp_batches_stratified_core_50k --pattern 'apogee_xp_*.fits' --requested data/apogee_training_stratified_100k.csv --output data/apogee_dr17_xp_training_combined.fits --source-col source_id --bp-col bp_coefficients --rp-col rp_coefficients
```

The completed run produced 44,650 unique rows with valid 55-element BP and RP coefficient arrays.

## Building the model-ready data

One command turns the combined XP table into the arrays every model trains on:

```bash
python src/build_model_ready_data.py
```

It reads `data/apogee_dr17_xp_training_combined.fits` and `data/apogee_training_stratified_100k.csv`, then:

1. converts each star's 55 BP and 55 RP coefficients into 108 features with `src/preprocessing.py`, dividing coefficients 1 through 54 by coefficient 0 separately for BP and RP (the same function Sagittarius inference uses);
2. keeps the label rows of stars with valid features, in file order, and writes them to `data/apogee_training_available_44650.csv`;
3. recomputes the seed-42 source-ID splits from that file with `create_splits.py` and checks they match the committed `data/splits/*.csv` exactly (if no split files exist, it writes them); and
4. saves the float32 features and targets for each partition to `data/model_ready_splits.npz`.

Expected counts:

```text
train: 31,255
validation: 6,697
test: 6,698
```

The NPZ holds `X_train`, `y_train`, `train_source_ids`, the same three arrays for `validation` and `test`, and `target_names`. The script refuses to replace an existing NPZ unless `--overwrite` is given. To check a rebuild against an existing file without replacing it:

```bash
python src/build_model_ready_data.py --available-output results_local_test/available.csv --output results_local_test/model_ready_splits.npz --compare-to data/model_ready_splits.npz
```

On the project data this reproduces every array of the NPZ used for the reported results exactly.

## Training models on the full data

All commands below assume `data/model_ready_splits.npz` exists. Without it, substitute `data/sample_model_ready_splits.npz` and a separate `--output-root` (for example `results/sample_run`) to run the same commands on the committed sample.

### Choosing a device

The MLP commands take `--device cpu`, `--device cuda` (NVIDIA), `--device mps` (Apple Silicon), or `--device auto` (CUDA, then MPS, then CPU). The commands below use `--device cpu` so they run on any machine. Requesting an accelerator that is not available stops with an error rather than silently falling back. The reported MLP results were trained on `mps`. A GPU is not needed: on an Apple M-series laptop CPU the full-data baseline MLP runs at about 0.16 s per epoch, so the complete early-stopped run finishes in well under a minute. Small floating-point differences across devices are expected.

### Step 1: tune Ridge and Extra Trees on the validation partition

```bash
python src/tune_baselines.py --model all --data data/model_ready_splits.npz --output-dir results/metrics --seed 42 --jobs -1
```

This loads only the training and validation arrays, scores every candidate by standardized validation MSE, and writes `results/metrics/ridge_validation_search.csv`, `results/metrics/extra_trees_validation_search.csv`, and `results/metrics/baseline_validation_search_summary.json`. The 27 Extra Trees fits take a few minutes on a multi-core CPU.

### Step 2: refit the selected baselines and evaluate on the test partition

Ridge (selected alpha = 100):

```bash
python src/train_model.py --model ridge --data data/model_ready_splits.npz --output-root results/tuned_baselines --ridge-alpha 100 --seed 42
```

Extra Trees (selected 500 trees, max_features 1.0, min_samples_leaf 1):

```bash
python src/train_model.py --model extra_trees --data data/model_ready_splits.npz --output-root results/tuned_baselines --extra-trees-estimators 500 --extra-trees-max-features 1.0 --extra-trees-min-samples-leaf 1 --extra-trees-jobs -1 --seed 42
```

### Step 3: train the MLPs with early stopping

Baseline MLP:

```bash
python src/train_model.py --model baseline_mlp --data data/model_ready_splits.npz --output-root results --max-epochs 200 --batch-size 256 --checkpoint-epochs 10,25,50,100,200 --device cpu --seed 42
```

Deeper MLP:

```bash
python src/train_model.py --model deeper_mlp --data data/model_ready_splits.npz --output-root results --max-epochs 200 --batch-size 256 --checkpoint-epochs 10,25,50,100,200 --device cpu --seed 42
```

Replace `--device cpu` with `--device cuda` on an NVIDIA GPU or `--device mps` on Apple Silicon.

Both MLPs use Adam, standardized training features and targets, validation-based early stopping (patience 25), scheduled checkpoints, and a separately saved best-validation checkpoint.

### Step 4: rebuild the comparison and bootstrap intervals

```bash
python src/regenerate_comparison.py
```

```bash
python src/bootstrap_comparison.py
```

The first writes `results/model_comparison.csv`, `results/validation_model_comparison.csv`, `results/model_selection_summary.json`, and the comparison figures. The second writes paired bootstrap 95% intervals for model differences to `results/metrics/bootstrap_model_differences.csv`.

## Sagittarius inference

The selected baseline MLP requires:

```text
results/baseline_mlp/best_model.pt
results/baseline_mlp/feature_scaler.joblib
results/baseline_mlp/target_scaler.joblib
```

Run inference with:

```bash
python src/predict_sagittarius.py --input data/vasiliev_sgr_xp_combined.fits --model results/baseline_mlp/best_model.pt --feature-scaler results/baseline_mlp/feature_scaler.joblib --target-scaler results/baseline_mlp/target_scaler.joblib --output results/sgr_preliminary_predictions.csv --device cpu
```

As with training, `--device cuda`, `--device mps`, or `--device auto` can replace `--device cpu`.

The prediction output contains:

```text
source_id
pred_TEFF
pred_LOGG
pred_FE_H
pred_N_O
pred_AL_FE
```

Then flag out-of-range predictions and attach them to the Sagittarius catalogue:

```bash
python src/build_sgr_catalog.py
```

This flags each predicted label outside the label range of the 44,650 APOGEE stars in `data/model_ready_splits.npz` (all three partitions), joins the predictions to `data/sgr_dr3_xp_matches.csv` by DR3 `source_id`, and writes:

| File | Rows | Contents |
|---|---:|---|
| `results/sgr_predictions_with_quality_flags.csv` | 29,886 | every prediction with per-target range flags |
| `results/sgr_predictions_in_training_domain.csv` | 29,531 | predictions with no flag |
| `results/sgr_predictions_with_catalog.csv` | 27,106 | predictions matched to the catalogue |
| `results/sgr_predictions_unmatched_to_catalog.csv` | 2,780 | predictions for sources not in the final catalogue |
| `results/sgr_science_catalog_in_training_domain.csv` | 26,787 | matched and unflagged: the science catalogue |
| `results/sgr_prediction_quality_summary.csv` | 5 | per-target ranges and flag counts |

Flagged predictions are kept with their flags but left out of the science catalogue. The 2,780 unmatched predictions come from XP spectra downloaded in an earlier catalogue run for sources that are not unambiguous DR2-to-DR3 matches in the final one. The script reproduces the committed catalogue files byte for byte.

## Tests

Run:

```bash
python -m pytest -q
```

Current result:

```text
47 passed
```

The suite covers XP preprocessing, the committed sample's schema and partition integrity, device resolution, that both baseline searches evaluate every candidate without touching the test partition, that Extra Trees results do not depend on the units of the targets, the bootstrap comparison, the model-ready-data and Sagittarius-catalogue rebuild scripts, and a short CPU smoke test of the sample pipeline.

## Report

The current (PS7) report is:

```text
report_ps7.pdf
```

It covers dataset construction, preprocessing, the validation-tuned comparison of Ridge, Extra Trees, and two MLPs, held-out MAE/RMSE/R2 results with bootstrap intervals, the selected baseline MLP, Sagittarius inference accounting, limitations, and reproduction instructions. Earlier problem-set reports (`report_ps2.pdf` to `report_ps6.pdf`) are kept for reference.

## Important generated files

### Compact files retained in Git

```text
data/sample_model_ready_splits.npz
data/splits/*.csv
results/model_comparison.csv
results/validation_model_comparison.csv
results/model_selection_summary.json
results/metrics/*.csv
results/metrics/baseline_validation_search_summary.json
results/deeper_mlp/*.json
results/baseline_mlp/best_model.pt
results/baseline_mlp/feature_scaler.joblib
results/baseline_mlp/target_scaler.joblib
results/figures/*.png
results/sgr_predictions_with_catalog.csv
results/sgr_science_catalog_in_training_domain.csv
```

### Large local files not normally committed

```text
data/apogee_xp_batches_stratified_core_50k/
data/apogee_dr17_xp_training_combined.fits
data/model_ready_splits.npz
results/tuned_baselines/
results/sample_run/
results_local_test/
```

## Common issues

### Gaia DataLink HTTP 503 or closed connection

Gaia DataLink can be temporarily unavailable. Keep completed batch files and rerun only the restart-safe download section. Existing nonempty batches are detected and skipped.

### No XP files found

The notebooks run from `src/`, while the data directory is at the repository root. From a notebook in `src/`, use `../data/...`. From the repository root, use `data/...`.

### Missing Python packages

Activate the intended environment and reinstall:

```bash
source .venv/bin/activate
python -m pip install -r requirements-ps6.txt
```

### Requested GPU unavailable

If `--device cuda` or `--device mps` stops with "was requested but is not available", check what PyTorch can see:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

Use `--device cpu` (works everywhere) or `--device auto` instead.

## Data sources

- VizieR catalogue `J/MNRAS/501/2279`
- APOGEE DR17 `allStarLite-dr17-synspec_rev1.fits`
- Gaia DR3 `gaia_source`
- Gaia DR3 `dr2_neighbourhood`
- Gaia DR3 XP continuous products through Gaia DataLink

## Generative AI acknowledgment

Microsoft Copilot (GPT-5.6) was used throughout the project to help debug code, organize scripts and this README, explain machine-learning concepts, and revise the report and presentation. Claude Code (Anthropic, Claude Opus 5.5) was used during the final revision to check the repository against the instructor's feedback, rewrite the reproduction commands in this README for CPU and CUDA, and write `src/bootstrap_comparison.py` and its tests. All experiments were run from this repository, every reported number was checked against the saved outputs, and the authors reviewed all AI-assisted code and text. The full statement is in `report_ps7.pdf`.

## Authors

Giovanny Rosales and Hunter Morgan
