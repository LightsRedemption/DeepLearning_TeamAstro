# Superseded Extra Trees results (raw targets)

These files are from the Extra Trees runs that fitted the trees to raw,
unscaled targets, before the change that fits them to standardized
targets. They are kept so the comparison in the report can be checked.

| File | Contents |
|---|---|
| `extra_trees_validation_search.csv` | 27-configuration validation search, raw targets |
| `baseline_validation_search_summary.json` | search summary (Ridge part unchanged) |
| `validation/metrics.json`, `test/metrics.json` | selected model (500 trees, max_features 1.0, leaf 1) |
| `model_comparison.csv` | four-model comparison with the raw-target Extra Trees |
| `bootstrap_model_differences.csv` | paired bootstrap intervals with the raw-target Extra Trees |

With raw targets, Teff (standard deviation 579 K) dominates the summed
squared error that a multi-output tree minimizes, so the splits are chosen
almost entirely for Teff. The current results are in `results/metrics/`,
`results/model_comparison.csv`, and `results/tuned_baselines/extra_trees/`.
