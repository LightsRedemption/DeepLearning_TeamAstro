# Data

## Committed reproducibility sample

`sample_model_ready_splits.npz` is a deterministic subset of the
project's original fixed train-validation-test partitions.

The sample contains:

| Partition | Sources | Feature shape | Target shape |
|---|---:|---:|---:|
| Training | 3,000 | 3,000 x 108 | 3,000 x 5 |
| Validation | 500 | 500 x 108 | 500 x 5 |
| Test | 500 | 500 x 108 | 500 x 5 |

The feature and target arrays use `float32`. Source identifiers use
`int64`. The five targets are `TEFF`, `LOGG`, `FE_H`, `N_O`, and
`AL_FE`.

The sample was selected independently from each existing fixed
partition using seed 42. The partitions were not combined or
resplit. Source identifiers were preserved, and no source-ID overlap
exists among the sampled training, validation, and test partitions.

Generate the sample from the local full model-ready file with:

```bash
python src/create_sample_npz.py \
  --input data/model_ready_splits.npz \
  --output data/sample_model_ready_splits.npz \
  --train-size 3000 \
  --validation-size 500 \
  --test-size 500 \
  --seed 42
```

The generated sample has:

- Compressed size: 1,743,605 bytes, approximately 1.66 MiB
- SHA-256: `673b3291e6b5aa4e477bbe7ffefcc30ae8dfcbae1c81d138b85487a1e5b3e3e8`

## Scope of the sample

The committed sample supports a short CPU training and evaluation
check from a fresh clone. Sample-run metrics are demonstration results
and do not reproduce the final metrics obtained from all 44,650
sources.

The full model-development partitions contain:

| Partition | Sources |
|---|---:|
| Training | 31,255 |
| Validation | 6,697 |
| Test | 6,698 |
| Total | 44,650 |

The full `model_ready_splits.npz`, combined FITS products, and raw Gaia
XP batch files remain local because of their size and acquisition cost.
They are required for regenerating the full research experiments, but
they are not required for the quick sample workflow.

Given the combined XP table and `apogee_training_stratified_100k.csv`,
the full file is rebuilt with:

```bash
python src/build_model_ready_data.py
```

This preprocesses the spectra, writes the labels of the stars with valid
XP to `apogee_training_available_44650.csv`, checks that the seed-42
splits recomputed from that file match `splits/*.csv`, and saves
`model_ready_splits.npz`. On the project data the rebuilt arrays are
identical to the file used for the reported results.
