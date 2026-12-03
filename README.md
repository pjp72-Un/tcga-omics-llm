# tcga-omics-llm

A learning project: build a small transformer language model from scratch and
train it on TCGA cancer multi-omics data.

The data is [MLOmics](https://huggingface.co/datasets/AIBIC/MLOmics), a
preprocessed TCGA benchmark which contains 8,314 patients, 32 cancer types and four
modalities (mRNA, miRNA, DNA methylation, copy number variation).

## Results

All runs so far use pan-cancer miRNA (383 features, 16 quantile bins per feature) and
a 3-layer, 64-dimensional transformer, except the run marked 128-dim, which has
4 layers and 128 dimensions.

![Prediction loss on validation patients](docs/figures/validation_loss.png)

The masked runs predict hidden values from the rest of the patient
the next-token run predicts each value from the ones before it, in a fixed random
feature order.
The two losses are measured on different tasks, so compare
curves of the same kind.

![Cancer-type accuracy of a linear probe on test patients](docs/figures/probe_accuracy.png)

### Generated patients

The next-token models can generate synthetic patients one value at a time.
Agreement with the 1,248 real test patients:

| Compared sample             | Mean gap | Stds  | Correlations |
| --------------------------- | -------- | ----- | ------------ |
| Real train patients         | 0.029    | 0.974 | 0.981        |
| Generated, 128-dim model    | 0.041    | 0.928 | 0.966        |
| Generated, 64-dim model     | 0.057    | 0.902 | 0.949        |
| Shuffled features           | 0.028    | 0.964 | 0.001        |

Mean gap is the average distance between per-feature means, in standard
deviations (0 = same). Stds and correlations correlate the per-feature
standard deviations and the feature-to-feature correlations (1 = same).
Shuffling each feature across patients keeps its distribution but destroys the
relationships between features.

## Data licence and citation

MLOmics is released under CC BY 4.0. If you use it, cite:

Yang et al., "MLOmics: Cancer Multi-Omics Database for Machine Learning",
*Scientific Data* 12, 2025. https://www.nature.com/articles/s41597-025-05235-x
