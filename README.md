# tcga-omics-llm

A learning project: build a small transformer language model from scratch and
train it on TCGA cancer multi-omics data.

The data is [MLOmics](https://huggingface.co/datasets/AIBIC/MLOmics), a
preprocessed TCGA benchmark which contains 8,314 patients, 32 cancer types and four
modalities (mRNA, miRNA, DNA methylation, copy number variation).

## Results

### miRNA

These runs use pan-cancer miRNA (383 features, 16 quantile bins per feature) and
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

### All four modalities

One 3-layer, 64-dimensional model reads 128 features from each of mRNA, miRNA,
methylation and CNV as a single sequence of 512 values. It was trained for 100
epochs with 40% of the values masked and, for a quarter of the patients, one
whole modality hidden as well.

The test is to hide one modality completely and predict it from the other
three. The comparison is ridge regression fitted on the training patients.

![Imputing a hidden modality on test patients](docs/figures/imputation.png)

| Hidden modality | Correlation, transformer | Correlation, ridge | Exact bin, transformer | Exact bin, ridge |
| --------------- | ------------------------ | ------------------ | ---------------------- | ---------------- |
| mRNA            | 0.842                    | 0.867              | 32.8%                  | 19.3%            |
| miRNA           | 0.693                    | 0.774              | 23.4%                  | 16.9%            |
| Methy           | 0.671                    | 0.737              | 19.2%                  | 14.1%            |
| CNV             | 0.314                    | 0.544              | 13.3%                  | 11.1%            |

Correlation is measured per feature across the 1,248 test patients and
averaged over the 128 features. Exact bin is the share of values placed in the
right one of 16 bins (chance 6.2%). The transformer is trained to pick bins,
which favours it on that measure; ridge predicts values that are binned
afterwards.

Three checks on why ridge is ahead on correlation:

- Binning is not the reason. Ridge reading the binned values instead of the
  raw ones loses at most 0.008 correlation.
- The masking during training explains little. Hiding 40% of the other three
  modalities at test time, as in training, lowers the transformer's
  correlation by only 0.01 to 0.02.
- The gap is spread over the features. Ridge is ahead on 91% of mRNA features
  and at least 98% of the others, with or without tied values.

For CNV the transformer's predictions vary only 0.29 times as much as the true
values (ridge 0.58), so it mostly predicts each feature's average.

A linear probe for cancer type on the model's 64-dimensional patient embedding
reaches 92.0% test accuracy, against 97.0% for the 512 raw values, 95.4% for
their first 64 principal components and 39% for the same model with random
weights.

## Data licence and citation

MLOmics is released under CC BY 4.0. If you use it, cite:

Yang et al., "MLOmics: Cancer Multi-Omics Database for Machine Learning",
*Scientific Data* 12, 2025. https://www.nature.com/articles/s41597-025-05235-x
