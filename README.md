# tcga-omics-llm

A learning project: build a small transformer language model from scratch and
train it on TCGA cancer multi-omics data.

The data is [MLOmics](https://huggingface.co/datasets/AIBIC/MLOmics), a
preprocessed TCGA benchmark covering 8,314 patients, 32 cancer types and four
modalities (mRNA, miRNA, DNA methylation, copy number variation).

## Results

![Masked-prediction loss on validation patients](docs/figures/validation_loss.png)

![Cancer-type accuracy of a linear probe on test patients](docs/figures/probe_accuracy.png)

## Data licence and citation

MLOmics is released under CC BY 4.0. If you use it, cite:

Yang et al., "MLOmics: Cancer Multi-Omics Database for Machine Learning",
*Scientific Data* 12, 2025. https://www.nature.com/articles/s41597-025-05235-x
