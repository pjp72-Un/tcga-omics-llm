# tcga-omics-llm

A learning project: build a small transformer language model from scratch and
train it on TCGA cancer multi-omics data.

The data is [MLOmics](https://huggingface.co/datasets/AIBIC/MLOmics), a
preprocessed TCGA benchmark covering 8,314 patients, 32 cancer types and four
modalities (mRNA, miRNA, DNA methylation, copy number variation).

## What "LLM" means here

Omics data is numeric tables, not text, so there is nothing to feed a
text model directly. The plan is to treat each patient as a "sentence" whose
"words" are genes: turn expression values into tokens, then train a transformer
on them with the same objectives used for language (masked or next-token
prediction). This is the idea behind models such as Geneformer and scGPT, at a
scale that trains on a laptop CPU.

## Roadmap

1. **Explore the data** – shapes, distributions, how the modalities line up.
2. **Baseline** – logistic regression / MLP for pan-cancer classification, to
   have a number to beat.
3. **Tokenise** – bin expression values, or rank genes per patient, to get
   discrete token sequences.
4. **Build the transformer** – embeddings, self-attention, MLP blocks, written
   by hand in PyTorch.
5. **Pretrain** – masked-token prediction on one modality (start with miRNA:
   383 features, small enough to iterate quickly).
6. **Evaluate** – fine-tune or probe the embeddings on cancer-type
   classification and compare with the baseline.
7. **Go multi-omics** – add the other modalities as extra token types.

## Results

![Masked-prediction loss on validation patients](docs/figures/validation_loss.png)

![Cancer-type accuracy of a linear probe on test patients](docs/figures/probe_accuracy.png)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, for the data,
[git-lfs](https://git-lfs.com/).

```bash
uv sync                # creates .venv with Python 3.12 and all dependencies
uv run pytest          # data tests are skipped until the dataset is downloaded
```

Download the dataset (~17 GB) by following [data/README.md](data/README.md).

Open `tcga-omics-llm.code-workspace` in VS Code and install the recommended
extensions when prompted; the workspace is already pointed at `.venv`.

## Usage

```python
from omics_llm import load_labels, load_omics

x = load_omics("Pan-cancer", "miRNA")   # DataFrame, samples x features
y = load_labels("Pan-cancer")           # cancer-type id per sample
```

The first load of each table parses a large CSV and caches it as Parquet under
`outputs/cache`; later loads are fast.

## Layout

```
src/omics_llm/   package code
tests/           pytest tests
data/            dataset (not committed)
outputs/         caches, checkpoints, figures (not committed)
```

## Data licence and citation

MLOmics is released under CC BY 4.0. If you use it, cite:

Yang et al., "MLOmics: Cancer Multi-Omics Database for Machine Learning",
*Scientific Data* 12, 2025. https://www.nature.com/articles/s41597-025-05235-x
