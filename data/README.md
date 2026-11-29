# Data

Nothing in this folder is committed except this file. The project uses
[MLOmics](https://huggingface.co/datasets/AIBIC/MLOmics) (CC BY 4.0), a
preprocessed TCGA multi-omics benchmark: 8,314 patients, 32 cancer types, four
modalities (mRNA, miRNA, DNA methylation, copy number variation).

## Download (~17 GB)

Requires [git-lfs](https://git-lfs.com/).

```bash
cd data
git clone https://github.com/chenzRG/Cancer-Multi-Omics-Benchmark
cd Cancer-Multi-Omics-Benchmark
git lfs install
./download.sh
```

The loader in `src/omics_llm/data.py` expects the CSVs at
`data/Cancer-Multi-Omics-Benchmark/datasets/`. To keep them elsewhere, set the
`MLOMICS_ROOT` environment variable to the folder that contains
`Classification_datasets/`.

## Layout

```
datasets/
├── Classification_datasets/
│   ├── Pan-cancer/Original/               # 8,314 samples, 32 cancer types
│   └── GS-{BRCA,COAD,GBM,LGG,OV}/{Original,Aligned,Top}/
├── Clustering_datasets/
│   └── {ACC,KIRC,KIRP,LIHC,LUAD,LUSC,PRAD,THCA,THYM}/{Original,Aligned,Top}/
└── Imputation_datasets/
    └── Imp-{BRCA,COAD,GBM,LGG,OV}/Top/
```

Each CSV is features (rows) by patient samples (columns), z-score normalised.

## Citation

Yang et al., "MLOmics: Cancer Multi-Omics Database for Machine Learning",
*Scientific Data* 12, 2025. https://www.nature.com/articles/s41597-025-05235-x
