"""Learning project: a transformer language model on TCGA multi-omics data."""

from omics_llm.data import DATA_ROOT, OMICS_TYPES, load_labels, load_omics

__all__ = ["DATA_ROOT", "OMICS_TYPES", "load_labels", "load_omics"]
