"""Data cleaning, preprocessing, and zero-leakage scholarly enrichment modules."""

from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor, normalize_doi, normalize_title, safe_str
from src.data.scholarly_enrichment import (
    CITATION_CUTOFF_YEAR,
    DEFAULT_CACHE_PATH,
    DEFAULT_TITLE_SIM_THRESHOLD,
    ScholarlyEnrichment,
    compute_year_bounded_citations,
    reconstruct_openalex_abstract,
    sanitize_counts_by_year,
    title_similarity,
)

__all__ = [
    "CITATION_CUTOFF_YEAR",
    "DEFAULT_CACHE_PATH",
    "DEFAULT_TITLE_SIM_THRESHOLD",
    "Preprocessor",
    "RTFCleaner",
    "ScholarlyEnrichment",
    "compute_year_bounded_citations",
    "normalize_doi",
    "normalize_title",
    "reconstruct_openalex_abstract",
    "safe_str",
    "sanitize_counts_by_year",
    "title_similarity",
]
