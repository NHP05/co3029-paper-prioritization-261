# Pipeline Status & Live Summary

**Last Updated:** 2026-11-15 00:23:22  
**Current Git Branch:** `Method-4`  
**Raw Data Contract:** `data/raw/` is strictly read-only & immutable.  
**Active Submission Rows ($p > 0$):** `388`  

## Empirical Out-of-Fold Metrics

- **All-Train Pooled OOF Score:** `0.62339` (Q=0.49812, R=0.83281)
- **Target-Domain Pooled OOF Score:** `0.60004` (Q=0.48950, R=0.77505)
- **8-Fold Mean Score:** `0.60669`
- **MC-298 Mean Score:** `0.60291` (P90=0.61829)
- **Stage 1 Survival OOF ROC-AUC:** `0.78481`
- **Active Base Models:** `31 / 31` (`skipped_models: {}`, TabPFN CUDA OOM resolved via 60-feature High-SNR distillation + `batch_size=128` chunked inference)
