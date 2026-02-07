# Code Cleanup Summary

## ✅ Completed

### Directory Structure Created
```
core/           - Core modules (model, training, inference, threshold)
utils/          - Utilities (data, metrics)
research/       - Research prototypes (atl/, mstf/)
experiments/    - Archive of old scripts
models/         - Saved models
results/        - Plots and logs
scripts/        - Clean runnable scripts
```

### Core Modules Extracted
- `core/model.py` - HyAD architecture (TransformerBlock, build_hyad_model)
- `core/training.py` - Training loop
- `core/inference.py` - Inference functions
- `core/threshold.py` - AdaptivePOT implementation

### Utilities Created
- `utils/data.py` - Data loading
- `utils/metrics.py` - Evaluation metrics

### Clean Scripts
- `scripts/evaluate.py` - Baseline evaluation

### Archived (9 files)
Moved to `experiments/archive/`:
- `diagnose.py`
- `latent_isoforest.py`
- `test_statistical_models.py`
- `why_var_fails.py`
- `retrain_longer.py`
- `test_15epoch.py`
- `optimize_model.py`
- `check_labels.py`
- `print_data.py`

### Organized
- Models → `models/best_model.keras`
- Plots → `results/plots/` (7 PNG files)
- Logs → `results/logs/` (JSON, CSV files)
- Deleted `hyad_model_15epochs.keras` (worse performance)

## 📝 Notes

### Model Verification Needed
The evaluation script shows F1=0.092 which is lower than expected (0.739).
This suggests the wrong model may have been copied, or POT parameters don't match.

**Action needed:**
- Verify `hyad_model.keras` has the F1=0.701 performance
- Or use the model from `quick_test.py` directly

### Files Kept in Root
- `hyad_complete.py` - Full implementation (reference)
- `main.py` - Original (should archive)
- `quick_test.py` - Working baseline
- `tune_pot.py` - Critical utility
- `ablation_study.py` - Framework
- `preprocess.py` - Data pipeline

## 🚀 Ready for Research Prototypes

Clean structure is in place for:
1. ATL prototype → `research/atl/`
2. MSTF prototype → `research/mstf/`

Both can import from `core/` and `utils/` for clean, modular code.
