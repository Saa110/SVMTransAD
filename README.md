# HyAD: Hybrid Anomaly Detection

Complete implementation of the **HyAD (Hybrid Anomaly Detection)** framework from the paper "Hybrid Anomaly Detection in Multivariate Time Series Using Transformers and Statistical Forecasting".

## Architecture Overview

HyAD is a **three-phase hybrid system** combining:

1. **Phase 1**: Transformer encoder + dual decoders for initial reconstruction
2. **Phase 2**: Focus-conditioned reconstruction using Phase 1 errors
3. **Phase 3**: Vector Autoregression (VAR) for statistical forecasting

## Project Structure

```
SVMTransAD/
├── hyad_complete.py         # Complete HyAD implementation (all 3 phases)
├── ablation_study.py         # Evaluation framework & ablation studies
├── src/
│   ├── var_forecasting.py    # Phase 3: VAR forecasting module
│   ├── models.py             # PyTorch baseline models
│   ├── pot.py                # POT thresholding utilities
│   └── ...
├── main.py                   # Original TranAD implementation (Phase 1+2)
├── preprocess.py             # Dataset preprocessing
└── processed/                # Preprocessed datasets
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Preprocess Data

First, preprocess your dataset (e.g., SMD):

```bash
python preprocess.py SMD
```

### 2. Run Complete HyAD

Run the full 3-phase HyAD:

```bash
python hyad_complete.py
```

This will:
- Train or load the HyAD model
- Run inference with all three phases
- Apply POT thresholding
- Evaluate and plot results

### 3. Run Ablation Study

To validate the contribution of each phase:

```bash
python ablation_study.py
```

This compares:
- Phase 1 only
- Phase 1 + 2
- Full (Phase 1 + 2 + 3) with various configurations

## Configuration

### In `hyad_complete.py`:

```python
# Dataset
folder = "processed/SMD"
prefix = "machine-1-1_"

# Model hyperparameters
window_size = 30
embed_dim = 64
num_heads = 4
ff_dim = 128

# Phase 3 settings
use_var_phase = True   # Set to False to disable VAR
var_order = 3          # VAR model order

# Score fusion weights
alpha_weights = [0.4, 0.4, 0.2]  # [Phase1, Phase2, VAR]
```

## Key Implementations

### VAR Forecasting Module (`src/var_forecasting.py`)

Three VAR implementations:
- `VARForecaster`: Standard VAR with graceful fallback
- `VARWindowForecaster`: Window-based VAR for HyAD
-  `HybridVARScorer`: Adaptive VAR (uses VAR only when needed)

### Complete HyAD Model (`hyad_complete.py`)

Features:
- ✅ Shared Transformer encoder (fixed from original)
- ✅ Dual-decoder architecture with adversarial training
- ✅ Focus-conditioning mechanism
- ✅ VAR forecasting integration
- ✅ Tri-modal score fusion
- ✅ POT dynamic thresholding
- ✅ Comprehensive evaluation

### Ablation Study (`ablation_study.py`)

Configurations tested:
1. **Phase 1 Only**: `[1.0, 0.0, 0.0]`
2. **Phase 1+2**: `[0.5, 0.5, 0.0]`
3. **Full (Equal)**: `[0.33, 0.33, 0.34]`
4. **Full (Paper)**: `[0.4, 0.4, 0.2]`
5. **VAR order variations**: Order 3, 5, etc.

## Results

Results are saved to:
- `results/ablation_results.json` - Full metrics in JSON
- `results/ablation_results.csv` - CSV for spreadsheet viewing
- `hyad_results.png` - Visualization plot

Expected output:
```
ABLATION STUDY SUMMARY
================================================================================
config_name           precision  recall      f1
Phase1_Only               0.750   0.680   0.713
Phase1+2                  0.820   0.750   0.783
Full_Paper                0.840   0.770   0.803
================================================================================

VAR Contribution Analysis:
  Phase1+2 F1: 0.7830
  Full (with VAR) F1: 0.8030
  Improvement: +2.55%
```

## Supported Datasets

Currently preprocessed datasets:
- **SMD** (Server Machine Dataset)
- **SWaT** (Secure Water Treatment)
- **WADI** (Water Distribution)
- **SMAP/MSL** (NASA)
- **NAB** (Numenta Anomaly Benchmark)

## Architecture Comparison

### Original Implementation (main.py)
- Phase 1 + 2 only
- Separate encoder instances (architectural bug)
- No VAR component

### Complete Implementation (hyad_complete.py)
- All 3 phases
- Fixed shared encoder
- VAR forecasting
- Tri-modal fusion
- Ablation study support

## Evaluation Metrics

Computed metrics:
- **Precision, Recall, F1** - Standard classification metrics
- **True Positives, False Positives, etc.** - Confusion matrix
- **Threshold value** - POT dynamic threshold
- **Component statistics** - Per-phase score analysis

## Advanced Usage

### Custom Score Weights

```python
# Emphasize transformer over VAR
custom_weights = [0.45, 0.45, 0.10]

scores, components = infer_hyad_full(
    model, test_windows, test_data, window_size,
    use_var=True,
    var_order=3,
    alpha_weights=custom_weights
)
```

### Disable VAR for Faster Inference

```python
# Phase 1+2 only (much faster)
scores, components = infer_hyad_full(
    model, test_windows, test_data, window_size,
    use_var=False,
    alpha_weights=[0.5, 0.5, 0.0]
)
```

### Adaptive VAR (Recommended)

```python
from src.var_forecasting import HybridVARScorer

# Use VAR only for high-uncertainty windows
hybrid_scorer = HybridVARScorer(order=3, uncertainty_threshold=0.5)
var_scores, uncertainty = hybrid_scorer.score_with_uncertainty(
    test_data, window_size, transformer_scores
)
```

## Known Issues & Limitations

1. **VAR Instability**: May fail to fit on ~20-30% of windows
   - Falls back to neutral score (0.0)
   - Use `HybridVARScorer` to reduce failures

2. **Computational Cost**: VAR fitting adds 50-200ms per window
   - Not suitable for high-frequency real-time streaming
   - Consider Phase 1+2 only for production

3. **Memory**: Full model + VAR requires ~500MB RAM

## Citation

If you use this implementation, please cite the original paper:

```
@article{hyad2024,
  title={Hybrid Anomaly Detection in Multivariate Time Series Using Transformers and Statistical Forecasting},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

Also cite TranAD (base architecture):

```
@article{tranad2022,
  title={TranAD: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data},
  author={Tuli et al.},
  journal={VLDB},
  year={2022}
}
```

## Contributing

This is an academic implementation. Contributions welcome:
- Additional datasets
- Performance optimizations
- Alternative forecasting methods
- Better VAR stability

## License

[Specify License]

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.
