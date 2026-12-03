# Flight Delay Prediction

Predicts whether a flight will be delayed (> 15 minutes) or on-time (<= 15 minutes) using Logistic Regression and Neural Network models trained with scikit-learn and PyTorch.

## Project Structure

- `data/` — Raw dataset (`flights_sample_3m.csv`), train/test splits (`train.csv`, `test.csv`), and data dictionary (`dictionary.html`).
- `src/` — Scripts for exploration, preprocessing, training, and inference:
  - `explore.py` — Generates exploratory delay plots into `figures/`.
  - `preprocess.py` — Preprocesses `flights_sample_3m.csv` into `train.csv` and `test.csv`.
  - `train_lr.py` — Trains the scikit-learn Logistic Regression model (`models/lr_model.joblib`).
  - `train_nn.py` — Trains the scikit-learn Neural Network model (`models/nn_model.joblib`).
  - `train_lr_torch.py` — Trains the PyTorch Logistic Regression model (`models/lr_torch_model.pt`).
  - `train_nn_torch.py` — Trains the PyTorch Neural Network model (`models/nn_torch_model.pt`).
  - `use.py` — Interactive CLI to run predictions across all trained models.
- `models/` — Saved model weights and preprocessors.
- `figures/` — Generated exploratory analysis charts.

## Quick Start

### 1. Run Predictions (Models Already Trained)

If the models in `models/` are already present, run:

```bash
python src/use.py
```

When prompted, enter 7 comma-separated values:
`AIRLINE,ORIGIN,DEST,DEP_HOUR,DAY_OF_WEEK,MONTH,DISTANCE`

Example:
```text
WN,DAL,MSY,20,1,12,436
```

### 2. Full Pipeline (From Scratch)

1. **Preprocess the data** (creates `data/train.csv` and `data/test.csv`):
   ```bash
   python src/preprocess.py
   ```

2. **Explore the data** (optional, generates plots in `figures/`):
   ```bash
   python src/explore.py
   ```

3. **Train the models** (run whichever you want):
   ```bash
   python src/train_lr.py
   python src/train_nn.py
   python src/train_lr_torch.py
   python src/train_nn_torch.py
   ```

4. **Predict**:
   ```bash
   python src/use.py
   ```

## Dependencies

- `pandas`
- `scikit-learn`
- `joblib`
- `torch` (for PyTorch models)
- `matplotlib` / `seaborn` (for `explore.py`)
