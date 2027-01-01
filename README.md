# Predictive Maintenance System for IoT Equipment

An end-to-end machine learning project for predicting the Remaining Useful Life (RUL) of aircraft turbofan engines using the NASA C-MAPSS FD001 dataset.

The goal is to predict how many operating cycles remain before an engine fails, using sensor measurements and operating settings recorded over time.

## Project Status

**Current phase: Data preprocessing completed**

- [x] Dataset loading and validation
- [x] Exploratory data analysis
- [x] RUL calculation and capping
- [x] Engine-wise train-validation split
- [x] Constant-feature removal
- [x] Feature normalization
- [x] Rolling, lag, and difference feature engineering
- [x] XGBoost and LSTM dataset preparation
- [x] Processed data and preprocessing artifacts generated
- [ ] Model training
- [ ] Model evaluation
- [ ] IoT data ingestion and real-time prediction
- [ ] API and dashboard deployment

## Dataset

This project currently uses **FD001** from the NASA C-MAPSS dataset.

- 100 training engines
- 100 test engines
- 26 original columns:
  - 1 engine unit identifier
  - 1 cycle number
  - 3 operating settings
  - 21 sensor measurements
- 20,631 training rows
- Training engines continue until failure
- Test engines stop before failure
- True test RUL labels are provided separately

The raw data is stored in `data/raw/CMAPSSData/`.

## Implemented Workflow

### 1. Data Loading and Exploratory Analysis

The EDA notebook:

- Loads the FD001 training data
- Assigns descriptive column names
- Checks dataset shape, data types, and missing values
- Checks for duplicate rows
- Calculates engine lifespans
- Computes RUL for every cycle
- Visualizes RUL and sensor degradation patterns
- Identifies constant-value features
- Analyses sensor correlation with RUL

Notebook: `data/notebooks/01_exploratory_data_analysis.ipynb`

### 2. Preprocessing and Feature Engineering

The preprocessing notebook:

- Calculates RUL as `maximum cycle - current cycle`
- Caps RUL at 125 cycles
- Splits data by engine to prevent engine leakage
- Uses 80 engines for training and 20 engines for validation
- Removes 7 constant-value features
- Retains 17 base features
- Normalizes features with a `MinMaxScaler`
- Fits scaling only on training data
- Generates:
  - 3 rolling windows: 5, 10, and 20 cycles
  - 3 lag steps: 1, 5, and 10 cycles
  - First-order differences
- Generates 150 engineered features
- Prepares tabular XGBoost data
- Prepares 30-cycle sequences for LSTM
- Processes the official FD001 test dataset

Notebook: `data/notebooks/02_data_preprocessing.ipynb`

## Generated Dataset Shapes

| Dataset | XGBoost Shape | LSTM Shape |
|---|---:|---:|
| Training | `(16561, 167)` | `(14241, 30, 17)` |
| Validation | `(4070, 167)` | `(3490, 30, 17)` |
| Test | `(100, 167)` | `(100, 30, 17)` |

The engineered training data contains 171 columns before selection of the 167 final XGBoost features.

## Preprocessing Configuration

- Maximum RUL: 125 cycles
- LSTM sequence length: 30 cycles
- Rolling windows: 5, 10, and 20 cycles
- Lag steps: 1, 5, and 10 cycles
- Random state: 42
- Validation ratio: 20%
- Split method: engine-wise `GroupShuffleSplit`

## Generated Files

```text
predictive-maintenance/
|-- data/
|   |-- raw/CMAPSSData/
|   |   |-- train_FD001.txt
|   |   |-- test_FD001.txt
|   |   `-- RUL_FD001.txt
|   |-- processed/
|   |   |-- X_train_xgb.csv
|   |   |-- X_val_xgb.csv
|   |   |-- X_test_xgb.csv
|   |   |-- X_train_lstm.npy
|   |   |-- X_val_lstm.npy
|   |   `-- X_test_lstm.npy
|   `-- artifacts/
|       `-- preprocessing.joblib
`-- data/notebooks/
    |-- 01_exploratory_data_analysis.ipynb
    `-- 02_data_preprocessing.ipynb
```

The preprocessing artifact stores the fitted scaler, feature lists, maximum RUL, sequence length, and random state.

## Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Run notebooks in order:

1. `01_exploratory_data_analysis.ipynb`
2. `02_data_preprocessing.ipynb`

## Known Project State

- `02_data_preprocessing.ipynb` has completed preprocessing and generated the processed arrays and CSV files.
- `03_model_training.ipynb` is present as an empty/not-yet-implemented stage.
- No trained model artifacts are currently available.
- No inference API or IoT ingestion service has been implemented yet.

## Next Phase

The next implementation step is model training:

- Train an XGBoost RUL regression model
- Train an LSTM RUL regression model
- Evaluate validation and test performance
- Compare models using RMSE and MAE
- Save trained models and model metadata
- Define the final production inference pipeline
