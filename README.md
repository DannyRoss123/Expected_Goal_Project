# Goal Predictor - Expected Goals (xG)

An interactive machine learning app that estimates the probability a soccer shot results in a goal. Place a shot anywhere on the pitch, adjust the situation, and get an instant xG prediction backed by 18 seasons of real La Liga data.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/streamlit-app-red) ![XGBoost](https://img.shields.io/badge/model-xgboost-orange)

---

## What is xG?

Raw goal counts are a poor measure of performance. A striker who scores 10 goals from 10 easy tap-ins is not as good as one who scores 10 from 30 difficult chances. Expected Goals (xG) assigns each shot a probability between 0 and 1 based on where it was taken, how it was struck, and what the situation was. It is now used across Sky Sports, ESPN, and every major club analytics department.

This project builds that model from scratch, end to end.

---

## How it works

```
StatsBomb open data (La Liga 2004-2021, ~16,000 shots)
        |
        v
Parallel data loading (ThreadPoolExecutor, 10 workers)
        |
        v
Feature engineering
  - Distance to goal (Euclidean, yards)
  - Angle subtended by the goal mouth (arctangent formula)
  - Body part: header vs. foot
  - Shot type: open play, free kick, penalty
  - Context flags: under pressure, first time, one-on-one
        |
        v
XGBoost binary classifier (300 trees, max_depth=4)
        |
        v
Isotonic regression calibration (on a held-out calibration set)
        |
        v
Streamlit app with interactive pitch, live prediction, and KNN lookup
```

---

## Modeling decisions

**Why XGBoost and not logistic regression?**

Shot quality has nonlinear interactions. Angle matters a lot at close range but almost nothing from 35 yards out. A gradient boosted tree captures these interactions automatically without you having to manually engineer polynomial features.

**Why isotonic calibration?**

Raw XGBoost probabilities are overconfident. An xG model is only useful if xG = 0.15 actually corresponds to a 15% real-world goal rate. I fit an isotonic regressor on a separate held-out calibration set (15% of the data) and validated it with a calibration curve. This keeps the model trustworthy as a probability estimate, not just a ranking tool.

**Why a separate calibration set instead of cross-validation?**

Using `CalibratedClassifierCV` with k=5 creates 5 copies of the model internally, which makes the saved artifact too large and adds complexity. A clean three-way split (70% train / 15% calibration / 15% test) keeps everything simple and interpretable.

**Why these features?**

StatsBomb open data does not include goalkeeper position or defender coordinates. Those are the two biggest missing features. Everything available that adds signal is included. See the Tradeoffs section for what would improve the model most.

---

## Results

| Metric | Value |
|--------|-------|
| Training shots | 11,235 |
| Goal rate | 12.7% |
| ROC-AUC | 0.792 |
| Brier score | 0.089 |
| Log loss | 0.317 |

The calibration curve confirms that the predicted probabilities match observed goal rates across all buckets.

Some things the model learned:

- **Location dominates.** Distance and angle are the strongest predictors by a wide margin. A shot from 5 yards out directly in front has xG above 0.60. The same shot from 30 yards drops below 0.03.
- **Context adds real signal.** One-on-one situations add roughly 0.08 xG at the same location. Pressure costs about 0.04.
- **Headers convert less.** From identical positions, headers consistently produce lower xG than foot shots.

---

## Tradeoffs and future improvements

- **Goalkeeper position** is the single biggest missing feature. Where the keeper is standing accounts for a huge share of shot conversion variance. StatsBomb 360 data (premium) includes freeze frames that would fix this.
- **Pressure direction** is binary right now. A defender closing from directly in front is very different from pressure from behind.
- **Player-level adjustment.** This model treats all shooters identically. A hierarchical model with player random effects would capture that elite strikers convert above their geometric xG.
- **Temporal context.** A shot in the 90th minute when losing 1-0 is taken differently than the same shot at 0-0 in the first half.
- **Sequence context.** How the chance was created matters. A shot after a dribble into the box is different from an identical shot after a set piece.

---

## Setup

```bash
pip install -r requirements.txt

# Train the model (downloads StatsBomb data automatically, takes 2-5 minutes)
python train.py

# Optional: precompute neighbor lookup for the app
python precompute_neighbors.py

# Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Project structure

```
.
+-- app.py                    # Streamlit app
+-- train.py                  # Training pipeline
+-- precompute_neighbors.py   # Precomputes KNN data for the app
+-- requirements.txt
+-- src/
|   +-- data_loader.py        # Parallel data fetching and feature engineering
+-- models/
    +-- xg_model.json         # Trained XGBoost model
    +-- calibrator.pkl        # Isotonic regression calibrator
    +-- meta.json             # Feature list and performance metrics
    +-- shots.parquet         # Shot dataset for KNN lookup
    +-- calibration.png       # Calibration curve
    +-- roc.png               # ROC curve
    +-- feature_importance.png
```

---

## Attribution

- **StatsBomb open data** provided the raw match event data, free under the [StatsBomb open data license](https://github.com/statsbomb/open-data). Accessed via the `statsbombpy` Python library.
- **Everything else** (feature engineering pipeline, model architecture, isotonic calibration design, parallelized data loading, and the full Streamlit app) was written by Daniel Ross.
- Libraries used: `xgboost`, `scikit-learn`, `streamlit`, `plotly`, `pandas`, `numpy`, `statsbombpy`.
