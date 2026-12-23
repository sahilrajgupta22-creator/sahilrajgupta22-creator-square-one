# Square One - Task 1: Chess Elo Prediction

**Name:** Sahil Raj Gupta
**Roll Number:** [260101087]
**GitHub:** [sahilrajgupta22-creator]

## Overview
The goal is to predict the Elo rating of the White and Black players (`white_elo`, `black_elo`) for each game in `test.csv`. The metric is MAE (lower is better).

The full pipeline is in `task1/solution.ipynb`. It runs top to bottom without errors and creates `task1/submission.csv`.

## Approach

**1. EDA**
- Checked data types, missing values, hidden missing values (`?`, `*`, `unknown`), duplicates and Elo outliers.
- Found that real Elo values lie between 800 and 1800, and that White and Black Elo in the same game are almost equal (correlation about 0.99).

**2. Data cleaning**
- Removed 1,500 duplicate rows (by `game_id`), keeping the most complete copy.
- Removed 713 rows with impossible Elo values (`-1`, `0`, `100`, `9999`). A trailing `?` (provisional rating) was removed and the number kept.
- Normalised `result` and `time_control` to one clean spelling each.
- Rebuilt `num_moves` from the move list, and filled missing results from checkmate (`#`) in the SAN moves.
- Final clean training set: 141,921 games.

**3. Feature engineering**
- Per colour: captures, checks, castling, promotions, piece-type moves, early queen/king moves, captures and checks in opening/middle/end, undo moves and early centre control.
- Per game: length, checkmate flag, first capture/check, opening moves, time control and result.
- Three "text views" of the moves (SAN, UCI and an abstract piece-only version). Each is read by a TF-IDF + Ridge model, and its out-of-fold prediction is used as an extra feature (stacking).

**4. Model**
- `HistGradientBoostingRegressor` (loss = absolute error, to match MAE), one model for White and one for Black.
- Predictions are clipped to 800-1800. Because both players have almost the same Elo, the two predictions are averaged when validation shows this helps.

## Results (validation, 80/20 split)
| Model | MAE |
|---|---|
| Baseline (always median Elo) | 246.2 |
| Final model | 158.5 |

This is validation MAE, not the hidden test score.

## Reproducibility
- Fixed seed (`SEED = 42`) everywhere.
- Out-of-fold predictions for stacking, so there is no leakage.
- Duplicates are removed before the train/validation split.
- Only `pandas`, `numpy`, `matplotlib` and `scikit-learn` are used (see `task1/requirements.txt`).
- No external data, no rating lookups and no pre-trained models were used.

## Repository structure
```
task1/
├── submission.csv
├── solution.ipynb
└── requirements.txt
README.md
```
Task 2 (bonus chess bot) was not attempted.
