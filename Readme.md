

## Table of contents

1. [What is this project?](#1-what-is-this-project)
2. [Project structure](#2-project-structure)
3. [Machine learning basics (no prior knowledge needed)](#3-machine-learning-basics-no-prior-knowledge-needed)
4. [The data — one row per over](#4-the-data--one-row-per-over)
5. [X, y, w — the three things you pass to a model](#5-x-y-w--the-three-things-you-pass-to-a-model)
6. [Train, validation, and test splits](#6-train-validation-and-test-splits)
7. [End-to-end flow (raw JSON → live prediction)](#7-end-to-end-flow-raw-json--live-prediction)
8. [All six metrics explained](#8-all-six-metrics-explained)
9. [Feature columns glossary](#9-feature-columns-glossary)
10. [Two models: bat-first vs chase](#10-two-models-bat-first-vs-chase)
11. [How to train a model (notebooks)](#11-how-to-train-a-model-notebooks)
12. [How to predict on new match situations](#12-how-to-predict-on-new-match-situations)
13. [Important code terms](#13-important-code-terms)
14. [FAQ — answers you can give out loud](#14-faq--answers-you-can-give-out-loud)
15. [Current model performance](#15-current-model-performance)

---

## 1. What is this project?

You are building **win probability models** for T20 cricket.

| Model | Question it answers |
|-------|---------------------|
| **Bat-first model** (1st innings) | "The team batting now — will they win the match?" |
| **Chase model** (2nd innings) | "The team chasing — will they win?" |

Each model takes the **current match state** (score, wickets, overs, venue, etc.) and outputs a number between **0.0 and 1.0** — the estimated win probability.

Example output: `0.73` means "we think this team has a **73% chance** to win from here."

This is **not** a simple yes/no guess. The product goal is honest probabilities — if the model says 70% many times, roughly 70% of those teams should actually win.

---

## 2. Project structure

```
t20 win prediction/
├── data/
│   ├── raw/t20s_male_json/          # Raw match JSON files (Cricsheet format)
│   ├── processed/
│   │   ├── t20_processed_standardized.csv   # Main training CSV (one row per over)
│   │   └── venue_reference.csv              # Venue stats lookup
│   └── reference/
│       └── venue_groupings.json     # Venue name aliases
├── notebook/
│   ├── etl_json_to_csv.ipynb        # Step 1: JSON → CSV
│   ├── build_venue_grouping.ipynb   # Venue name cleanup
│   ├── train_bat_first_win_model.ipynb
│   └── train_chase_win_model.ipynb
├── src/
│   ├── venue_groupings.py           # Venue stats, par/pace features, ETL helpers
│   ├── bat_first_win_model.py       # 1st innings model code
│   └── chase_win_model.py           # 2nd innings model code + shared utilities
├── models/
│   ├── bat_first_win_xgb.json       # Saved XGBoost model
│   ├── bat_first_win_preprocessor.joblib
│   ├── bat_first_win_metrics.json
│   ├── chase_win_xgb.json
│   ├── chase_win_preprocessor.joblib
│   └── chase_win_metrics.json
├── test/                            # Test notebooks for live predictions
└── requirements.txt
```

**Pipeline order:** ETL notebook → train notebook → saved models in `models/` → prediction via test notebooks or Python functions.

---

## 3. Machine learning basics (no prior knowledge needed)

### What is a model?

A **model** is a program that learned patterns from past matches. You show it thousands of examples of "match state → did the batting team win?" and it learns rules like "chasing 180 with 6 wickets in 10 overs → usually wins."

### Supervised learning

This project uses **supervised learning**:

- You give the model **inputs** (features) and the **correct answer** (label) for historical data.
- The model adjusts itself to minimize mistakes.
- Later, for a new match, you only give inputs — the model predicts the answer.

### Classification vs probability

We do **binary classification**: the answer is either **0 (lost)** or **1 (won)**.

But we care about **probability**, not just yes/no. The model outputs `0.67` (67% win chance) instead of just "win."

### Why not put the answer in the inputs?

If you accidentally include `batting_team_won` (the answer) as a feature, the model would "cheat" — it would look perfect in training but fail in real use. Columns that must never be features are called **leakage columns** (see [Section 13](#13-important-code-terms)).

---

## 4. The data — one row per over

The main file is `data/processed/t20_processed_standardized.csv`.

**Each row = one snapshot at the end of one over in one innings of one match.**

A 20-over T20 innings produces up to 20 rows for that innings. The same match produces rows for both innings (1st and 2nd).

### Example row (chase, after over 5)

| Column | Example value | Meaning |
|--------|---------------|---------|
| `match_id` | 211048 | Which match |
| `innings` | 2 | 2nd innings (chase) |
| `over` | 5 | After 5 overs completed |
| `cum_runs` | 49 | Chasing team scored 49 so far |
| `cum_wkts` | 1 | 1 wicket lost |
| `target` | 215 | Need 215 to win |
| `runs_required` | 166 | Still need 166 runs |
| `chase_pressure` | 1.9 | How hard the chase is (higher = harder) |
| `batting_team_won` | 0 | Chasing team **lost** this match |
| `sample_weight` | 1.0 | Training importance (recent match) |

The model learns: **given these numbers, how likely is a win?**

### Key counts (current data)

| | Bat-first (innings 1) | Chase (innings 2) |
|--|----------------------|-------------------|
| Total rows | ~36,000 | ~36,000 |
| Unique matches | ~1,826 | ~1,826 |
| Date range | 2005 → 2026 | 2005 → 2026 |

---

## 5. X, y, w — the three things you pass to a model

In machine learning, datasets are split into three parts with standard names:

| Symbol | Name | What it is in this project |
|--------|------|----------------------------|
| **X** | Features (inputs) | Columns the model is allowed to see: score, overs, venue, etc. |
| **y** | Target (label) | The answer: did the batting team win? (`batting_team_won`: 0 or 1) |
| **w** | Sample weight | How much each row matters during training (recent matches count more) |

### Building X, y, w from a DataFrame

From the training notebook:

```python
X_train = train_df[FEATURE_COLS]   # only feature columns
y_train = train_df[TARGET_COL]     # batting_team_won
w_train = train_df[WEIGHT_COL]     # sample_weight

X_test = test_df[FEATURE_COLS]
y_test = test_df[TARGET_COL]
w_test = test_df[WEIGHT_COL]
```

- `TARGET_COL` = `"batting_team_won"`
- `WEIGHT_COL` = `"sample_weight"`
- `FEATURE_COLS` = list of safe input columns (see [Section 9](#9-feature-columns-glossary))

### Concrete example — 3 rows of training data

Imagine 3 rows from bat-first training data:

**X_train** (features only — what the model sees):

| over | cum_runs | cum_wkts | score_vs_par_pace | venue | toss_decision |
|------|----------|----------|-------------------|-------|---------------|
| 10 | 95 | 2 | +8.5 | eden gardens kolkata | bat |
| 15 | 130 | 4 | -2.1 | wankhede mumbai | field |
| 19 | 175 | 6 | +12.0 | chinnaswamy | bat |

**y_train** (actual outcomes — what we're trying to predict):

| Row | y_train |
|-----|---------|
| A | 1 (batting team won) |
| B | 0 (lost) |
| C | 1 (won) |

**w_train** (how much each row matters when learning):

| Row | w_train | Why |
|-----|---------|-----|
| A | 1.0 | Match from 2024 |
| B | 0.15 | Match from 2012 (older = less weight) |
| C | 1.0 | Match from 2025 |

### X_val, y_val, w_val (validation set)

When tuning XGBoost, the training data is split again:

```python
train_core, val_df = train_val_split_by_match(train_df)

# Inside tune_xgb_classifier:
X_fit = prep.fit_transform(train_core[FEATURE_COLS_XGB])   # fit + transform
X_val = prep.transform(val_df[FEATURE_COLS_XGB])           # transform only
y_fit, y_val = train_core[TARGET_COL], val_df[TARGET_COL]
w_fit, w_val = train_core[WEIGHT_COL], val_df[WEIGHT_COL]
```

| Set | Purpose |
|-----|---------|
| `X_fit, y_fit, w_fit` | Teach XGBoost during tuning |
| `X_val, y_val, w_val` | Check if tuning is working; pick best settings; early stopping |
| `X_test, y_test` | Final exam — never used during tuning |

**Important:** `w_test` is **not** passed to `evaluate_predictions()`. Weights are for training only. Test metrics compare predictions directly to `y_test`.

### What is NOT in X?

Columns in `LEAKAGE_COLS` must never be features:

- `batting_team_won` — that is **y**
- `match_id`, `date`, team names — identifiers, not predictive inputs
- `sample_weight`, `years_ago` — training metadata
- Chase-only columns in bat-first model (and vice versa)

`FEATURE_COLS` is the safe list of inputs.

### How to pass data to train a model

**Logistic regression (baseline):**

```python
logistic = Pipeline([
    ("prep", build_preprocessor()),
    ("model", LogisticRegression(max_iter=2000, random_state=42)),
])

# Train: pass X, y, and weights
logistic.fit(X_train, y_train, model__sample_weight=w_train)

# Predict on test: pass X only (no y, no w)
lr_prob = logistic.predict_proba(X_test)[:, 1]
# lr_prob = [0.23, 0.67, 0.51, ...] — one probability per test row
```

**XGBoost (tuned):**

```python
train_core, val_df = train_val_split_by_match(train_df)
xgb_model, prep, best_cfg, _ = tune_xgb_classifier(train_core, val_df)

# Predict on test
xgb_prob = predict_bat_first_win_prob(xgb_model, prep, test_df, train_df)
```

**Score the test set:**

```python
metrics = evaluate_predictions(y_test, xgb_prob)
# y_test = actual outcomes (0/1)
# xgb_prob = model's predicted win chance (0.0–1.0)
```

### predict_proba vs predict

| Method | Output | Example |
|--------|--------|---------|
| `predict_proba(X)[:, 1]` | Win probability 0.0–1.0 | `0.73` = 73% chance |
| `predict(X)` | Hard class 0 or 1 | Uses 50% cutoff internally |

For cricket win probability, you almost always want **probabilities** (`predict_proba`).

---

## 6. Train, validation, and test splits

```
All matches in CSV
        │
        ├── Train (80%) — oldest matches
        │       │
        │       ├── Train core (85% of train) ──► fit XGBoost
        │       └── Validation (15% of train) ──► tune settings, early stopping
        │
        └── Test (20%) — newest matches ──► final metrics only
```

| Split | Size | Used for |
|-------|------|----------|
| **Train** | 80% of matches (older dates) | Model learns from this |
| **Validation** | 15% of train (most recent train matches) | Pick XGBoost settings; stop adding trees |
| **Test** | 20% of matches (newest dates) | Final score — never used during tuning |

### Why split by match, not by row?

All 20 overs of one match stay in the **same** split. If over 10 were in train and over 15 in test, the model would "see" the same match twice — that leaks information and makes scores look better than they really are.

### Actual numbers (bat-first)

| Split | Matches | Rows |
|-------|---------|------|
| Train | ~1,461 | ~28,881 |
| Test | ~365 | ~7,176 |
| Test date range | May 2024 → June 2026 | |

---

## 7. End-to-end flow (raw JSON → live prediction)

```
┌─────────────────┐
│  Raw JSON files │  data/raw/t20s_male_json/*.json
└────────┬────────┘
         │  notebook/etl_json_to_csv.ipynb
         ▼
┌─────────────────────────────────────┐
│  t20_processed_standardized.csv     │
│  • One row per over                 │
│  • Features + batting_team_won + w  │
└────────┬────────────────────────────┘
         │  notebook/train_*_win_model.ipynb
         ▼
┌─────────────────────────────────────┐
│  Saved artifacts in models/         │
│  • *_xgb.json (model)               │
│  • *_preprocessor.joblib            │
│  • *_metrics.json                   │
└────────┬────────────────────────────┘
         │  predict_*_scenarios() or test notebooks
         ▼
┌─────────────────────────────────────┐
│  Win probability for live match     │
│  e.g. 0.67 = 67% chance to win     │
└─────────────────────────────────────┘
```

### Step 1: ETL (`etl_json_to_csv.ipynb`)

1. Read Cricsheet JSON match files
2. Build one row per over with cumulative stats (runs, wickets, required rate, etc.)
3. Compute venue stats (expanding — only uses past matches at that venue)
4. Add par/pace features (`score_vs_par_pace`, `chase_pressure`, etc.)
5. Add `batting_team_won` (did the team batting in this innings win the match?)
6. Add `sample_weight` (recent matches weighted higher)
7. Export to CSV

**Sample weight formula** (from ETL):

- Matches on or after **2021-01-01** → weight **1.0**
- Older matches → weight `exp(-0.3 × years_ago)` (decays toward ~0.002)
- Range in data: **0.002 – 1.000**

### Step 2: Load and split

```python
df = load_bat_first_data(DATA_CSV)          # innings == 1 only
train_df, test_df = time_split_by_match(df, test_fraction=0.2)
```

### Step 3: Build X, y, w

```python
X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET_COL]
w_train = train_df[WEIGHT_COL]
```

### Step 4: Train baseline (logistic regression)

Simple linear model — if XGBoost can't beat this, the fancy model may not be worth it.

### Step 5: Tune and train XGBoost

1. Split train into train_core + val
2. Try 4 hyperparameter configs
3. For each config: train with early stopping on validation log loss
4. Pick config with lowest validation log loss
5. Refit on full train set with best tree count

### Step 6: Evaluate on test set

```python
metrics = evaluate_predictions(y_test, xgb_prob)
```

### Step 7: Save and predict

Models saved to `models/`. Use `predict_bat_first_scenarios()` or `predict_chase_scenarios()` for hand-built match states.

---

## 8. All six metrics explained

All metrics come from `evaluate_predictions()` in `src/chase_win_model.py`:

```python
def evaluate_predictions(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
        "accuracy_at_50pct": accuracy_score(y_true, y_pred),
        "chase_win_rate": y_true.mean(),
        "mean_predicted_win_prob": y_prob.mean(),
    }
```

Your model outputs **probabilities** (e.g. 0.73 = 73% chance to win). These metrics judge how good those probabilities are.

---

### 1. `auc` (Area Under ROC Curve)

**What it measures:** Can the model **rank winners above losers**?

| Value | Meaning |
|-------|---------|
| 1.0 | Perfect — every winner gets higher probability than every loser |
| 0.5 | Random guessing (coin flip) |
| 0.67 (bat-first) | Modest but real skill |
| 0.90 (chase) | Strong skill |

**Intuition:** Sort all test rows by predicted win %. Do winners tend to appear higher? AUC answers that.

**How it helps:** Quick way to compare models. Higher AUC = better at separating wins from losses.

**Limitation:** Doesn't care if you say 90% when it should be 60% — only cares about **ordering**, not exact percentages.

---

### 2. `log_loss` (logarithmic loss)

**What it measures:** How **accurate and confident** are your probabilities?

**Penalizes:**
- Predicting **0.99 when they lost** → very bad (large penalty)
- Predicting **0.51 when they won** → small penalty

**Lower is better.**

| Context | Typical value |
|---------|---------------|
| Random guessing (50/50) | ~0.69 |
| Bat-first XGB | 0.645 |
| Bat-first logistic | 0.688 |
| Chase logistic | 0.376 |

**How it helps:** For a win-probability widget, users see "67% chance" — log loss checks if that 67% is **honest** over many similar situations.

**Why we tune on it:** XGBoost hyperparameter search picks the config with **lowest validation log loss**, not highest AUC.

---

### 3. `brier_score`

**What it measures:** Average **squared error** between predicted probability and actual outcome.

| Situation | Calculation | Penalty |
|-----------|-------------|---------|
| Actual win = 1, predicted 0.8 | (1 − 0.8)² = 0.04 | Small |
| Actual loss = 0, predicted 0.8 | (0 − 0.8)² = 0.64 | Large |

**Lower is better.** Range 0 to 1.

**How it helps:** Similar spirit to log loss — rewards **calibrated** probabilities. Easier to interpret as "average squared mistake."

---

### 4. `accuracy_at_50pct`

**What it measures:** If you turn probability into a hard yes/no using **50% cutoff**, how often are you right?

```python
y_pred = (y_prob >= 0.5).astype(int)   # >= 50% → predict WIN
```

| Predicted | Actual | Correct? |
|-----------|--------|----------|
| 0.72 | 1 (won) | Yes |
| 0.43 | 0 (lost) | Yes |
| 0.55 | 0 (lost) | No |

Bat-first test: **61.9%** accuracy.

**How it helps:** Simple "who wins?" question — easy to explain to non-technical people.

**Limitation:** Ignores confidence. 51% and 99% both count as "predict win."

---

### 5. `chase_win_rate` (misleading name — read carefully)

**What it actually is:** `y_true.mean()` — the **actual fraction of rows** where the batting team won.

```python
"chase_win_rate": float(y_true.mean())
```

**It is NOT a model quality metric.** It's baseline context:

| Model | chase_win_rate | Meaning |
|-------|----------------|---------|
| Bat-first test | 44.2% | Teams batting first win ~44% of snapshots |
| Chase test | 51.0% | Chasing teams win slightly more than half |

**How it helps:** If someone asks "why is accuracy 62%?" you can say: "Because the base rate isn't 50%; the model beats naive guessing."

The name comes from chase model history — the same field is printed for bat-first too.

---

### 6. `mean_predicted_win_prob`

**What it measures:** Average of **all predicted probabilities** on the test set.

**Why it matters — calibration check:**

Compare to actual win rate (`chase_win_rate`):

| Model | Actual win rate | Mean predicted | Calibrated? |
|-------|-----------------|----------------|-------------|
| Bat-first logistic | 44.2% | 44.4% | Yes |
| Bat-first XGB | 44.2% | 48.8% | Slightly high (overconfident) |
| Chase logistic | 51.0% | 52.5% | Close |
| Chase XGB | 51.0% | 50.1% | Yes |

**How it helps:** If mean predicted is much **higher** than actual, the model is overconfident overall. If much **lower**, it's pessimistic.

---

### Quick reference: which metric when?

| Question | Best metric |
|----------|-------------|
| "Can it tell winners from losers?" | **AUC** |
| "Are the % numbers trustworthy?" | **Log loss**, **Brier** |
| "Right more than half the time?" | **Accuracy at 50%** |
| "What % of teams actually win?" | **chase_win_rate** (actual rate) |
| "Is the model biased up/down?" | **mean_predicted_win_prob** vs actual rate |

For a live win-probability widget, **log loss and calibration** matter most. AUC is a useful sanity check.

---

### Mini worked example (3 test rows)

| Row | y_test (actual) | Model prob | Pred at 50% | Log loss idea |
|-----|-----------------|------------|-------------|---------------|
| A | 1 (won) | 0.80 | Win ✓ | Small penalty (good) |
| B | 0 (lost) | 0.75 | Win ✗ | **Large penalty** (confidently wrong) |
| C | 1 (won) | 0.52 | Win ✓ | Small penalty |

- **AUC** cares that A (winner, 0.80) ranks above B (loser, 0.75) — but B still got a high score, so ranking isn't perfect.
- **Log loss** heavily punishes row B.
- **Accuracy:** 2/3 correct.

---

## 9. Feature columns glossary

### Score and state (both models)

| Column | Meaning |
|--------|---------|
| `over` | Overs completed (1–20) |
| `is_last_over` | 1 if this is the final over |
| `cum_runs` | Total runs scored so far |
| `cum_wkts` | Wickets lost so far |
| `wickets_left` | Wickets remaining (10 − cum_wkts) |
| `wickets_cat` | Bucket: "0-2", "3-5", "6+" wickets lost |
| `CRR` | Current run rate (runs per over so far) |
| `max_overs` | 20 (or shortened format) |
| `balls_per_over` | Usually 6 |

### Phase breakdown (runs/wickets in each phase)

| Column | Phase |
|--------|-------|
| `phase_1_runs_so_far`, `phase_1_wkts_so_far` | Overs 1–6 (powerplay) |
| `phase_2_runs_so_far`, `phase_2_wkts_so_far` | Overs 7–10 |
| `phase_3_runs_so_far`, `phase_3_wkts_so_far` | Overs 11–15 |
| `phase_4_runs_so_far`, `phase_4_wkts_so_far` | Overs 16–20 |
| `phase_bucket` | "PP", "Mid", "Death", etc. |

### Venue features

| Column | Meaning |
|--------|---------|
| `venue` | Stadium name (canonical) |
| `venue_group` | Top 25 venues + "Other" (XGBoost only) |
| `venue_avg_1st` | Typical 1st innings score at this venue |
| `venue_avg_2nd` | Typical 2nd innings score at this venue |
| `venue_n_1st`, `venue_n_2nd` | How many past matches at venue |

### Bat-first only (1st innings pace)

| Column | Meaning |
|--------|---------|
| `par_first_innings` | Expected winning 1st innings score at venue |
| `par_at_over` | Expected runs by this over (par × over/20) |
| `score_vs_par_pace` | cum_runs − par_at_over (+ = ahead of par) |
| `score_vs_venue_avg_pace` | cum_runs − venue_avg pace at this over |
| `above_par_first_innings` | "Strong" 1st innings target at venue |

### Chase only (2nd innings)

| Column | Meaning |
|--------|---------|
| `target` | Runs needed to win |
| `runs_required` | Runs still needed |
| `balls_left`, `overs_left` | Remaining deliveries |
| `RRR` | Required run rate |
| `rr_diff` | RRR − CRR (positive = behind required rate) |
| `chase_pressure` | Combined difficulty score (rate gap × overs left / wickets) |
| `target_vs_above_par` | Target minus "strong score" at venue |

### Other

| Column | Meaning |
|--------|---------|
| `toss_decision` | "bat" or "field" |
| `batting_team_won` | **Target (y)** — 1 if batting team won match |
| `sample_weight` | **Weight (w)** — training importance |

---

## 10. Two models: bat-first vs chase

| | Bat-first | Chase |
|--|-----------|-------|
| **File** | `bat_first_win_model.py` | `chase_win_model.py` |
| **Notebook** | `train_bat_first_win_model.ipynb` | `train_chase_win_model.ipynb` |
| **Innings** | 1st only | 2nd only |
| **Key features** | Pace vs par, venue avg | Target, RRR, chase_pressure |
| **Harder/easier?** | Harder (AUC ~0.67) | Easier (AUC ~0.90) |
| **Why?** | 1st innings outcome less determined by current score | Chase state strongly predicts result |

### FEATURE_COLS vs FEATURE_COLS_XGB

| | Logistic | XGBoost |
|--|----------|---------|
| Venue | Raw `venue` | `venue_group` (top 25 + Other) |
| Bat-first drops | — | `par_at_over`, `venue_par_at_over` (pace deltas already capture this) |
| Chase drops | — | `RRR`, `rr_diff` (chase_pressure already encodes rate gap) |

---

## 11. How to train a model (notebooks)

### Prerequisites

```bash
cd "t20 win prediction"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run order

1. **`etl_json_to_csv.ipynb`** — rebuild CSV from JSON (only if raw data changed)
2. **`train_bat_first_win_model.ipynb`** — train 1st innings model
3. **`train_chase_win_model.ipynb`** — train 2nd innings model

Each training notebook:
- Loads CSV → splits train/test → builds X, y, w
- Trains logistic baseline → prints 6 metrics
- Tunes XGBoost → prints 6 metrics
- Saves model + preprocessor + metrics JSON to `models/`

---

## 12. How to predict on new match situations

### Using saved model (Python)

```python
from bat_first_win_model import predict_bat_first_scenarios

scenarios = [
    {
        "over": 15,
        "cum_runs": 130,
        "cum_wkts": 4,
        "score_vs_par_pace": -2.1,
        # ... all SCENARIO_INPUT_COLS_XGB fields
        "venue": "eden gardens kolkata",
        "toss_decision": "bat",
        "wickets_cat": "3-5",
        "phase_bucket": "Mid",
    }
]

result = predict_bat_first_scenarios(scenarios, model_dir="models/")
print(result["win_prob"])  # e.g. 0.42
```

For chase, use `predict_chase_scenarios()` from `chase_win_model.py`.

### What happens under the hood

1. Load saved XGBoost model + preprocessor from `models/`
2. Map venue to `venue_group` using training data frequencies
3. Preprocess features (impute, one-hot encode)
4. `model.predict_proba(X)[:, 1]` → win probability

---

## 13. Important code terms

| Term | Meaning |
|------|---------|
| `TARGET_COL` | `"batting_team_won"` — 1 = won, 0 = lost |
| `WEIGHT_COL` | `"sample_weight"` — training row importance |
| `LEAKAGE_COLS` | Columns that must never be in X (would cheat) |
| `FEATURE_COLS` | Safe inputs for logistic regression |
| `FEATURE_COLS_XGB` | Slimmer inputs for XGBoost trees |
| `preprocessor` / `ColumnTransformer` | Fills missing numbers, one-hot encodes categories. **Fit on train only**, then transform test |
| `early_stopping_rounds` | XGBoost stops adding trees if validation log loss doesn't improve for 40 rounds |
| `baseline_logistic` | Simple model before XGBoost — sanity check |
| `add_venue_group()` | Buckets rare venues into "Other" using train-set frequency only |
| `time_split_by_match()` | Splits by match date — newest 20% → test |
| `train_val_split_by_match()` | Splits train again — newest 15% of train → validation |
| `tune_xgb_classifier()` | Grid search over 4 configs, pick lowest val log loss |
| `refit_xgb_on_full_train()` | Retrain best config on all training data |
| `evaluate_predictions()` | Computes all 6 metrics from y_true and y_prob |

---

## 14. FAQ — answers you can give out loud

**"What does this project do?"**
> We predict T20 win probability at every over. Two models: one for the team batting first, one for the team chasing. Output is a percentage like 67%.

**"What is X_train?"**
> The feature columns from training matches — score, wickets, overs, venue, etc. The model learns from X_train and y_train together.

**"What is y_train?"**
> The actual outcomes — did the batting team win? 1 or 0. Same for every over in that innings.

**"What is w_train / sample_weight?"**
> How much each row matters when learning. Recent matches (2021+) get weight 1.0; older matches get less. The model pays more attention to modern cricket.

**"Why don't we use w_test when evaluating?"**
> Weights only affect training — they tell the model what to focus on. Test evaluation asks: "given what the model learned, how good are its predictions?" That's a fair comparison using y_test only.

**"What's the difference between train, validation, and test?"**
> Train = teach the model. Validation = pick settings and stop early (during tuning). Test = final exam on newest matches the model never saw.

**"What is AUC?"**
> Can the model rank winners above losers? 0.5 = random, 1.0 = perfect. Our chase model is ~0.90; bat-first is ~0.67.

**"What is log loss?"**
> How honest are the probability numbers? Saying 99% when they lose is punished heavily. Lower is better. We tune XGBoost to minimize this.

**"What is chase_win_rate in the metrics?"**
> Not model quality — it's the actual win rate in the test set. Bat-first teams win ~44% of the time. Helps interpret accuracy.

**"Why is chase model much better than bat-first?"**
> In a chase, current score vs target is very informative. In 1st innings, the final outcome depends on what the other team does too — harder to predict from score alone.

**"What columns can't go into the model?"**
> Anything that leaks the answer: batting_team_won, match_id, team names, dates. See LEAKAGE_COLS in the source files.

---

## 15. Current model performance

From `models/*_metrics.json` on held-out test set (newest 20% of matches):

### Bat-first (1st innings)

| Metric | Logistic | XGBoost |
|--------|----------|---------|
| auc | 0.669 | 0.673 |
| log_loss | 0.688 | **0.645** |
| brier_score | 0.238 | **0.227** |
| accuracy_at_50pct | 0.626 | 0.619 |
| chase_win_rate | 0.442 | 0.442 |
| mean_predicted_win_prob | 0.444 | 0.488 |

XGBoost wins on log loss and Brier (better probabilities). Logistic is slightly better calibrated on average.

### Chase (2nd innings)

| Metric | Logistic | XGBoost |
|--------|----------|---------|
| auc | **0.910** | 0.901 |
| log_loss | **0.376** | 0.401 |
| brier_score | **0.122** | 0.128 |
| accuracy_at_50pct | **0.820** | 0.815 |
| chase_win_rate | 0.510 | 0.510 |
| mean_predicted_win_prob | 0.525 | **0.501** |

For chase, logistic baseline is surprisingly strong. XGBoost has better calibration (mean predicted closer to actual 51%).

---

## End-to-end summary (30-second version)

> We have one row per over in T20 matches. **X** is the match state — score, wickets, overs, venue. **y** is whether the batting team won. **w** makes recent matches count more during training.
>
> We train on older matches and test on the newest 20% to simulate predicting future games. The model outputs a win probability like 0.73.
>
> We measure **AUC** to see if winners get higher scores than losers, **log loss** and **Brier** to see if 73% really means ~73% over many similar situations, and **accuracy at 50%** if we only care about a binary pick.
>
> **chase_win_rate** on the test set is just how often teams actually won — about 44% batting first, 51% chasing. **mean_predicted_win_prob** tells us if the model's average guess matches that reality.
