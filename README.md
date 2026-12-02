# Predicting Video Streaming Quality of Experience (MOS)

Machine learning pipeline that predicts the **Mean Opinion Score (MOS, 1–5)** of video streaming sessions from technical, network, device and user features. The project compares four models against a Logistic Regression baseline, tunes the best one with user-grouped cross-validation, and explains it with an ablation study and permutation importance.

---

## Project Flow

```
Load data → EDA → Preprocessing & grouped split → Baseline → Feature engineering
        → Model comparison → Hyperparameter tuning → Ablation study
        → Model interpretation → Final model
```

| # | Stage | What is done |
|---|---|---|
| 1 | **Data loading and checks** | Shape, missing values, data types, duplicate rows, duplicate IDs, unique users and sessions. |
| 2 | **Exploratory Data Analysis** | MOS class distribution, numerical and categorical feature distributions, feature vs MOS plots, Pearson correlation matrix, Spearman correlation of subjective feedback, IQR outlier investigation. |
| 3 | **Preprocessing** | Target and feature definition, then a **user-grouped 80/20 train/test split**. |
| 4 | **Baseline model** | Standard Logistic Regression (no resampling, no class weights) on the raw features. |
| 5 | **Feature engineering** | Ratio, interaction and log features. Logistic Regression is re-run to confirm the features help. |
| 6 | **Model comparison** | Four models compared against the baseline using the same pipeline and metrics. |
| 7 | **Hyperparameter tuning** | `GridSearchCV` with `StratifiedGroupKFold` on the best model, scored by Macro F1. |
| 8 | **Ablation study** | Removes one design choice or feature group at a time and measures the change in CV Macro F1. |
| 9 | **Model interpretation** | Permutation importance on the test set. |
| 10 | **Final model** | Test-set evaluation, confusion matrix, and the model saved with `joblib`. |

---

## Dataset

- File: `pokemon.csv` (video streaming sessions with a MOS rating; the file name is as used in the notebook).
- Target: `MOS` (integer 1–5, imbalanced: class 4 is the majority).
- Feature groups:
  - **QoA** (application): VLC bitrate, framerate, dropped frames, audio rate, audio loss, buffering count and time, resolution
  - **QoS** (service): network type, operator
  - **QoD** (device): model, OS version, API level
  - **QoU** (user): age, sex, usage frequency
  - **QoF** (user feedback): `QoF_begin`, `QoF_shift`, `QoF_audio`, `QoF_video`
- Dropped before modelling: `id`, `user_id` (identifiers) and all `QoF_*` columns. They are subjective feedback given after the session, so they would not be available at prediction time and would leak the target.

---

## Key Design Decisions

**Grouped split.** The same user can have several sessions, so a random split would put one user in both train and test. The data is split with `GroupShuffleSplit` on `user_id` (seed 42), and all cross-validation uses `StratifiedGroupKFold`.

| | Train | Test |
|---|---|---|
| Sessions | 1185 | 358 |
| Users | 144 | 37 |
| Overlapping users | 0 | 0 |

**Preprocessing.** Median imputation and standard scaling for numerical features. Most-frequent imputation and one-hot encoding (`handle_unknown='ignore'`) for categorical features. Fitted on the training set only.

**Engineered features.**
- Average buffering duration per event
- Bitrate per frame
- Audio-to-video rate ratio
- Bitrate × framerate interaction
- `log1p` of bitrate, dropped frames, audio rate, audio loss, buffering count and buffering time

**Metrics.** Accuracy alone is misleading here, because always predicting the majority class gives a high score. Results are reported with Accuracy, Balanced Accuracy, Macro F1, Weighted F1, MAE and Quadratic Weighted Kappa (QWK). Macro F1 and Balanced Accuracy measure fairness across classes. MAE and QWK measure how far predictions are from the true rating, since MOS is ordered.

---

## Models

| Model | Role |
|---|---|
| Logistic Regression | Baseline |
| Random Forest Classifier (class weights) | Bagging, handles imbalance without synthetic data |
| XGBoost (class weights) | Boosting |
| Ordinal Logistic Regression (`mord.LogisticAT`) | Respects the ordering of MOS |
| Random Forest Regressor (rounded to 1–5) | Treats MOS as a continuous target |

---

## Results (test set, 358 sessions from 37 users)

| Model | Accuracy | Balanced Acc. | Macro F1 | Weighted F1 | MAE | QWK |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.6117 | 0.3965 | 0.3815 | 0.5273 | 0.4665 | 0.5663 |
| Logistic Regression + feature engineering | 0.6257 | 0.4203 | 0.4224 | 0.5474 | 0.4385 | 0.6049 |
| XGBoost (class weights) | 0.4972 | 0.4953 | 0.4741 | 0.5201 | 0.6089 | 0.5787 |
| Ordinal Logistic Regression | 0.6313 | 0.4536 | 0.4699 | 0.5681 | 0.4274 | 0.6247 |
| Random Forest Regressor (rounded) | 0.6285 | 0.4368 | 0.4377 | 0.5523 | 0.4078 | 0.6606 |
| Random Forest (class weights) | 0.5475 | 0.5344 | 0.5036 | 0.5646 | 0.5391 | 0.6388 |
| **Random Forest (class weights, tuned)** | 0.5419 | **0.5389** | **0.5043** | 0.5598 | 0.5447 | 0.6345 |

**Final model: Random Forest with class weights, tuned.**
- Best parameters: `max_depth=20`, `min_samples_leaf=1`, `min_samples_split=5`, `n_estimators=200`
- Grouped CV Macro F1: 0.467
- It has the best Macro F1 and Balanced Accuracy, so it performs most evenly across the five MOS classes.
- The Random Forest Regressor and Ordinal Logistic Regression have lower MAE and higher accuracy, but they almost never predict MOS 5 (class 5 F1 of 0.03 and 0.12). Their accuracy comes mostly from predicting the majority class.
- Tuning gave no meaningful gain over the default Random Forest.

---

## Ablation Study

Each variant removes one component from the final model. Scores are grouped-CV Macro F1; differences under about 0.01 should be treated as noise.

| Variant | CV Macro F1 | Δ vs full model |
|---|---|---|
| Without Video quality | 0.4742 | +0.0072 |
| **Full model** | 0.4670 | 0.0000 |
| Without Audio | 0.4641 | −0.0029 |
| No feature engineering | 0.4587 | −0.0083 |
| No class weights | 0.4498 | −0.0173 |
| Without User (QoU) | 0.4433 | −0.0238 |
| Without Network (QoS) | 0.4408 | −0.0262 |
| Without Device (QoD) | 0.4315 | −0.0355 |
| Without Buffering | 0.3897 | −0.0773 |

Findings:
- **Buffering features are the dominant driver of MOS.**
- Device, network and user features each add a small but real contribution.
- Class weights are needed for balanced performance across classes.
- Audio and video groups are redundant with other features, because removing either group does not reduce the score.
- Feature engineering helps the Logistic Regression clearly but is a marginal contributor for the Random Forest.

---

## Model Interpretation

Permutation importance (drop in Macro F1 when a feature is shuffled, 20 repeats, test set). The strongest and most reliable features are:

1. `QoA_VLCframerate`
2. `QoA_BUFFERINGtime` and `QoA_BUFFERINGtime_log`
3. `QoA_VLCaudiorate` and `QoA_VLCaudiorate_log`
4. `QoS_operator`
5. `Video_bitrate_framerate_interaction`

Raw and log versions of the same quantity share their importance, so each looks smaller than the underlying quantity actually is. Several engineered ratios and device features have importance within their own standard deviation and cannot be told apart from zero individually.

---

## Limitations

- The test set is small (358 sessions, 37 users), so differences of a few hundredths between models are not reliable.
- The tuned model's CV Macro F1 (0.467) is lower than its test Macro F1 (0.504). The CV folds train on only about 790 sessions each, so use the CV figure as the more conservative estimate.
- All models struggle with the rare classes (MOS 2, 3 and 5).
- Ablation variants reuse the hyperparameters tuned for the full model, which slightly favours the full model.

---

## Repository Structure

```
.
├── code_pokemon.ipynb            # Full pipeline, run top to bottom
├── pokemon.csv            # Dataset
├── final_rf_model.pkl     # Saved final model (created by the notebook)
└── README.md
```

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost mord joblib
jupyter notebook code_pokemon.ipynb
```

Run the notebook from top to bottom. All random seeds are fixed at 42.

To load the saved model:

```python
import joblib
model = joblib.load('final_rf_model.pkl')
# X must contain the same columns as the training features after engineer_qoe_features()
predictions = model.predict(X)
```
