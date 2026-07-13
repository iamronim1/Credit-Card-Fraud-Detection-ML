# Credit Card Fraud Detection

> Detecting fraudulent transactions in a highly imbalanced dataset (0.17% fraud rate) using Logistic Regression, Random Forest, and XGBoost, with SMOTE for class balancing and SHAP for model interpretability.

---

## Problem Statement

Fraudulent transactions make up a tiny fraction of all credit card activity, but the cost of missing one is high. This project works with a real anonymized transaction dataset where fewer than 0.2% of records are fraud, and asks three practical questions:

1. Which features actually separate fraud from normal spending?
2. Which model, and which sampling strategy, catches the most fraud without drowning analysts in false alarms?
3. Can the model's decisions be explained well enough to trust in a financial setting?

Missing a fraudulent transaction costs a lot more than flagging a legitimate one by mistake, so this project treats **recall on the fraud class** as the main metric, while still tracking precision and F1 so that number doesn't tell the whole story on its own.

---

## Dataset

- **Source:** [Credit Card Fraud Detection, Machine Learning Group – ULB (Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 31 columns
- **Features:** `Time`, `Amount`, and 28 PCA-transformed components (`V1`–`V28`). The original features were anonymized for privacy, so the components can't be interpreted individually
- **Target:** `Class` (0 = normal, 1 = fraud)
- **Class balance:** 284,315 normal vs. **492 fraud transactions (0.172%)**
- **Missing values:** none

This imbalance is really the whole challenge of the project. A model that just predicted "not fraud" every single time would still be 99.8% accurate, so accuracy on its own doesn't tell you anything useful.

![Class distribution](results/images/01_class_distribution.png)

---

## Approach & Methodology

| Step | Details |
|---|---|
| Exploratory analysis | Class distribution, transaction amount distributions (raw and log-transformed), KDE and boxplot comparisons across all 28 PCA components by class, full correlation heatmap |
| Feature engineering | Standardized `Amount` and `Time`; added a log-transformed amount feature; derived quantile-based time-of-day and transaction-size bins |
| Train/test split | 70/30 stratified split to preserve the original class ratio in both sets |
| Class balancing | SMOTE (Synthetic Minority Oversampling) applied to the **training set only**; the test set is left untouched so evaluation reflects real-world conditions |
| Modeling | Logistic Regression, Random Forest, and XGBoost, each trained with and without SMOTE for direct comparison |
| Tuning | RandomizedSearchCV on Random Forest (10 candidate combinations, 2-fold CV, optimized for recall) |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, and precision-recall curves, with recall on the fraud class as the primary metric given the cost of a missed fraud |
| Interpretability | SHAP (TreeExplainer) on the Random Forest model, including global feature importance, a beeswarm plot, and a force plot for an individual fraud prediction |

Full step-by-step code and narrative are in [`notebooks/fraud_detection_pipeline.ipynb`](notebooks/fraud_detection_pipeline.ipynb).

---

## Key Results

### Where the signal comes from

Most of the 28 PCA components sit close to zero correlation with the fraud label, which makes sense since PCA decorrelates features by construction. A handful stand out, though: **V17, V14, V12, V10, V16, V3, and V7** have the strongest (negative) correlation with fraud, and the same features show up again as the top drivers in the SHAP analysis below.

![Top 10 correlated features](results/images/05_top10_correlated_features.png)

### Model comparison (trained on SMOTE-balanced data, evaluated on the untouched test set)

| Model | Accuracy | Fraud Precision | Fraud Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9770 | 0.062 | 0.872 | 0.116 |
| Random Forest (baseline) | 0.9994 | 0.854 | 0.791 | 0.821 |
| Random Forest (tuned, RandomizedSearchCV) | 0.9994 | 0.825 | 0.797 | 0.811 |
| **XGBoost** | 0.9985 | 0.548 | **0.818** | 0.656 |

*Best Random Forest parameters found by search: `n_estimators=150, min_samples_split=5, min_samples_leaf=2, max_depth=None`.*

Logistic Regression trained on SMOTE-balanced data catches 87% of fraud, but only 6% of its fraud flags turn out to be real fraud. That's not really usable in practice, analysts would spend most of their time chasing false alarms. Random Forest gives the best overall balance of precision and recall (F1 ≈ 0.82), and the tuned version barely changed anything over the baseline, which was a little surprising. XGBoost has the highest recall of the four (0.818) but the weakest precision, so it's really only worth using if catching more fraud matters more than the review workload it creates.

![Random Forest confusion matrix (SMOTE)](results/images/08_confusion_matrix_rf_smote.png)

### Does SMOTE actually help?

| Model | Sampling | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | No SMOTE | 0.861 | 0.628 | 0.727 |
| Logistic Regression | With SMOTE | 0.062 | 0.872 | 0.116 |
| Random Forest | No SMOTE | 0.958 | 0.764 | 0.850 |
| Random Forest | With SMOTE | 0.854 | 0.791 | 0.821 |

SMOTE affects the two models very differently. Logistic Regression overcorrects hard: recall jumps from 0.63 to 0.87, but precision falls off a cliff, from 0.86 down to 0.06. Random Forest barely needs the help. Even with zero resampling it's already at 0.76 recall and 0.96 precision, and SMOTE only nudges recall up a little while giving back some precision in return. Basically, tree ensembles deal with imbalance fine on their own, while linear models depend on resampling a lot more.

![Random Forest, no SMOTE](results/images/17_confusion_matrix_rf_no_smote.png)

### Beyond a single threshold

A fixed 0.5 cutoff isn't really how this would get used in the real world, an analyst is more likely working through a ranked queue of alerts than a single yes/no call. That's why ROC-AUC and precision-recall curves matter here as much as any one confusion matrix.

- Logistic Regression: **ROC-AUC = 0.966**, Average Precision = 0.708
- Random Forest (baseline): Average Precision = 0.835
- Random Forest (tuned): Average Precision = 0.830
- XGBoost: Average Precision = 0.817

![ROC curve — Logistic Regression](results/images/07_roc_curve_logreg.png)
![Precision-recall — baseline vs. tuned Random Forest](results/images/11_pr_comparison_rf_baseline_vs_tuned.png)

### What the model is actually looking at

SHAP values on the Random Forest back up the correlation analysis: **V12, V4, V14, V3, V10, and V11** are consistently the biggest drivers of a fraud prediction. The engineered `log_amount` and `scaled_time` features matter too, just less. The force plot below shows one fraud case the model flagged at 98% confidence, and which features pushed it there.

![SHAP feature importance](results/images/13_shap_feature_importance.png)
![SHAP force plot — single fraud case](results/images/15_shap_force_plot.png)

> Full EDA, every model's classification report and confusion matrix, and additional SHAP visualizations are in the [notebook](notebooks/fraud_detection_pipeline.ipynb) and the [final report](report/03_final_report.pdf).

---

## Tech Stack

- **Python 3.10**
- **pandas / NumPy** — data manipulation
- **matplotlib / seaborn** — visualization
- **scikit-learn** — preprocessing, Logistic Regression, Random Forest, RandomizedSearchCV, evaluation metrics
- **imbalanced-learn** — SMOTE
- **XGBoost** — gradient-boosted trees
- **SHAP** — model explainability

---

## Repository Structure

```
.
├── notebooks/
│   └── fraud_detection_pipeline.ipynb   # Full analysis: EDA → preprocessing → modeling → SHAP
├── report/
│   ├── 01_project_proposal.pdf          # Initial problem statement & analytic plan
│   ├── 02_progress_report.pdf           # Midpoint write-up
│   └── 03_final_report.pdf              # Final write-up with full results
├── results/
│   └── images/                          # Key plots exported from the notebook
├── data/
│   └── README.md                        # Dataset download instructions (raw file not committed)
├── requirements.txt
└── .gitignore
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the data
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv`. It's about 150 MB, so it's git-ignored rather than committed; see [`data/README.md`](data/README.md) for details.

### 3. Run the notebook
Open `notebooks/fraud_detection_pipeline.ipynb` and run top to bottom. It will:
- Load and explore the dataset
- Scale and engineer features
- Split the data and apply SMOTE to the training set
- Train and evaluate Logistic Regression, Random Forest (baseline + tuned), and XGBoost
- Generate SHAP explanations for the Random Forest model

---

## Author

Md Raisul Islam Roni
