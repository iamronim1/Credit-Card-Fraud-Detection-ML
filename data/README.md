# Data

The raw dataset (`creditcard.csv`, ~150 MB) is not committed to this repo — it's too large for GitHub and is publicly available directly from the source.

**Download it here:** [Credit Card Fraud Detection — Kaggle (ULB Machine Learning Group)](https://www.kaggle.com/mlg-ulb/creditcardfraud)

Once downloaded, place the file at:

```
data/creditcard.csv
```

## About the dataset

- 284,807 transactions made by European cardholders over two days in September 2013
- 492 are fraudulent (0.172% of all transactions)
- 30 input features: `Time`, `Amount`, and `V1`–`V28` (the result of a PCA transformation applied to the original features to protect cardholder identity)
- Target: `Class` (0 = legitimate, 1 = fraud)
- No missing values

Because the underlying features are PCA components, they can't be interpreted individually (e.g., "V14 is the transaction location") — the analysis in this project treats them as anonymized numerical signals and focuses on which ones separate fraud from normal activity statistically.
