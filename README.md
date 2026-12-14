# Credit Risk Prediction: XGBoost, SHAP, FastAPI and Docker

An end-to-end machine learning system that predicts whether a borrower will become seriously delinquent (90+ days overdue) within two years. It covers EDA, feature engineering, model comparison, SHAP explainability, a cost-based decision threshold, and a Dockerized FastAPI service that returns a decision plus the top risk factors.

**Live demo:** https://credit-risk-ml-z6yh.onrender.com (opens the interactive API docs)

> Hosted on a free tier, so the first request after a period of inactivity can take about a minute while the service wakes up.

## Try it

Open the live demo, go to `POST /predict`, click **Try it out** and run this sample borrower:

```json
{
  "utilization": 1.096, "age": 40,
  "past_due_30_59": 3, "past_due_60_89": 2, "times_90_days_late": 3,
  "debt_ratio": 0.4, "monthly_income": 3083,
  "open_credit_lines": 8, "real_estate_loans": 1, "dependents": 3
}
```

Or from the terminal:

```bash
curl -X POST https://credit-risk-ml-z6yh.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"utilization":1.096,"age":40,"past_due_30_59":3,"past_due_60_89":2,"times_90_days_late":3,"debt_ratio":0.4,"monthly_income":3083,"open_credit_lines":8,"real_estate_loans":1,"dependents":3}'
```

The response contains the default probability, the decision (approve or decline) and the top risk factors, for example Payment history and Credit utilization.

## Problem and metrics

- **Data:** Kaggle "Give Me Some Credit" (about 150,000 borrowers, about 7% defaults).
- **Class imbalance:** a model that always predicts "no default" would be about 93% accurate and useless, so accuracy is not used.
- **Metrics:** ROC-AUC (ranking quality), PR-AUC (focuses on the rare class; the random baseline is about 0.067), KS statistic (standard in credit scoring), and precision and recall at a business-driven threshold.

## Approach

1. **EDA:** found placeholder codes (96 and 98) in the late-payment columns, impossible ages, extreme utilization and debt ratios, and about 20% missing income.
2. **Cleaning without leakage:** fixed rules applied before the split; outlier caps fitted on the training set only and saved for the API. Stratified 80/20 split.
3. **Feature engineering:** total and severity-weighted late payments, a placeholder-code flag, income-missing flag, income per dependent, and an over-limit flag.
4. **Model comparison:** logistic regression baseline vs XGBoost vs LightGBM, with stratified 5-fold cross-validation, on raw vs engineered features.
5. **Tuning:** randomized search (25 candidates) optimizing PR-AUC.
6. **Threshold:** chosen from out-of-fold predictions by minimizing expected cost.
7. **Explainability:** SHAP (global and per-borrower).
8. **Serving:** FastAPI with input validation, Dockerized, deployed on Render.

## Results

### Cross-validation (training set, 5 folds, mean ± std)

| Features | Model | ROC-AUC | PR-AUC |
|---|---|---|---|
| raw | Logistic Regression | 0.8489 ± 0.0062 | 0.3731 ± 0.0082 |
| raw | XGBoost | 0.8649 ± 0.0058 | 0.4006 ± 0.0091 |
| raw | LightGBM | 0.8626 ± 0.0055 | 0.3955 ± 0.0081 |
| engineered | Logistic Regression | 0.8507 ± 0.0062 | 0.3805 ± 0.0093 |
| engineered | XGBoost | 0.8652 ± 0.0057 | 0.4017 ± 0.0088 |
| engineered | LightGBM | 0.8629 ± 0.0052 | 0.3957 ± 0.0091 |

### Final model on the held-out test set (used once)

| Metric | Value |
|---|---|
| ROC-AUC | 0.871 |
| PR-AUC | 0.405 (about 6x the random baseline) |
| KS | 0.586 |
| Precision / Recall at threshold 0.17 | 0.372 / 0.561 |

Confusion matrix at the chosen threshold (30,000 test borrowers, 2,005 defaulters):

|  | Predicted good | Predicted default |
|---|---|---|
| Actual good | 26,095 | 1,900 |
| Actual default | 881 | 1,124 |

### Findings

- XGBoost and LightGBM performed comparably; the gap is smaller than the fold-to-fold variation.
- Boosted trees beat the logistic baseline by about 0.015 ROC-AUC.
- Feature engineering gave only a marginal gain, within the noise. Trees can learn these combinations themselves. The features were kept because they make explanations easier to read.
- Class weighting (`scale_pos_weight`) did not improve ranking (PR-AUC 0.4017 vs 0.4022), so it was not used. This keeps predicted probabilities closer to real default probabilities.
- Hyperparameter tuning added very little (CV PR-AUC 0.4017 to 0.4044).
- Test results match cross-validation, which suggests no overfitting or leakage.
- The cost-optimal threshold came out at 0.17, matching the theoretical value 1/(1+5) ≈ 0.167 for a 5:1 cost ratio.
- Under that assumed cost ratio, expected cost falls from 10,025 (approve everyone) to 6,305, about a 37% reduction.

## Explainability (SHAP)

Utilization of credit lines is the strongest driver, followed by late-payment history and age. Risk rises almost monotonically with utilization.

![SHAP feature importance](reports/figures/shap_bar.png)
![SHAP beeswarm](reports/figures/shap_beeswarm.png)
![SHAP dependence: utilization](reports/figures/shap_dependence.png)
![SHAP waterfall for one high-risk borrower](reports/figures/shap_waterfall.png)

SHAP values describe what the model uses, not causal effects. Correlated features (the late-payment columns) share credit, so the API groups features into concepts (Payment history, Credit utilization, Age, and so on) before reporting top risk factors.

## Avoiding train/serve skew

The API applies the same steps as training, in the same order: replace placeholder codes, apply the saved training caps, run the shared `add_features` function, and use the saved column order. `check_skew.py` sends rows from the test set to the running API and compares its probabilities with the offline pipeline; they match to 4 decimals.

## Run it locally

```bash
git clone https://github.com/ekta-08-16/credit-risk-ml.git
cd credit-risk-ml
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Download `cs-training.csv` from the Kaggle "Give Me Some Credit" competition into `data/`, then run the notebooks in `notebooks/` in order. Trained model files are already in `models/`.

**API without Docker:**

```bash
python -m uvicorn app.main:app --reload
```

**API with Docker:**

```bash
docker build -t credit-risk-api .
docker run -p 8001:10000 credit-risk-api
```

Then open `http://localhost:8001`.

## Project structure

```
credit-risk-ml/
├── app/            FastAPI service (schemas, endpoints)
├── src/            data cleaning and feature engineering
├── notebooks/      EDA, splitting, features, models, tuning, SHAP
├── models/         trained model, threshold config, saved caps
├── reports/figures SHAP plots used in this README
├── Dockerfile
├── requirements.txt
└── requirements-api.txt
```

## Limitations

- The 5:1 cost ratio between a missed default and a wrongly declined borrower is an assumption. A real lender would take it from finance data.
- A single public dataset; no out-of-time validation.
- No fairness or bias audit, which a real credit system would need. Age is used as a feature here, which would not be allowed in many jurisdictions.
- No monitoring, retraining or drift detection.
- Free-tier hosting means cold starts.
