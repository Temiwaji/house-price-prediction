# House Price Prediction with Regularized Regression

Estimating residential sale prices from 80 property features using the [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dataset (1,460 properties).

## The problem

A real estate company needs to price listings on evidence rather than gut feeling. Overpricing means unsold inventory and holding costs; underpricing means lost revenue — a systematic $10K underestimate across 50 sales is half a million dollars gone.

## Approach

1. **Business problem framing** — stakeholders, target variable, cost of prediction errors
2. **Data preparation** — median/mode imputation across 19 columns with missing values, one-hot encoding (~229 features), type corrections, leak-free scaling
3. **EDA** — price distribution, univariate and bivariate analysis, correlation heatmap
4. **Modelling** — OLS Linear Regression (top-50 features via F-test), Ridge, and Lasso, tuned with GridSearchCV over alpha ∈ {0.01, 0.1, 1, 10, 100}
5. **Diagnostics** — predicted vs actual, residual plots, Q-Q plot, learning curves
6. **Evaluation & recommendations** — metrics interpreted in business terms, ranked value drivers for agents

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression (top 50) | ~$20–30K | ~$28–40K | ~0.80–0.85 |
| **Ridge (alpha=10)** | **$20,727** | **$34,263** | **0.8554** |
| Lasso (alpha=10) | $20,564 | $46,362 | 0.7352 |

Ridge Regression is the recommended model. The strongest value drivers: overall build quality, living area, garage capacity, basement area, and construction year.

## Files

- `house_price_prediction.ipynb` — full notebook with code, outputs and commentary
- `project_report.pdf` — written report summarising the analysis and findings

## Tools

Python · pandas · scikit-learn · matplotlib · seaborn

---
*Nwajiunor Edgar-Odurombi · [Portfolio](https://temiwaji.github.io) · [LinkedIn](https://www.linkedin.com/in/nwajiunor-edgar-38274a1b6/)*
