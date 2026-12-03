# Laptop Price Prediction

Predicting a laptop's price from its specifications (CPU, RAM, storage, screen, GPU, brand…) with classical machine learning. The project covers the full workflow: cleaning messy text columns, engineering useful features, comparing six regression models with cross-validation, and producing a submission file.

![Model comparison](images/model_comparison.png)

## Results

All models were evaluated with **5-fold cross-validation** on the training data. The target is `log(price)`, because prices are skewed: a few very expensive laptops would otherwise dominate the error.

| Model | Mean R² | Notes |
|---|---|---|
| **Polynomial regression (degree 2)** | **0.865** | Best score. Degrees 3–5 overfit badly (R² drops to 0.46 and below). |
| Lasso | 0.851 | Alpha tuned with GridSearchCV |
| Ridge | 0.851 | Alpha tuned with GridSearchCV (best α = 0.1), used for the submission |
| Linear regression | 0.851 | Baseline |
| Elastic Net | 0.849 | |
| Decision tree (depth 7) | 0.837 | Depth searched from 2 to 7 |

**R²** shows how much of the price variation the model explains: 1.0 is perfect, 0 is no better than always guessing the average. An R² of 0.85–0.87 means the specs explain most of what drives a laptop's price.

## Feature engineering

The raw data stores much of its information as text, for example `"IPS Panel Full HD / Touchscreen 1920x1080"` or `"256GB SSD + 1TB HDD"`. Turning that text into useful numbers was most of the work:

| New feature | Built from | How |
|---|---|---|
| `Touchscreen`, `Ips` | Screen description | 1 if the text contains "Touchscreen" / "IPS", else 0 |
| `ppi` (pixels per inch) | Resolution + screen size | √(width² + height²) ÷ inches, which replaces 3 weaker columns |
| `SSD`, `HDD` (GB) | Memory text | Parsed combined drives like "256GB SSD + 1TB HDD" into separate numeric columns |
| `CPU_Tier` (1–4) | CPU model name | Grouped hundreds of CPU names into Low / Mid / High / Very high |
| `GPU_Tier` | GPU model name | Integrated → entry → mid → high-end dedicated GPU |
| `OS` | Operating system | Merged versions into Windows / Mac / Other |

I also removed `ppi` outliers using the IQR method and one-hot encoded the remaining categorical columns (brand, type, OS).

<p>
  <img src="images/price_distribution_log.png" width="45%" alt="Distribution of log price">
  <img src="images/correlation_heatmap.png" width="50%" alt="Correlation heatmap">
</p>

## Training behaviour

To check that the model was learning steadily without overfitting, I trained an `SGDRegressor` epoch by epoch and tracked the training and validation error:

![SGD loss curve](images/sgd_loss_curve.png)

## Tools

Python · pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, KFold) · matplotlib · seaborn

## Files

| File | Contents |
|---|---|
| `laptop_price_ml.ipynb` | Full notebook: cleaning, feature engineering, EDA, models, submission |
| `Edited_laptop_price_ml.ipynb` | Annotated version with notes on each step |
| `train_data.csv`, `test_data.csv` | Kaggle competition data |
| `submission.csv` | Predicted prices for the test set |

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook laptop_price_ml.ipynb
```
