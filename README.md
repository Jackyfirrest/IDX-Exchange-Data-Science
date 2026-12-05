# California Home Price Prediction

This project estimates the closing price of single-family homes using historical California Regional Multiple Listing Service (CRMLS) sales. It includes modeling notebooks, a held-out evaluation, and a four-input Streamlit demo.

## Data and preprocessing

Place the 15 authorized monthly `CRMLSSold*.csv` exports (February 2025 through April 2026) in `data/raw/California/`. See the [data dictionary](docs/data_dictionary.pdf) for field definitions. Raw exports and the credential-bearing task brief stay local.

The final pipeline keeps residential single-family homes, deduplicates listings, and screens implausible closing prices. List price is used only for that quality check. Numeric fields use training medians and missingness indicators. Categorical fields use an Unknown label and one-hot encoding with rare categories grouped. Linear Regression uses numeric scaling. Tree models use unscaled inputs.

The final training window is April 2025–March 2026 (129,619 sales). For tuning, March 2026 is held out from the development window. April 2026 is reserved for final evaluation (12,024 sales).

## Models and results

The notebooks cover Linear Regression, Decision Tree, Random Forest, and XGBoost. The feature-engineering experiment tested property age, bedrooms per bathroom, and school districts. The final Random Forest kept the base property and location features after the added features showed mixed validation results.

| Model | April 2026 R² | MAE | RMSE | MAPE | MdAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Random Forest | 0.767 | $204,350 | $762,596 | 13.0% | 8.1% |
| XGBoost | 0.745 | $237,426 | $796,469 | 17.0% | 11.6% |
| Four-input demo Random Forest | 0.448 | $537,564 | $1,173,120 | 47.2% | 31.2% |

The full Random Forest performed best. Its lowest median absolute percentage error was 5.9% for homes from $500k to under $750k. For homes at $2M and above, MdAPE rose to 13.1% and the median signed percentage error was −7.6%. See [metrics_summary.csv](metrics_summary.csv) for the Week 8 model and price-band results.

## Reproduce the analysis

From the repository root, install the dependencies and open Jupyter:

```powershell
python -m pip install -r requirements.txt
python -m jupyter notebook
```

- [Exploration](notebooks/01_exploration.ipynb) and [preprocessing](notebooks/02_preprocessing.ipynb)
- [Linear baseline](notebooks/03_baseline_model.ipynb) and [tree model comparison](notebooks/04_model_comparison.ipynb)
- [Feature engineering](notebooks/05_feature_engineering.ipynb) and [XGBoost](notebooks/05_advanced_models.ipynb)
- [Final evaluation](notebooks/06_evaluation.ipynb)

For the school-district experiment, save the [California School District Areas 2024–25 GeoJSON](https://data.ca.gov/dataset/california-school-district-areas-2024-25) as `data/external/school_district_areas_2024_25.geojson`. To rerun Week 8 and refresh the saved metrics:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/06_evaluation.ipynb --inplace --ExecutePreprocessor.timeout=1800
```

## Run the Streamlit demo

```powershell
python train_app_model.py
python -m streamlit run app.py
```

The training script creates the local `models/week9_price_model.joblib` file. The app loads that pipeline and estimates closing price from living area, bedrooms, bathrooms, and lot size. The four-input model has no location features and is intended for demonstration.

Example input: 2,000 sq ft of living area, 3 bedrooms, 2.5 bathrooms, and a 7,000 sq ft lot. The tested estimate was approximately $1.22 million.
