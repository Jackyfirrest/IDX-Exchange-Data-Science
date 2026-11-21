"""Train the lightweight four-input model used by the Week 9 Streamlit app."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "California"
MODEL_PATH = PROJECT_ROOT / "models" / "week9_price_model.joblib"
FEATURES = ["LivingArea", "BedroomsTotal", "BathroomsTotalInteger", "LotSizeSquareFeet"]
TARGET = "ClosePrice"
RANDOM_STATE = 42


def load_data():
    columns = [
        "ListingKey", "CloseDate", TARGET, "ListPrice",
        "PropertyType", "PropertySubType", *FEATURES,
    ]
    frames = []
    for path in sorted(RAW_DIR.glob("CRMLSSold*.csv")):
        frame = pd.read_csv(path, usecols=lambda column: column in columns, low_memory=False)
        frame["SourceMonth"] = int(path.stem[-6:])
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No CRMLSSold CSV files found in {RAW_DIR}")

    data = pd.concat(frames, ignore_index=True)
    data = data[
        data["PropertyType"].eq("Residential")
        & data["PropertySubType"].eq("SingleFamilyResidence")
    ].copy()
    data["CloseDate"] = pd.to_datetime(data["CloseDate"], errors="coerce")
    for column in [TARGET, "ListPrice", *FEATURES]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.sort_values(["SourceMonth", "CloseDate"]).drop_duplicates("ListingKey", keep="last")
    price_ratio = data[TARGET] / data["ListPrice"]
    valid_target = (
        data[TARGET].ge(10_000)
        & (data["ListPrice"].le(0) | data["ListPrice"].isna() | price_ratio.between(0.2, 5.0))
    )
    data = data[valid_target].copy()

    invalid_rules = {
        "LivingArea": data["LivingArea"] <= 0,
        "BedroomsTotal": data["BedroomsTotal"] < 0,
        "BathroomsTotalInteger": data["BathroomsTotalInteger"] < 0,
        "LotSizeSquareFeet": data["LotSizeSquareFeet"] <= 0,
    }
    for column, invalid in invalid_rules.items():
        data.loc[invalid.fillna(False), column] = np.nan
    return data


def main():
    data = load_data()
    train = data[data["SourceMonth"].between(202504, 202603)].copy()
    test = data[data["SourceMonth"] == 202604].copy()

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestRegressor(
            n_estimators=50,
            min_samples_leaf=3,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])
    model.fit(train[FEATURES], train[TARGET])
    predicted = model.predict(test[FEATURES])

    percentage_errors = np.abs((test[TARGET].to_numpy() - predicted) / test[TARGET].to_numpy())
    metrics = {
        "r2": r2_score(test[TARGET], predicted),
        "mae": mean_absolute_error(test[TARGET], predicted),
        "rmse": mean_squared_error(test[TARGET], predicted) ** 0.5,
        "mape_pct": mean_absolute_percentage_error(test[TARGET], predicted) * 100,
        "mdape_pct": np.median(percentage_errors) * 100,
        "test_rows": len(test),
    }
    bundle = {
        "model": model,
        "features": FEATURES,
        "metrics": metrics,
        "training_period": "April 2025 to March 2026",
        "test_period": "April 2026",
        "model_purpose": "Simple four-input Streamlit demonstration",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)

    print(f"Saved model: {MODEL_PATH}")
    print(f"Training rows: {len(train):,} | Test rows: {len(test):,}")
    print(
        f"Test R2: {metrics['r2']:.3f} | MAE: ${metrics['mae']:,.0f} | "
        f"MAPE: {metrics['mape_pct']:.1f}% | MdAPE: {metrics['mdape_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
