"""Week 9 Streamlit demo for California single-family home price prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "week9_price_model.joblib"

st.set_page_config(page_title="California Home Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


st.title("California Home Price Predictor")
st.caption("Week 9 demo for residential single-family properties")
st.write("Enter four basic property characteristics to estimate the closing price.")

if not MODEL_PATH.exists():
    st.error("The trained model file is missing. Run `python train_app_model.py` first.")
    st.stop()

bundle = load_model_bundle()
metrics = bundle["metrics"]

with st.form("property_form"):
    left, right = st.columns(2)
    with left:
        living_area = st.number_input(
            "Living area (sq ft)", min_value=200, max_value=20_000, value=1_800, step=100
        )
        bedrooms = st.number_input(
            "Bedrooms", min_value=0, max_value=20, value=3, step=1
        )
    with right:
        bathrooms = st.number_input(
            "Bathrooms", min_value=0.0, max_value=20.0, value=2.0, step=0.5
        )
        lot_size = st.number_input(
            "Lot size (sq ft)", min_value=200, max_value=1_000_000, value=6_000, step=500
        )
    submitted = st.form_submit_button("Predict closing price", type="primary", use_container_width=True)

if submitted:
    property_data = pd.DataFrame([{
        "LivingArea": living_area,
        "BedroomsTotal": bedrooms,
        "BathroomsTotalInteger": bathrooms,
        "LotSizeSquareFeet": lot_size,
    }])
    predicted_price = max(0.0, float(bundle["model"].predict(property_data)[0]))

    st.subheader("Estimated closing price")
    st.metric("Prediction", f"${predicted_price:,.0f}")
    st.info(
        "This is an educational estimate based on four property characteristics. "
        "Location and market conditions are not included in this simplified demo."
    )

with st.expander("Model information"):
    st.write(f"Training period: {bundle['training_period']}")
    st.write(f"Test period: {bundle['test_period']} ({metrics['test_rows']:,} sales)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Test R²", f"{metrics['r2']:.3f}")
    col2.metric("Test MAE", f"${metrics['mae']:,.0f}")
    col3.metric("Test MdAPE", f"{metrics['mdape_pct']:.1f}%")
