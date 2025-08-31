# gui.py — Streamlit demo for your Agentic House project
import json
import numpy as np
import pandas as pd
import streamlit as st

from house_agent.sense import load_data
from house_agent.types import State
from house_agent.act import _build_preprocessor, _make_estimator
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

BEST_PATH = "artifacts/best.json"
DATA_PATH = "data/AmesHousing.csv"
TARGET = "SalePrice"

@st.cache_resource
def load_best_and_fit():
    # load training data
    df = load_data(DATA_PATH)
    df2 = df[~df[TARGET].isna()].copy()
    X_train = df2.drop(columns=[TARGET])
    y_train = df2[TARGET].astype(float)

    # load best state
    with open(BEST_PATH, "r") as f:
        best = json.load(f)
    state = State(**best["state"])
    metrics = best["metrics"]

    # build pipeline
    pre = _build_preprocessor(X_train, state)
    base = _make_estimator(state)
    if state.target_transform == "log1p":
        pipe = TransformedTargetRegressor(
            regressor=Pipeline([("prep", pre), ("model", base)]),
            func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )
    else:
        pipe = Pipeline([("prep", pre), ("model", base)])

    # fit on full data once (cached)
    pipe.fit(X_train, y_train)

    # keep training column names & dtypes to construct 1-row inputs later
    dtypes = X_train.dtypes.to_dict()
    return pipe, X_train.columns.tolist(), dtypes, state, metrics

def blank_input_row(cols, dtypes):
    """Create a single-row DF with all training columns present."""
    data = {}
    for c in cols:
        dt = dtypes[c]
        if pd.api.types.is_numeric_dtype(dt):
            data[c] = [np.nan]
        else:
            data[c] = [None]
    return pd.DataFrame(data)

st.set_page_config(page_title="Agentic House — Demo", layout="centered")
st.title("Agentic House: Sense → Think → Act → Reflect")
st.caption("Live demo of agent’s best pipeline (Ridge/log1p etc.)")

pipe, train_cols, train_dtypes, best_state, best_metrics = load_best_and_fit()

with st.expander("Best pipeline (from agent search)", expanded=True):
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (CV)", f"{best_metrics['mae']:.0f}")
    c2.metric("RMSE (CV)", f"{best_metrics['rmse']:.0f}")
    c3.metric("R² (CV)", f"{best_metrics['r2']:.3f}")
    st.json(best_state.__dict__)

st.markdown("---")
st.subheader("Predict a home’s price")

# minimal inputs (the rest will be left as NaN/None; the pipeline imputers handle them)
# you can add more fields as you like
neighborhoods = [
    "NAmes","CollgCr","OldTown","Edwards","Somerst","NridgHt","Gilbert","Sawyer",
    "NWAmes","SawyerW","Mitchel","Crawfor","BrkSide","IDOTRR","Timber","NoRidge",
    "Veenker","SWISU","ClearCr","MeadowV","StoneBr","Blmngtn","BrDale","NPkVill",
    "Blueste","Greens","GrnHill","Landmrk"
]
col1, col2 = st.columns(2)
with col1:
    gr_liv_area = st.number_input("Above-ground living area (Gr Liv Area, sqft)", min_value=200, max_value=10000, value=1500, step=50)
    overall_qual = st.slider("OverallQual (1–10)", 1, 10, 6)
with col2:
    year_built = st.number_input("YearBuilt", min_value=1870, max_value=2023, value=2000, step=1)
    neighborhood = st.selectbox("Neighborhood", neighborhoods, index=neighborhoods.index("NAmes"))

if st.button("Predict price"):
    # build a single-row input with all training columns present
    row = blank_input_row(train_cols, train_dtypes)

    # set the few fields we expose in the UI
    if "Gr Liv Area" in row.columns: row.loc[0, "Gr Liv Area"] = gr_liv_area
    if "OverallQual" in row.columns: row.loc[0, "OverallQual"] = overall_qual
    if "YearBuilt" in row.columns: row.loc[0, "YearBuilt"] = year_built
    if "Neighborhood" in row.columns: row.loc[0, "Neighborhood"] = neighborhood

    # predict
    try:
        y_hat = float(pipe.predict(row)[0])
        st.success(f"Estimated SalePrice: **${y_hat:,.0f}**")
        st.caption("Note: other features are imputed by the pipeline; add more fields to refine.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("Powered by sklearn Pipelines + heuristic search for pipeline design.")
