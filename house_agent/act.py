
import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.compose import TransformedTargetRegressor
from .types import State, Metrics

def _apply_outliers(df: pd.DataFrame, state: State, target: str) -> pd.DataFrame:
    if state.outliers == "gr_liv_area_rule" and "Gr Liv Area" in df.columns:
        return df[df["Gr Liv Area"] < 4000]
    return df

def _make_estimator(state: State):
    m = state.model
    hp = state.hyperparams or {}
    if m == "linear":     base = LinearRegression(**hp)
    elif m == "ridge":    base = Ridge(**hp)
    elif m == "elasticnet": base = ElasticNet(max_iter=50000, **hp)
    elif m == "svr":      base = SVR(**hp)
    elif m == "knn":      base = KNeighborsRegressor(**hp)
    elif m == "rf":       base = RandomForestRegressor(criterion="squared_error", n_jobs=-1, **hp)
    elif m == "xgb":      base = XGBRegressor(objective="reg:squarederror", n_estimators=300, n_jobs=-1, **hp)
    else: raise ValueError(f"Unknown model: {m}")
    return base

def _build_preprocessor(X: pd.DataFrame, state: State) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # numeric: impute median, optionally scale
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if state.scaling == "standard" or state.model in ("linear","ridge","elasticnet","svr","knn"):
        num_steps.append(("scale", StandardScaler(with_mean=True, with_std=True)))

    num_pipe = Pipeline(num_steps)

    # categorical: impute constant, one-hot (ignore unknowns)
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]) if cat_cols else "drop"

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ],
        remainder="drop",
        n_jobs=None
    )

def evaluate_state(df: pd.DataFrame, state: State, target: str = "SalePrice") -> Metrics:
    # Drop NaN target and apply outlier rule
    df2 = df.copy()
    df2 = df2[~df2[target].isna()]
    df2 = _apply_outliers(df2, state, target)

    y = df2[target].astype(float)
    X = df2.drop(columns=[target])

    pre = _build_preprocessor(X, state)
    base_est = _make_estimator(state)

    # handle target transform via TransformedTargetRegressor (correctly in CV)
    if state.target_transform == "log1p":
        est = TransformedTargetRegressor(
            regressor=Pipeline([("prep", pre), ("model", base_est)]),
            func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )
    else:
        est = Pipeline([("prep", pre), ("model", base_est)])

    # 5-fold CV with parallelism
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": make_scorer(mean_absolute_error, greater_is_better=False),
        "rmse": make_scorer(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)), greater_is_better=False),
        "r2": make_scorer(r2_score)
    }
    cv = cross_validate(est, X, y, cv=kf, scoring=scoring, n_jobs=-1, return_train_score=False)
    mae = float(-np.mean(cv["test_mae"]))
    rmse = float(-np.mean(cv["test_rmse"]))
    r2 = float(np.mean(cv["test_r2"]))

    return Metrics(mae=mae, rmse=rmse, r2=r2, details={"n": int(len(df2)), "cv": 5})
