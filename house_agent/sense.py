# --- house_agent/sense.py ---
import pandas as pd
from .types import Facts

def load_data(path: str = "data/AmesHousing.csv") -> pd.DataFrame:
    return pd.read_csv(path)

def sense(df: pd.DataFrame, target: str = "SalePrice") -> Facts:
    missing_rate = float(df.isna().mean().mean())
    skew = float(df[target].skew()) if target in df.columns else 0.0
    return Facts(n_rows=len(df), n_cols=df.shape[1], target_skew=skew, missing_rate=missing_rate)
