from dataclasses import dataclass, field
from typing import Dict, Any, Optional

@dataclass
class State:
    encoding: str = "one_hot"
    target_transform: str = "none"    # "none" | "log1p"
    scaling: str = "none"             # "none" | "standard"
    outliers: str = "gr_liv_area_rule"  # "none" | "gr_liv_area_rule"
    model: str = "linear"             # "linear"|"ridge"|"elasticnet"|"svr"|"knn"|"rf"|"xgb"
    hyperparams: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Facts:
    n_rows: int
    n_cols: int
    target_skew: float
    missing_rate: float

@dataclass
class Metrics:
    mae: float
    rmse: float
    r2: float
    details: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Reflection:
    hints: Dict[str, Any] = field(default_factory=dict)  # e.g., {"try_log1p": True, "prefer_trees": True}
