# --- house_agent/reflect.py 
from .types import State, Metrics, Reflection

def reflect(state: State, metrics: Metrics) -> Reflection:
    hints = {}
    # Encourage trees when MAE is still high
    if metrics.mae > 14000 and state.model not in ("rf", "xgb"):
        hints["prefer_trees"] = True
    # Encourage scaling for linear-ish families
    if state.model in ("linear","ridge","elasticnet","svr","knn") and state.scaling != "standard":
        hints["need_scaling"] = True
    # Encourage log1p on larger RMSE
    if state.target_transform == "none" and metrics.rmse > 20000:
        hints["try_log1p"] = True
    return Reflection(hints=hints)
