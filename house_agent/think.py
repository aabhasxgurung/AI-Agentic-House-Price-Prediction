# --- house_agent/think.py
from typing import List, Optional
from .types import State, Facts, Reflection

def neighbors(state: State, facts: Facts, refl: Optional[Reflection] = None) -> List[State]:
    out: List[State] = []

    # Toggle target transform both ways to keep diversity
    out.append(State(**{**state.__dict__, "target_transform": "log1p" if state.target_transform=="none" else "none"}))

    # Always consider scaling vs none
    out.append(State(**{**state.__dict__, "scaling": "standard" if state.scaling=="none" else "none"}))

    # Try stronger model families every round
    for mdl in ("ridge", "rf", "xgb"):
        if state.model != mdl:
            out.append(State(**{**state.__dict__, "model": mdl}))

    # Outlier rule toggle
    out.append(State(**{**state.__dict__, "outliers": "none" if state.outliers=="gr_liv_area_rule" else "gr_liv_area_rule"}))

    # Small, safe HP nudges where it matters
    if state.model == "rf":
        for ne in (300, 600):
            out.append(State(**{**state.__dict__, "hyperparams": {**state.hyperparams, "n_estimators": ne}}))
        for md in (10, 20):
            out.append(State(**{**state.__dict__, "hyperparams": {**state.hyperparams, "max_depth": md}}))
    if state.model == "xgb":
        for md in (3, 5):
            out.append(State(**{**state.__dict__, "hyperparams": {**state.hyperparams, "max_depth": md}}))
        for lr in (0.1, 0.05):
            out.append(State(**{**state.__dict__, "hyperparams": {**state.hyperparams, "learning_rate": lr}}))

    return out

def initial_state(facts: Facts) -> State:
    return State(
        encoding="one_hot",
        target_transform="none",
        scaling="none",
        outliers="gr_liv_area_rule",
        model="linear",
        hyperparams={}
    )
