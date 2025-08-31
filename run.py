# --- run.py (REPLACE) ---
import json, os
from house_agent.sense import load_data, sense
from house_agent.think import initial_state, neighbors
from house_agent.act import evaluate_state
from house_agent.reflect import reflect
from house_agent.types import State

def score_key(m):  # lower MAE is better
    return m.mae

def state_signature(s: State):
    hp = tuple(sorted((k, str(v)) for k, v in (s.hyperparams or {}).items()))
    return (s.encoding, s.target_transform, s.scaling, s.outliers, s.model, hp)

def as_dict_state(s: State):
    d = dict(s.__dict__)
    d["hyperparams"] = dict(d.get("hyperparams", {}))
    return d

def main(iterations=4, beam=10):
    df = load_data("data/AmesHousing.csv")
    facts = sense(df)

    frontier = [initial_state(facts)]
    best = None

    for it in range(iterations):
        scored = []
        for s in frontier:
            m = evaluate_state(df, s)
            scored.append((s, m))
            if best is None or score_key(m) < score_key(best[1]):
                best = (s, m)

        # Print top-3 of this iteration (nice for your demo)
        top = sorted(scored, key=lambda x: x[1].mae)[:3]
        print(f"\niter {it+1} top candidates:")
        for i, (s, m) in enumerate(top, 1):
            print(f"  {i}) MAE={m.mae:.0f}  model={s.model}  log1p={s.target_transform}  scaling={s.scaling}  outliers={s.outliers}")

        # Expand
        new_states = []
        for s, m in scored:
            refl = reflect(s, m)
            new_states += neighbors(s, facts, refl)

        # Dedupe + cap
        seen = set()
        dedup = []
        for ns in new_states:
            key = state_signature(ns)
            if key not in seen:
                seen.add(key)
                dedup.append(ns)
        frontier = dedup[:beam]

        print(f"iter {it+1}: BEST so far  MAE={best[1].mae:.0f}  model={best[0].model}  log1p={best[0].target_transform}  scaling={best[0].scaling}")

    # Save BEST
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/best.json", "w") as f:
        json.dump({
            "state": as_dict_state(best[0]),
            "metrics": best[1].__dict__
        }, f, indent=2)

    print("\nBEST:")
    print(best[0])
    print(best[1])
    print("Saved to artifacts/best.json")

if __name__ == "__main__":
    main()
