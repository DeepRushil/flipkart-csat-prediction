"""Model loading, feature building and scenario logic (no Streamlit imports, so it is unit-testable)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ART = Path(__file__).parent / "model"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@lru_cache(maxsize=1)
def load_artifacts():
    """Return (pipeline, metadata). Raises FileNotFoundError / ValueError with a readable message."""
    try:
        meta = json.loads((ART / "model_meta.json").read_text())
        model = joblib.load(ART / "csat_model.joblib")
    except FileNotFoundError as exc:
        raise FileNotFoundError("Model files are missing. Run the notebook to create model/csat_model.joblib "
                                "and model/model_meta.json.") from exc
    except Exception as exc:
        raise ValueError(f"Model files could not be read ({exc}). Install the versions in requirements.txt.") from exc
    return model, meta


def version_mismatch(meta: dict) -> str | None:
    if meta.get("sklearn_version") != sklearn.__version__:
        return f"Trained with scikit-learn {meta['sklearn_version']}, running {sklearn.__version__}."
    return None


def build_row(i: dict, meta: dict) -> pd.DataFrame:
    """Turn the user's inputs into the engineered feature row the pipeline was trained on."""
    rt = min(float(i["response_min"]), meta["rt_cap_min"])           # same winsorising as training
    price = min(float(i["price"]), meta["price_cap"]) if i["has_order"] else 0.0
    row = {"log_response_time": np.log1p(rt), "log_item_price": np.log1p(price),
           "days_since_order": float(i["days_since_order"]) if i["has_order"] else np.nan,
           "report_hour": int(i["hour"]), "report_dow": int(i["dow"]), "rt_invalid": 0,
           "has_order_id": int(bool(i["has_order_id"])), "channel_name": i["channel"], "category": i["category"],
           "Sub-category": i["sub"], "Product_category": i["product"] if i["has_order"] else "No order details",
           "Tenure Bucket": i["tenure"], "Agent Shift": i["shift"], "Agent_name": i["agent"],
           "Supervisor": i["supervisor"], "Manager": i["manager"]}
    return pd.DataFrame([row])[meta["features"]]


def predict(model, meta: dict, i: dict) -> float:
    return float(model.predict_proba(build_row(i, meta))[0, 1])


def levers(model, meta: dict, i: dict, p: float) -> list[dict]:
    """Counterfactuals: how much would the risk fall if one controllable factor were different?"""
    options = []
    if i["response_min"] > 5:
        options.append(("Reply within 5 minutes", {"response_min": 5.0}))
    if i["channel"] == "Email":
        options.append(("Handle it by phone instead of email", {"channel": "Inbound"}))
    if i["tenure"] != ">90":
        options.append(("Give it to an agent with 90+ days of tenure", {"tenure": ">90"}))
    out = []
    for label, change in options:
        new_p = predict(model, meta, {**i, **change})
        out.append({"label": label, "new_p": new_p, "delta": p - new_p})
    return sorted(out, key=lambda d: -d["delta"])


def next_steps(i: dict, p: float, meta: dict) -> list[str]:
    """Plain-language actions that mirror the findings in the analysis."""
    e = meta["eda"]
    tips = []
    if i["response_min"] > 240:
        tips.append(f"This customer waited more than four hours. Customers in that group rated low {e['response_time']['>4 h']['rate']:.0%} of the time. "
                    "Reach out proactively and acknowledge the delay.")
    elif i["response_min"] > 30:
        tips.append("The first reply took over 30 minutes. Dissatisfaction climbs steeply once the wait passes five minutes.")
    if i["channel"] == "Email" and i["category"] in ("Cancellation", "Product Queries", "Order Related"):
        tips.append("Email plus this issue type is a weak spot (roughly 30-40% low ratings). A call-back usually beats another email.")
    if i["tenure"] == "On Job Training":
        tips.append("A trainee is handling this. A quick supervisor check or a buddy on the call is cheap insurance.")
    if i["has_order"] and i["price"] >= 2700:
        tips.append("High-value order: the top price quartile has the highest dissatisfaction (about 35%). Worth a follow-up after resolution.")
    if i["has_order"] and i["product"] in ("Furniture", "Mobile", "Home Appliences"):
        tips.append("Furniture, mobiles and appliances have the roughest ratings (32-34%). Confirm delivery or installation status before closing.")
    if not tips:
        tips.append("Nothing unusual here. Standard handling is fine." if p < meta["threshold"]
                    else "No single obvious cause. The score comes from a combination of smaller factors, so review the case notes.")
    return tips


def context_rates(i: dict, meta: dict) -> list[tuple[str, float]]:
    """Historical low-rating rates for the groups this contact belongs to."""
    e = meta["eda"]
    out = []
    for label, group, key in [("Channel", "channel", i["channel"]), ("Issue type", "category", i["category"]),
                              ("Agent tenure", "tenure", i["tenure"]), ("Shift", "shift", i["shift"])]:
        entry = e[group].get(key)
        if entry:
            out.append((f"{label}: {key}", entry["rate"]))
    return out


def band(p: float, meta: dict) -> str:
    if p >= meta["threshold"]:
        return "high"
    return "elevated" if p >= meta["overall_low_csat"] else "routine"


def pick(options, *preferred):
    for p in preferred:
        if p in options:
            return p
    return options[0]
