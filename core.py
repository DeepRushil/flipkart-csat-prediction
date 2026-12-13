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


def project_brief(meta: dict, author: str = "Deep Rushil", linkedin: str = "", github: str = "") -> str:
    """Verified facts about the project, given to the assistant so it can answer questions about the app, data and findings."""
    e, tm = meta["eda"], meta["test_metrics"]
    rt, ch = e["response_time"], e["channel"]
    return f"""PROJECT BRIEF
About: CSAT Risk Desk is a capstone project by {author} (LinkedIn: {linkedin}; GitHub: {github}). It predicts whether a customer-support contact will end with a low satisfaction (CSAT) rating of 1-3 out of 5. Flipkart is one of India's largest e-commerce companies; CSAT is a post-interaction survey score. The data is a historical, publicly shared dataset of {meta['n_rows']:,} contacts from 28 Jul to 31 Aug 2023. It is NOT real, live or current Flipkart data, and the project is not affiliated with Flipkart.
Target: low CSAT = score 1-3 ({meta['overall_low_csat']:.1%} of contacts); scores are polarised (69% are 5s, 13% are 1s, scores 2-3 only 4.5%).
Wait for first reply: low-rating rate {rt['0-5 min']['rate']:.1%} within 5 min, {rt['5-30 min']['rate']:.1%} for 5-30 min, {rt['30-60 min']['rate']:.1%} for 30-60 min, {rt['1-4 h']['rate']:.1%} for 1-4 h, {rt['>4 h']['rate']:.1%} beyond 4 h (10,660 contacts waited over 4 hours). Statistically significant (Mann-Whitney, p<0.001).
Channel: Email {ch['Email']['rate']:.1%} (only 3% of volume), Inbound {ch['Inbound']['rate']:.1%}, Outcall {ch['Outcall']['rate']:.1%}.
Email cancellations: by channel, low-rating rate for Cancellation is 39.1% on email vs 24.7% inbound and 20.2% outcall; Product Queries 40.0% email vs 23.6% inbound and 21.3% outcall; Order Related 29.7% email vs about 21% phone; Returns 25.6% email vs 14.6% inbound. Only Refund Related is equal across channels (about 18-19%). The data shows THAT email is worse but not WHY; plausible reasons (not proven by the data) are slower back-and-forth, no real-time clarification, and harder-to-resolve issues going to email.
Categories: Cancellation 24.1%, Product Queries 23.1%, Order Related 21.4%, Feedback 20.1%, Returns 14.8% (51% of all contacts), Payments 14.7%.
Worst sub-categories (n>=200): Technician Visit 36.0%, Seller Cancelled Order 34.6%, Installation/demo 27.7%; best: Signup Issues 7.2%, Return request 7.3%, Fraudulent User 8.1%.
Products (order contacts): Furniture 34.0%, Mobile 33.4%, Home Appliances 31.7% vs LifeStyle 20.8%. Top price quartile (above Rs 2,700) 34.8% vs about 21% for cheaper quartiles.
Agents: On-Job-Training agents handle 29.7% of contacts and have 20.0% low ratings vs 16.5% for others (z-test p<0.001); 64% of contacts are handled by agents with 90 days or less tenure. Morning shift 18.9% vs Split 12.9%. Agent-level spread is wide (94 agents above 30%, 110 below 8%).
Trend: low-rating rate fell from about 18.5% in early August to about 15% in the last week.
Data gaps: handling time is recorded for only 0.28% of contacts so it was not used; customer remarks were excluded from the model because they are written together with the rating (target leakage).
Model: {meta['model_name']} chosen from Logistic Regression, Random Forest, XGBoost and LightGBM using cross-validated PR-AUC. Test results: recall {tm['Recall']:.0%}, precision {tm['Precision']:.0%}, ROC-AUC {tm['ROC_AUC']:.2f}, PR-AUC {tm['PR_AUC']:.2f} (random would be {meta['overall_low_csat']:.2f}). Flag threshold {meta['threshold']:.0%}. Riskiest 10% of contacts rate low 44.8% of the time (2.6x average); reviewing the top 30% reaches 55% of unhappy customers. Biggest drivers: response time, then issue sub-category and agent.
Limits: moderate predictive power (the data lacks whether the issue was actually resolved), one month of data, scores rank risk rather than guarantee an outcome.
Built with: Python, pandas, scikit-learn, LightGBM, SHAP, Plotly, Streamlit and the Gemini API."""
