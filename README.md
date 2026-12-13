# 📦 Flipkart Customer Service Satisfaction (CSAT) Prediction

Classification capstone: understand what drives customer satisfaction in Flipkart support interactions and **predict which contacts will end with a low CSAT score (1-3)** so they can be prioritised for service recovery.

| | |
|---|---|
| **Data** | 85,907 support interactions, 20 columns (28 Jul - 31 Aug 2023) |
| **Target** | `low_csat` = CSAT score ≤ 3 (17.5 % of rows → imbalance ≈ 4.7 : 1) |
| **Best model** | LightGBM (tuned) · ROC-AUC 0.72 · PR-AUC 0.38 (no-skill 0.175) · recall 0.585 · precision 0.307 · F1 0.40 |
| **Business lift** | Riskiest 10 % of contacts have a 44.8 % dissatisfaction rate (2.6x average); reviewing the top 30 % reaches 55 % of unhappy customers |
| **App** | Streamlit "CSAT Risk Desk": live risk score, what-if levers, insights, model report, Gemini briefing |

## Key findings
* **Response time is the #1 driver:** low-CSAT rate is 11.1 % when answered within 5 min vs 31.9 % after 4 h (Mann-Whitney p < 0.001).
* **Email is worst** (26.5 % vs ~17 %), especially for Cancellation (39 %) and Product Queries (40 %).
* **On-Job-Training agents** handle ~30 % of contacts and have 20.0 % vs 16.5 % low CSAT (z = 12.2).
* High-ticket categories (Furniture, Mobile, Home Appliances) and the top price quartile are the least satisfied.
* Agent performance varies widely (94 agents above 30 %, 110 below 8 %).
* `connected_handling_time` is 99.7 % empty, so the "optimal handling time" question cannot be answered from this data.

![Response time](assets/response_time.png)
![Lift](assets/lift_gain.png)

## Methodology (matches the project architecture)
1. **EDA**: 23 charts following UBM (univariate, bivariate, multivariate) + 3 hypothesis tests.
2. **Clean-up**: structural missingness → flags; impossible negative response times fixed; winsorising + log transform.
3. **Feature engineering**: response time, hour/weekday, days since order, order flags; VIF multicollinearity check (dropped `has_order_details`, VIF 15.9).
4. **Pre-processing**: median imputation, scaling, one-hot (low cardinality) and cross-fitted target encoding (agent / supervisor / manager), all **inside the sklearn Pipeline** to prevent leakage.
5. **Imbalance**: compared none / class weights / SMOTE / under-sampling; used class weights + out-of-fold threshold tuning.
6. **Models**: Logistic Regression, Random Forest, XGBoost, LightGBM; `RandomizedSearchCV` on PR-AUC; model chosen by training-fold CV (not the test set).
7. **Explainability**: permutation importance + SHAP; lift / gain analysis.
8. **Leakage control**: customer remarks and survey date exist only after the survey, so they are used in EDA only.

> Honest note: ROC-AUC ≈ 0.72 is moderate. CSAT also depends on things not in the data (actual resolution, delivery status). The model is a **risk-ranking tool**, and all four algorithms score within 0.02 PR-AUC of each other.

## Repository layout
```
├── Flipkart_CSAT_Prediction.ipynb   # full notebook (EDA -> model -> explainability), executed with outputs
├── app.py                           # Streamlit UI (CSAT Risk Desk)
├── core.py                          # model loading, features, what-if levers (no Streamlit, unit-tested)
├── ai.py                            # defensive Gemini wrapper (key never logged or stored)
├── ui.py                            # CSS, Plotly figures, components
├── model/                           # trained pipeline + metadata (created by the notebook)
├── data/Customer_support_data.csv
├── tests/                           # pytest unit tests
├── .streamlit/config.toml           # theme and server settings
├── .streamlit/secrets.toml.example  # template for the Gemini key (the real file is git-ignored)
├── assets/                          # logo and README figures
├── requirements.txt                 # app dependencies, pinned to the training versions
├── requirements-notebook.txt / requirements-dev.txt
└── VIDEO_SCRIPT.md                  # talking points for the explanation video
```

## The app
Four tabs: **Risk check** (live score, what-would-lower-it levers, next steps), **What drives satisfaction** (editorial charts), **How far to trust it** (plain-English metrics, importance, lift, limits) and **Ask Gemini** (briefing + Q&A on the findings).

```bash
pip install -r requirements.txt
streamlit run app.py          # use: python -m streamlit run app.py   if the command is not found
```

### Gemini key (never commit it)
The key lives only on the server. Visitors never enter or see one.
* **Local:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key. The file is git-ignored.
* **Streamlit Cloud:** *App settings -> Secrets*, then add `GEMINI_API_KEY = "..."`.
* No key configured? The AI tab shows a friendly "switched off" note and the rest of the app works normally.
* Each browser session is limited to 12 AI requests so a public demo cannot drain the quota. If a key is ever exposed, delete it in Google AI Studio and create a new one.

### Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```

## Deploy
Push to GitHub, open [share.streamlit.io](https://share.streamlit.io), choose this repo and `app.py`, add the secret above.

## Author
Built by **Deep Rushil** - [LinkedIn](https://www.linkedin.com/in/deeprushil/) · [GitHub](https://github.com/DeepRushil)

> **Disclaimer.** This is a capstone project built for learning and portfolio purposes. It uses a historical, publicly shared customer-support dataset (28 Jul - 31 Aug 2023) and is **not real, live or current Flipkart data**. The project is independent and not affiliated with, sponsored or endorsed by Flipkart. The Flipkart name and logo are trademarks of their respective owner and are used only for identification. Code released under the MIT licence.
