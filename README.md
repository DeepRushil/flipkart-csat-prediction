<div align="center">

<img src="assets/flipkart-logo.png" alt="Flipkart" width="96">

# Flipkart Customer Satisfaction Predictor

**Predicting which customer-support contacts will end with an unhappy customer, and what to do about it.**

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://flipkart-csat-gemini.streamlit.app/)
[![Notebook](https://img.shields.io/badge/Notebook-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1JZNCXqXWbDSvu-1eiTu1poGH_udQLRKg?usp=sharing)
[![GenAI](https://img.shields.io/badge/GenAI-Google%20Gemini-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/gemini-api/docs)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-LightGBM-2874F0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Open the live app**](https://flipkart-csat-gemini.streamlit.app/) · [**Read the notebook**](https://colab.research.google.com/drive/1JZNCXqXWbDSvu-1eiTu1poGH_udQLRKg?usp=sharing)

</div>

---

## Overview

After a support interaction, Flipkart asks the customer to rate it from 1 to 5 (the **CSAT score**). The rating only arrives *after* the experience has already gone well or badly. This project looks for the patterns behind low ratings and builds a model that estimates, for each support contact, **how likely the customer is to rate it 1-3**, so a team can step in while there is still time to fix it.

The work has four parts:

1. **Exploratory analysis** of 85,907 support contacts: what separates happy customers from unhappy ones.
2. **A classification model** (LightGBM) that scores the risk of a low rating, built without data leakage and evaluated with imbalance in mind.
3. **Azure ML tracking and registry** for the final model, so results are versioned and reproducible.
4. **An interactive web app** where you describe a contact, get its risk score, see what would lower it, and ask an AI assistant questions about the findings.

| | |
|---|---|
| **Data** | 85,907 support interactions, 20 columns, 28 Jul - 31 Aug 2023 |
| **Target** | Low CSAT = rating of 1-3 (17.5% of contacts; satisfied outnumber unhappy about 4.7 to 1) |
| **Final model** | LightGBM, tuned with randomized search |
| **Test performance** | ROC-AUC 0.72 · PR-AUC 0.38 (random guessing: 0.18) · recall 0.59 · precision 0.31 |
| **Business value** | The riskiest 10% of contacts are unhappy 44.8% of the time (2.6x the average); reviewing the top 30% reaches 55% of all unhappy customers |

---

## Key findings

**1. Speed is the biggest lever.** The longer a customer waits for the first reply, the more likely they are to leave unhappy.

| First reply within | 5 min | 5-30 min | 30-60 min | 1-4 h | over 4 h |
|---|---|---|---|---|---|
| **Rated 1-3** | 11.1% | 18.8% | 25.0% | 25.7% | **31.9%** |

**2. Email is the weakest channel**, especially for cancellations and product questions (39-40% rated low on email versus 20-25% on the phone).

**3. Trainees carry the highest dissatisfaction.** Agents on job training handle about 30% of all contacts and are rated low 20.0% of the time versus 16.5% for everyone else.

**4. Some products and issues are much riskier.** Furniture (34%), mobiles (33%) and home appliances (32%) rate lowest. Technician visits (36%) and seller-cancelled orders (35%) are the worst sub-categories, while returns, the largest queue at 51% of contacts, is one of the healthiest.

**5. Agent performance varies widely.** Among agents with at least 30 contacts, 94 are rated low more than 30% of the time and 110 less than 8%, so coaching the outliers has real upside.

**6. Handling time could not be analysed.** It was recorded for only 0.3% of contacts, which is itself a recommendation: start capturing it.

<p align="center">
  <img src="assets/response_time.png" alt="Low-CSAT rate by response time" width="48%">
  <img src="assets/feature_importance.png" alt="What drives the model's predictions" width="48%">
</p>

---

## The model

### Approach

| Stage | What was done |
|---|---|
| **Framing** | Low CSAT (1-3) versus satisfied (4-5). Scores 2 and 3 are only 4.5% of the data, so predicting all five scores would not be meaningful. |
| **Cleaning** | Parsed two timestamp formats, fixed 3,128 impossible negative response times, capped extreme values, and applied log transforms to skewed columns. |
| **Missing data** | Order-related columns are empty together because many contacts are not about an order, so they became indicator flags rather than guessed values. A column that was 99.7% empty was dropped. |
| **Features** | Response time, hour and weekday, days since order, order flags, channel, category, sub-category, product, agent tenure and shift. Agent, supervisor and manager were encoded with cross-fitted target encoding. |
| **No data leakage** | Customer remarks and the survey date only exist after the customer has rated, so they were used for analysis only. All preprocessing sits inside the model pipeline so validation data never influences training. |
| **Imbalance** | Class weights were compared against SMOTE and under-sampling. All three fixed the problem (recall jumped from 7% to about 63%); class weights were chosen as the simplest. The decision threshold was tuned on out-of-fold predictions. |
| **Models** | Logistic Regression, Random Forest, XGBoost and LightGBM, each tuned with 3-fold randomized search on PR-AUC. |
| **Selection** | The final model was chosen on cross-validated training performance, not on the test set. |
| **Explainability** | Permutation importance and SHAP values. |

### Results on the held-out test set

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.317 | 0.545 | 0.401 | 0.714 | 0.361 |
| Random Forest | 0.306 | 0.591 | 0.403 | 0.715 | 0.368 |
| XGBoost | 0.319 | 0.554 | 0.405 | 0.720 | 0.377 |
| **LightGBM (final)** | 0.307 | 0.585 | 0.402 | **0.720** | **0.379** |

Accuracy is deliberately not used: a model that always predicts "satisfied" would already be 82.5% accurate while catching no unhappy customers. Instead the focus is on **recall** (how many unhappy customers are caught), **precision** (how many flags are right) and **PR-AUC** (ranking quality for the minority class).

<p align="center">
  <img src="assets/lift_gain.png" alt="Lift and cumulative gain" width="85%">
</p>

> **A note on expectations.** A ROC-AUC of 0.72 is moderate. Satisfaction also depends on things the data does not contain, such as whether the problem was actually resolved. The score is best used to **prioritise attention**, not to judge any single customer. All four algorithms scored within 0.02 PR-AUC of each other, so the features matter far more than the choice of model.

---

## The app

**[flipkart-csat-gemini.streamlit.app](https://flipkart-csat-gemini.streamlit.app/)**

| Tab | What it does |
|---|---|
| **Risk check** | Describe a support contact in the sidebar and see its risk score update instantly, how it compares with an average contact, what historical groups like it have experienced, and what would lower the risk (for example, replying within 5 minutes or moving an email case to a phone call). Three preset scenarios let you try it quickly. |
| **What drives satisfaction** | Charts showing the low-rating rate by response time, channel, category, product, tenure and shift. |
| **How far to trust it** | Plain-English metrics, feature importance, the lift chart and the model's limitations. |
| **Ask Gemini** | An AI assistant (Google Gemini) that writes a short briefing for the selected contact and answers questions about the project, the data and the findings. |

---

## Azure Machine Learning

The final model is tracked and registered in **Azure Machine Learning** (workspace in the East Asia region), so every result is reproducible and versioned.

| Azure ML feature | What was done |
|---|---|
| **Data asset** | The dataset is registered as `flipkart-csat-data`, a versioned asset in the workspace. |
| **Experiment tracking (MLflow)** | All four tuned models (Logistic Regression, Random Forest, XGBoost, LightGBM) are logged as runs in the `flipkart-csat-classification` experiment, with their hyperparameters, decision threshold and test metrics, so they can be compared side by side. |
| **Model registry** | The final LightGBM pipeline is registered as `flipkart-csat-lightgbm`, with an input example and signature, and configured to return the probability of a low rating. |

The notebook (section 9) connects to the workspace from Azure ML Studio or from any machine through a device-code sign-in. Outside Azure the section skips itself, so the notebook still runs end to end anywhere.

**Next step:** deploy the registered model as an Azure ML managed online endpoint and have the Streamlit app call it as an API. The code for this is already in the notebook (switched off by default so it does not incur cost).

---

## Tech stack

**Analysis and modelling:** Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, imbalanced-learn, SHAP, SciPy, Matplotlib, Seaborn
**App:** Streamlit, Plotly, Google Gemini API
**Cloud and MLOps:** Azure Machine Learning (workspace, data assets, MLflow experiment tracking, model registry)
**Workflow:** Google Colab, Git and GitHub, Streamlit Community Cloud, pytest

---

## Repository structure

```
flipkart-csat-prediction/
├── Flipkart_CSAT_Prediction.ipynb   # Full analysis: EDA, hypothesis tests, modelling, explainability
├── app.py                           # Streamlit app (interface and layout)
├── core.py                          # Model loading, feature building and what-if logic
├── ai.py                            # Gemini integration
├── ui.py                            # Styling and charts
├── model/
│   ├── csat_model.joblib            # Trained LightGBM pipeline
│   └── model_meta.json              # Threshold, options, metrics and dashboard data
├── data/
│   └── Customer_support_data.csv    # Dataset
├── tests/                           # Unit tests
├── assets/                          # Logo and figures
├── .streamlit/config.toml           # App theme
├── requirements.txt                 # App dependencies
├── requirements-notebook.txt        # Notebook dependencies
├── requirements-dev.txt             # Test dependencies
└── LICENSE
```

---

## Run it yourself

**The notebook.** Open it in [Google Colab](https://colab.research.google.com/drive/1JZNCXqXWbDSvu-1eiTu1poGH_udQLRKg?usp=sharing), upload `Customer_support_data.csv` when prompted and choose *Runtime, Run all*. It takes a few minutes and regenerates the model files.

**The app locally.**

```bash
git clone https://github.com/DeepRushil/flipkart-csat-prediction.git
cd flipkart-csat-prediction
pip install -r requirements.txt
python -m streamlit run app.py
```

**The tests.**

```bash
pip install -r requirements-dev.txt
pytest -q
```

---

## Limitations and next steps

- The data covers a single month, so seasonality and long-term trends are unknown.
- The model cannot see whether an issue was actually resolved or what happened with delivery, which limits how accurate any model can be here.
- Customer remarks were excluded to avoid leakage. A separate text-based model could flag unhappy customers from their messages once a rating is not yet available.
- With more months of data, the next step would be a time-based validation and probability calibration.

---

## Author

**Deep Rushil**

[LinkedIn](https://www.linkedin.com/in/deeprushil/) · [GitHub](https://github.com/DeepRushil)

---

> **Disclaimer.** This is a capstone project built for learning and portfolio purposes. It uses a historical, publicly shared customer-support dataset (28 Jul - 31 Aug 2023) and is **not real, live or current Flipkart data**; the predictions describe that dataset only. The project is independent and is not affiliated with, sponsored or endorsed by Flipkart. The Flipkart name and logo are trademarks of their respective owner and are used only for identification.

Released under the [MIT License](LICENSE).
