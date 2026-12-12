# Video script (target 18-20 min; must be 15-25 min)

Speak in your own words, keep the notebook on screen, and scroll as you talk. Rubric weight: content 20 + fluency 5, so rehearse once.

| Time | Section | What to say / show |
|---|---|---|
| 0:00-1:30 | **Intro & problem** | Who you are; Flipkart support generates thousands of CSAT surveys; goal = understand drivers + predict low-CSAT contacts early. Show *Project Summary* and *Problem Statement*. |
| 1:30-3:00 | **Data understanding** | 85,907 rows × 20 cols, no duplicates. Show missing-value chart: order columns missing *together* (structural), handling time 99.7 % empty. Mention the negative response times. |
| 3:00-4:30 | **Target & framing** | CSAT is J-shaped (69 % are 5s, scores 2-3 only 4.5 %). Why binary (1-3 vs 4-5), 82.5/17.5 imbalance, why accuracy is misleading. |
| 4:30-5:30 | **Cleaning** | Show `wrangle()`: timestamp parsing, response-time fix, winsorise + log, flags. Explain *why flags instead of imputing* for structural missingness. |
| 5:30-11:30 | **EDA (pick the 8-10 best of 23 charts)** | Chart 9 (response time dose-response) · 7 & 20 (email, esp. cancellation) · 8 & 16 (categories / sub-categories) · 10 & 21 (tenure × shift) · 12-13 (product, price) · 17 (sentiment, and *why remarks are excluded: leakage*) · 18 (trend) · 23 (agent variability). For each: why this chart → insight → business impact. |
| 11:30-12:30 | **Hypothesis tests** | Mann-Whitney (response time), chi-square (channel, with Cramér's V 0.045 = small effect), two-proportion z-test (trainees). |
| 12:30-14:00 | **Feature engineering** | Correlation heatmap, VIF (dropped `has_order_details`), one-hot vs target encoding, everything inside the Pipeline (no leakage), 80/20 stratified split. |
| 14:00-15:00 | **Imbalance** | Show the 4-strategy table: recall 0.075 → 0.63 with any fix, AUC unchanged; chose class weights + threshold tuning. |
| 15:00-17:30 | **Models** | LR, RF, XGB, LightGBM; RandomizedSearchCV on PR-AUC. Highlight RF: recall 6 % → 59 % after tuning. Comparison chart. Why PR-AUC/recall/F1 not accuracy. |
| 17:30-19:00 | **Final model & explainability** | LightGBM chosen on CV PR-AUC; confusion matrix; **lift chart** (top 10 % = 44.8 % unhappy, 2.6x); permutation importance and SHAP: response time ≫ sub-category ≈ agent. Be honest: AUC 0.72 = moderate, a prioritisation tool. |
| 19:00-20:30 | **Streamlit demo** | Predict a slow email cancellation (≈61 %) vs the same answered in 3 min (≈29 %); show Insights and Model tabs; mention the Gemini action-plan tab. |
| 20:30-21:30 | **Conclusion & recommendations** | 5-min SLA + escalation, move cancellations off email, trainee buddy system, priority routing for high-value orders, risk score for recovery calls, record handling time. Limitations: one month of data, noisy remarks. |

**Tips:** state the numbers out loud; explain *why* before *what*; mention one thing that did *not* work (handling time unusable, scores 2-3 too rare, AUC only moderate) - it shows judgement; finish with a clear recommendation. Check the length is **between 15 and 25 minutes**.

## Submission checklist
- [ ] Colab notebook runs top to bottom (Runtime → Run all) and the share link is set to **Anyone with the link: Viewer**
- [ ] GitHub URL pasted in the notebook header (and in the Project Summary section)
- [ ] Notebook + `app.py` + `model/` + `requirements.txt` + data pushed to GitHub, with commits at regular intervals
- [ ] Streamlit app deployed and its URL added to the README
- [ ] Video 15-25 min uploaded (Drive/YouTube unlisted) with link access enabled
