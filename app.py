"""CSAT Risk Desk - Streamlit app for the Flipkart customer-support satisfaction project.

Run locally:   streamlit run app.py
Secrets:       copy .streamlit/secrets.toml.example to .streamlit/secrets.toml (never commit it)
"""
import os

import pandas as pd
import streamlit as st
from PIL import Image

import ai
import core
import ui

# ----- author credit: edit these two lines ---------------------------------------------------------------------------------
AUTHOR = "Deep Rushil"
LINKEDIN_URL = "https://www.linkedin.com/in/deeprushil/"
LOGO = os.path.join(os.path.dirname(__file__), "assets", "flipkart-logo.png")
GITHUB_URL = "https://github.com/DeepRushil/flipkart-csat-prediction"
# ---------------------------------------------------------------------------------------------------------------------------
MAX_AI_CALLS = 12          # per browser session, keeps a public demo from burning the API quota

st.set_page_config(page_title="CSAT Risk Desk", page_icon=Image.open(LOGO), layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

try:
    model, meta = core.load_artifacts()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

OPT, THR, BASE, E = meta["options"], meta["threshold"], meta["overall_low_csat"], meta["eda"]
CATS, MGRS = list(OPT["category_to_sub"]), sorted(meta["hierarchy"])
ss = st.session_state


# ============================================================ scenario state (sidebar)
def _defaults():
    mg = MGRS[0]; sp = sorted(meta["hierarchy"][mg])[0]
    cat = core.pick(CATS, "Returns")
    return dict(ch=core.pick(OPT["channel_name"], "Inbound"), cat=cat, sub=core.pick(OPT["category_to_sub"][cat], "Reverse Pickup Enquiry"),
                rt=5.0, hr=14, dw=2, ho=False, hid=False, pr=OPT["Product_category"][0], price=float(meta["typical_price_median"]), dso=5.0,
                mg=mg, sp=sp, ag=meta["hierarchy"][mg][sp][0], tn=">90", sh=core.pick(OPT["Agent Shift"], "Evening"))


if "ch" not in ss:
    ss.update(_defaults())


def to_inputs(d: dict) -> dict:
    return dict(channel=d["ch"], category=d["cat"], sub=d["sub"], response_min=d["rt"], hour=d["hr"], dow=d["dw"], has_order=d["ho"],
                has_order_id=d["hid"], product=d["pr"], price=d["price"], days_since_order=d["dso"], manager=d["mg"], supervisor=d["sp"],
                agent=d["ag"], tenure=d["tn"], shift=d["sh"])


def steady_agent(d: dict) -> tuple:
    """Among a spread of agents, the one the model scores as lowest-risk for this scenario (used for the 'Routine' demo)."""
    cands = [(m, s, a) for m in MGRS for s in sorted(meta["hierarchy"][m]) for a in meta["hierarchy"][m][s]]
    cands = cands[::max(1, len(cands) // 150)]
    rows = pd.concat([core.build_row({**to_inputs(d), "manager": m, "supervisor": s, "agent": a}, meta) for m, s, a in cands])
    return cands[int(model.predict_proba(rows)[:, 1].argmin())]


def preset(name: str):
    d = _defaults()
    if name == "routine":
        d.update(rt=3.0, sub=core.pick(OPT["category_to_sub"][d["cat"]], "Return request"))
        d["mg"], d["sp"], d["ag"] = steady_agent(d)
    elif name == "email":
        cat = core.pick(CATS, "Order Related")
        d.update(ch="Email", cat=cat, sub=core.pick(OPT["category_to_sub"][cat], "Seller Cancelled Order"), rt=600.0, ho=True, hid=True,
                 pr=core.pick(OPT["Product_category"], "Mobile"), price=3500.0, tn="On Job Training", sh=core.pick(OPT["Agent Shift"], "Morning"))
    elif name == "install":
        cat = core.pick(CATS, "Order Related")
        d.update(cat=cat, sub=core.pick(OPT["category_to_sub"][cat], "Installation/demo"), rt=45.0, ho=True, hid=True,
                 pr=core.pick(OPT["Product_category"], "Furniture"), price=18000.0, tn="On Job Training", sh=core.pick(OPT["Agent Shift"], "Morning"))
    ss.update(d)


# keep dependent selections valid before the widgets are drawn
if ss.sub not in OPT["category_to_sub"][ss.cat]:
    ss.sub = OPT["category_to_sub"][ss.cat][0]
if ss.sp not in meta["hierarchy"][ss.mg]:
    ss.sp = sorted(meta["hierarchy"][ss.mg])[0]
if ss.ag not in meta["hierarchy"][ss.mg][ss.sp]:
    ss.ag = meta["hierarchy"][ss.mg][ss.sp][0]

with st.sidebar:
    st.markdown("### Support contact")
    st.caption("Describe a contact and the risk score updates instantly.")
    b1, b2, b3 = st.columns(3)
    b1.button("Routine", on_click=preset, args=("routine",), width="stretch", help="A fast returns call with a steady agent")
    b2.button("Slow email", on_click=preset, args=("email",), width="stretch", help="A late email about an order the seller cancelled")
    b3.button("Trainee", on_click=preset, args=("install",), width="stretch", help="Trainee on a high-value furniture query")

    ui.eyebrow("The issue", sidebar=True)
    st.selectbox("Channel", OPT["channel_name"], key="ch")
    st.selectbox("Category", CATS, key="cat")
    st.selectbox("Sub-category", OPT["category_to_sub"][ss.cat], key="sub")
    st.number_input("Minutes until first reply", 0.0, 6000.0, step=5.0, key="rt", help="Time between the issue being reported and the first response.")
    c1, c2 = st.columns(2)
    c1.slider("Hour", 0, 23, key="hr")
    c2.selectbox("Day", range(7), format_func=lambda d: core.WEEKDAYS[d][:3], key="dw")

    ui.eyebrow("The order", sidebar=True)
    st.toggle("Linked to a specific order", key="ho")
    st.toggle("Order ID on file", key="hid")
    st.selectbox("Product category", [p for p in OPT["Product_category"] if p != "No order details"], key="pr", disabled=not ss.ho)
    st.number_input("Item price (Rs)", 0.0, 165000.0, step=100.0, key="price", disabled=not ss.ho)
    st.number_input("Days since order", 0.0, 60.0, key="dso", disabled=not ss.ho)

    ui.eyebrow("The agent", sidebar=True)
    st.selectbox("Manager", MGRS, key="mg")
    st.selectbox("Supervisor", sorted(meta["hierarchy"][ss.mg]), key="sp")
    st.selectbox("Agent", meta["hierarchy"][ss.mg][ss.sp], key="ag")
    st.selectbox("Tenure (days)", OPT["Tenure Bucket"], key="tn")
    st.selectbox("Shift", OPT["Agent Shift"], key="sh")

scenario = to_inputs(dict(ch=ss.ch, cat=ss.cat, sub=ss.sub, rt=ss.rt, hr=ss.hr, dw=ss.dw, ho=ss.ho, hid=ss.hid, pr=ss.pr, price=ss.price,
                             dso=ss.dso, mg=ss.mg, sp=ss.sp, ag=ss.ag, tn=ss.tn, sh=ss.sh))
p = core.predict(model, meta, scenario)
bnd = core.band(p, meta)

# ============================================================ header
lc, tc, bc = st.columns([1, 9, 3], vertical_alignment="center")
lc.image(LOGO, width=58)
with tc:
    ui.eyebrow("Flipkart customer support &middot; capstone project")
    st.markdown("<div class='hero-title' style='margin-top:0'>Which support contacts are about to go wrong?</div>", unsafe_allow_html=True)
with bc:
    ui.byline(AUTHOR, LINKEDIN_URL, GITHUB_URL)
st.markdown(f"<div class='hero-sub'>A model trained on {meta['n_rows']:,} past contacts estimates the chance that a customer rates the experience "
            f"1-3 out of 5, so a team can step in while there is still time to fix it. Built on a historical dataset, not live data.</div>", unsafe_allow_html=True)
mismatch = core.version_mismatch(meta)
if mismatch:
    st.warning(mismatch + " Predictions may differ slightly; install the versions in requirements.txt.")

tab_risk, tab_drivers, tab_model, tab_ai = st.tabs(["Risk check", "What drives satisfaction", "How far to trust it", "Ask Gemini"])

# ============================================================ tab 1
with tab_risk:
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        titles = {"high": ("High risk. Worth stepping in.", ui.ORANGE,
                           f"This contact is {p / BASE:.1f}x more likely than an average one to end with a 1-3 rating."),
                  "elevated": ("Above average, below the flag line.", "#C79200",
                               f"Slightly riskier than usual ({p / BASE:.1f}x the average) but not enough to interrupt anyone."),
                  "routine": ("Looks routine.", ui.BLUE, "Risk is at or below the average contact. Standard handling is fine.")}
        t, colour, d = titles[bnd]
        ui.verdict(t, d, colour)
        k1, k2, k3 = st.columns(3)
        with k1:
            ui.card("Chance of a low rating", f"{p:.0%}", f"average contact: {BASE:.1%}")
        with k2:
            ui.card("Against the average", f"{p / BASE:.1f}x", "above 1x means riskier")
        with k3:
            ui.card("Model's call", "Flag" if p >= THR else "No flag", f"flags at {THR:.0%} and above")
        st.plotly_chart(ui.risk_bar(p, BASE, THR), width="stretch", config={"displayModeBar": False})
        st.markdown("<div class='eyebrow'>How similar contacts have gone historically</div>", unsafe_allow_html=True)
        st.markdown("".join(f"<span class='pill'>{lab} &middot; <b>{r:.0%}</b> rated low</span>" for lab, r in core.context_rates(scenario, meta)),
                    unsafe_allow_html=True)
    with right:
        st.markdown("### What would lower the risk")
        lev = core.levers(model, meta, scenario, p)
        lev = [x for x in lev if x["delta"] > 0.005]
        if lev:
            st.caption("The model re-scores this same contact with one thing changed.")
            st.plotly_chart(ui.lever_chart(lev), width="stretch", config={"displayModeBar": False})
        else:
            st.caption("None of the levers we can test (reply time, channel, agent experience) would move this score much.")
        st.markdown("### Suggested next steps")
        for tip in core.next_steps(scenario, p, meta):
            st.markdown(f"<div class='step'>{tip}</div>", unsafe_allow_html=True)

# ============================================================ tab 2
with tab_drivers:
    rt = E["response_time"]
    st.markdown("### Speed matters more than anything else we can measure")
    st.caption(f"Customers answered within 5 minutes rated low {rt['0-5 min']['rate']:.0%} of the time. After four hours it was "
               f"{rt['>4 h']['rate']:.0%}. Orange bars are worse than the overall {BASE:.1%}; the dotted line marks that average.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Wait for the first reply**")
        st.plotly_chart(ui.rate_bars(rt, BASE, order=["0-5 min", "5-30 min", "30-60 min", "1-4 h", ">4 h"]), width="stretch", config={"displayModeBar": False})
        st.markdown("**Agent tenure**")
        st.plotly_chart(ui.rate_bars(E["tenure"], BASE, order=OPT["Tenure Bucket"]), width="stretch", config={"displayModeBar": False})
        st.markdown("**Shift**")
        st.plotly_chart(ui.rate_bars(E["shift"], BASE, min_n=1000), width="stretch", config={"displayModeBar": False})
    with b:
        st.markdown("**Channel**")
        st.plotly_chart(ui.rate_bars(E["channel"], BASE), width="stretch", config={"displayModeBar": False})
        st.markdown("**Issue category**")
        st.plotly_chart(ui.rate_bars(E["category"], BASE), width="stretch", config={"displayModeBar": False})
        st.markdown("**Product (contacts tied to an order)**")
        st.plotly_chart(ui.rate_bars({k: v for k, v in E["product"].items() if k != "No order details"}, BASE), width="stretch", config={"displayModeBar": False})
    st.info("Email, cancellations, product queries, trainees and high-ticket products are the weak spots. Returns, the largest queue "
            "(51% of contacts), is one of the healthiest. Statistical tests and all 23 charts are in the notebook.")

# ============================================================ tab 3
with tab_model:
    tm = meta["test_metrics"]
    st.markdown("### What the model gets right, and what it doesn't")
    st.caption("All numbers are from 17,000+ contacts the model never saw while training.")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        ui.card("Unhappy customers caught", f"{tm['Recall']:.0%}", "of those who ended up rating 1-3")
    with m2:
        ui.card("Flags that were right", f"{tm['Precision']:.0%}", f"vs {BASE:.0%} if flagged at random")
    with m3:
        ui.card("Ranking quality (ROC-AUC)", f"{tm['ROC_AUC']:.2f}", "0.5 is a coin flip, 1.0 is perfect")
    with m4:
        ui.card("Precision-recall (PR-AUC)", f"{tm['PR_AUC']:.2f}", f"a random model scores {BASE:.2f}")
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**What pushes the score**")
        st.caption("How much accuracy drops when each input is scrambled.")
        st.plotly_chart(ui.importance_bars(meta["importance"]), width="stretch", config={"displayModeBar": False})
    with b:
        dec = meta["lift_deciles"]
        st.markdown("**Is the ranking useful?**")
        st.caption(f"Contacts sorted by risk score, then split in ten groups. The riskiest tenth really did rate low {dec[0]['rate']:.0%} of the time; "
                   f"reviewing the top three tenths reaches {dec[2]['cum_capture']:.0%} of all unhappy customers.")
        st.plotly_chart(ui.lift_bars(dec, BASE), width="stretch", config={"displayModeBar": False})
    st.markdown("**Four algorithms, one story**")
    cmp_df = pd.DataFrame(meta["all_models"]).T[["Recall", "Precision", "F1", "ROC_AUC", "PR_AUC"]].astype(float).round(3)
    cmp_df.index = [i.replace(" (tuned)", "") for i in cmp_df.index]
    st.dataframe(cmp_df, width="stretch")
    st.markdown("**Limits worth knowing**")
    st.markdown("- The model sees who, what and how fast. It does not see whether the problem was actually solved, which is probably why accuracy tops out around this level.\n"
                "- Only one month of data, so seasonality is unknown.\n"
                "- Free-text customer remarks were deliberately left out: they are written together with the rating, so using them would be cheating.\n"
                "- Treat the score as a way to prioritise attention, not as a verdict on any customer or agent.")

# ============================================================ tab 4
with tab_ai:
    st.markdown("### Get a plain-English briefing")
    key, _ = ai.resolve_key(st.secrets)
    model_name = ai.resolve_model(st.secrets)
    ss.setdefault("ai_calls", 0)
    ss.setdefault("chat", [])

    def facts() -> str:
        lev_txt = "; ".join(f"{x['label']} would cut risk by {x['delta'] * 100:.0f} points" for x in core.levers(model, meta, scenario, p)) or "none tested"
        return (f"Contact: {scenario['channel']} channel, category {scenario['category']} / {scenario['sub']}, first reply after {scenario['response_min']:.0f} minutes, "
                f"agent tenure {scenario['tenure']}, shift {scenario['shift']}"
                + (f", order of Rs {scenario['price']:.0f} in {scenario['product']}" if scenario["has_order"] else ", not tied to an order")
                + f". Predicted chance of a 1-3 rating: {p:.0%} (average contact {BASE:.1%}, flag line {THR:.0%}). Levers: {lev_txt}. "
                f"Historical low-rating rates: " + "; ".join(f"{a} {r:.0%}" for a, r in core.context_rates(scenario, meta)) + ". "
                f"Waiting 4+ hours: {rt['>4 h']['rate']:.0%} low vs {rt['0-5 min']['rate']:.0%} within 5 minutes.")

    def ask(prompt: str):
        if ss.ai_calls >= MAX_AI_CALLS:
            return None, f"This session has used its {MAX_AI_CALLS} AI requests. Reload the page to start a new one."
        ss.ai_calls += 1
        with st.spinner("Thinking..."):
            return ai.generate(prompt, key, model_name)

    if not key:
        st.info("The AI briefing is switched off in this deployment. Everything else works without it.")
    else:
        st.caption("Uses the contact currently set in the sidebar. Answers are generated by Gemini from the project's own numbers and can contain mistakes.")
        if st.button("Brief me on this contact"):
            text, err = ask(f"Facts: {facts()}\n\nWrite a short briefing for the supervisor: one sentence on how worried to be and why, "
                            "three concrete actions in priority order, and a three-sentence message the agent could send the customer. No invented numbers.")
            st.error(err) if err else st.markdown(text)

        st.markdown("<div class='eyebrow'>Or ask about the findings</div>", unsafe_allow_html=True)
        for role, msg in ss.chat:
            with st.chat_message(role):
                st.markdown(msg)
        q = st.chat_input("e.g. Why are email cancellations so much worse?")
        if q:
            ss.chat.append(("user", q))
            recent = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {m}" for r, m in ss.chat[-7:-1])
            text, err = ask(f"{core.project_brief(meta, AUTHOR, LINKEDIN_URL, GITHUB_URL)}\n\nCONTACT CURRENTLY SELECTED IN THE SIDEBAR: {facts()}\n\n"
                            f"{'RECENT CONVERSATION:' + chr(10) + recent + chr(10) + chr(10) if recent else ''}USER QUESTION: {q}")
            ss.chat.append(("assistant", err or text))
            st.rerun()

ui.footer(AUTHOR, LINKEDIN_URL, GITHUB_URL)
