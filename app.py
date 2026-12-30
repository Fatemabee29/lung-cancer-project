import os, subprocess, sys
import joblib, pandas as pd, streamlit as st, plotly.express as px
from scipy.stats import chi2_contingency
from analysis import load

st.set_page_config(page_title="LungCheck", page_icon="🫁", layout="wide")
if not os.path.exists("outputs/model.joblib"):
    with st.spinner("Training the model for the first time..."):
        subprocess.run([sys.executable, "analysis.py"], check=True)

M = joblib.load("outputs/model.joblib")
data, raw = load(), pd.read_csv("survey_lung_cancer.csv")
feats = M["features"]
nice = lambda f: f.replace("_", " ").capitalize()
def score(X): return M["model"].predict_proba(X[feats])[:, 1]
def chart(fig):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, config={"displayModeBar": False})

PAGES = ["1. Overview", "2. Clean the data", "3. Explore", "4. Test the links",
         "5. Compare models", "6. Health survey", "7. Dashboard"]
st.session_state.setdefault("page", PAGES[0])
def go(i): st.session_state.page = PAGES[i]

st.sidebar.title("Project steps")
page = st.sidebar.radio("Go to", PAGES, key="page")
i = PAGES.index(page)
st.sidebar.progress((i + 1) / len(PAGES), f"Step {i+1} of {len(PAGES)}")
st.title(page[3:])

if i == 0:
    with st.container(border=True):
        st.header("🫁 LungCheck")
        st.write("Answer a short survey and see how a machine learning model scores it.")
        st.button("Start survey", type="primary", on_click=go, args=(5,), width="stretch")
        st.button("See model insights", on_click=go, args=(4,), width="stretch")
    st.warning("**Educational project.** This is not a medical diagnosis. The score comes from "
               "a small, imbalanced dataset and is not your real chance of having lung cancer.")
    a, b, c = st.columns(3)
    a.metric("Unique records", len(data), border=True)
    b.metric("Cancer cases", f"{data.LUNG_CANCER.mean():.0%}", border=True)
    c.metric("Model inputs", len(feats), border=True)
elif i == 1:
    a, b, c = st.columns(3)
    a.metric("Before", len(raw)); b.metric("Duplicates removed", int(raw.duplicated().sum()))
    c.metric("After", len(data))
    st.write(f"Missing values: {raw.isna().sum().sum()}. Text values are changed to 0 and 1.")
    st.subheader("Raw"); st.dataframe(raw.head(10))
    st.subheader("Cleaned"); st.dataframe(data.head(10))
elif i == 2:
    f = st.selectbox("Pick a factor", [x for x in feats if x != "AGE"], format_func=nice)
    g = data.groupby(f).LUNG_CANCER.mean().mul(100).round(1).reset_index()
    g[f] = g[f].map({0: "Female", 1: "Male"} if f == "GENDER" else {0: "No", 1: "Yes"})
    left, right = st.columns(2)
    with left:
        chart(px.bar(g, x=f, y="LUNG_CANCER", text="LUNG_CANCER", range_y=[0, 110],
              labels={"LUNG_CANCER": "Cancer cases (%)", f: nice(f)}, title="Cancer rate by answer"))
    with right:
        chart(px.histogram(data, x="AGE", color=data.LUNG_CANCER.map({0: "No", 1: "Yes"}),
              labels={"color": "Cancer"}, title="Age distribution"))
    with st.expander("Correlation heatmap (turn phone sideways)"):
        chart(px.imshow(data.corr().round(2), color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, height=500))
elif i == 3:
    alpha = st.select_slider("Significance level", [0.01, 0.05, 0.10], value=0.05)
    cats = [f for f in feats if f != "AGE"]
    p = pd.DataFrame({"Factor": [nice(f) for f in cats],
        "p": [chi2_contingency(pd.crosstab(data[f], data.LUNG_CANCER))[1] for f in cats]}).sort_values("p")
    p["Result"] = p.p.map(lambda v: "Linked" if v < alpha else "No clear link")
    st.write(f"Chi-square test: {(p.p < alpha).sum()} factors show a link at this level.")
    p["p-value"] = p.p.map(lambda v: "< 0.0001" if v < 0.0001 else f"{v:.4f}")
    st.dataframe(p[["Factor", "p-value", "Result"]], hide_index=True)
    st.caption("A link in this survey does not prove cause. No clear link does not mean safe.")
elif i == 4:
    res = pd.read_csv("outputs/model_comparison.csv")
    m = st.selectbox("Compare by", list(res.columns[1:]))
    chart(px.bar(res.sort_values(m), x=m, y="Model", orientation="h", text=m))
    st.dataframe(res, hide_index=True)
    st.success(f"Chosen by cross-validation: {M['name']}")
    if os.path.exists("outputs/confusion_matrix.png"):
        st.subheader("Confusion matrix")
        st.image("outputs/confusion_matrix.png", width=450)
        st.caption("0 = no cancer, 1 = cancer")
elif i == 5:
    st.write("Answer all the questions, then click **See my result**.")
    questions = {
        "SMOKING": "Do you smoke?",
        "YELLOW_FINGERS": "Do you have yellow fingers?",
        "ANXIETY": "Do you often feel anxious?",
        "PEER_PRESSURE": "Do you feel peer pressure?",
        "CHRONIC_DISEASE": "Do you have a long-term disease?",
        "FATIGUE": "Do you often feel tired?",
        "ALLERGY": "Do you have any allergy?",
        "WHEEZING": "Do you wheeze (a whistling sound while breathing)?",
        "ALCOHOL_CONSUMING": "Do you drink alcohol?",
        "COUGHING": "Do you have a cough?",
        "SHORTNESS_OF_BREATH": "Do you get short of breath?",
        "SWALLOWING_DIFFICULTY": "Do you find it hard to swallow?",
        "CHEST_PAIN": "Do you have chest pain?",
    }
    with st.form("survey"):
        gender = st.radio("What is your gender?", ["Female", "Male"], index=None, horizontal=True)
        age = st.number_input("What is your age?", 18, 100, value=None, step=1)
        answers = {f: st.radio(questions.get(f, nice(f)), ["No", "Yes"], index=None, horizontal=True)
                   for f in feats[2:]}
        sent = st.form_submit_button("See my result", type="primary", width="stretch")
    if sent:
        if gender is None or age is None or None in answers.values():
            st.error("Please answer every question.")
        else:
            row = {"GENDER": int(gender == "Male"), "AGE": int(age),
                   **{f: int(v == "Yes") for f, v in answers.items()}}
            p = float(score(pd.DataFrame([row]))[0])
            high = p >= M["threshold"]
            advice = ["Flagged by the model. Please see a doctor for a proper check." if high else
                      "Not flagged. This does not rule out disease."]
            if any(row.get(k) for k in ["COUGHING", "CHEST_PAIN", "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY"]):
                advice.append("You reported symptoms. See a doctor if they are new, lasting or getting worse, "
                              "whatever the score. Severe chest pain or trouble breathing needs emergency care.")
            if row["SMOKING"]:
                advice.append("Stopping smoking is advised whatever the score.")
            st.subheader("Your result")
            st.metric("Model score (not a real-world probability)", f"{p:.0%}")
            st.progress(p)
            (st.warning if high else st.info)(advice[0])
            for line in advice[1:]:
                st.write(line)
            st.download_button("Download my result",
                               f"Score: {p:.0%}\n" + "\n".join(advice) + "\n", "result.txt")
else:
    g = st.multiselect("Gender", ["Female", "Male"], default=["Female", "Male"])
    lo, hi = st.slider("Age range", 20, 90, (20, 90))
    d = data[data.GENDER.map({0: "Female", 1: "Male"}).isin(g) & data.AGE.between(lo, hi)]
    if d.empty:
        st.info("No records match. Widen the filters.")
    else:
        a, b, c = st.columns(3)
        a.metric("People", len(d), border=True)
        b.metric("Cancer cases", f"{d.LUNG_CANCER.mean():.0%}", border=True)
        c.metric("Average age", f"{d.AGE.mean():.0f}", border=True)
        x = d.assign(Cancer=d.LUNG_CANCER.map({0: "No", 1: "Yes"}))
        left, right = st.columns(2)
        with left:
            chart(px.pie(x, names="Cancer", hole=.5, title="Cancer split"))
        with right:
            chart(px.histogram(x, x="AGE", color="Cancer", title="Cases by age"))
        s = d[feats[2:]].mean().mul(100).sort_values().rename(index=nice)
        chart(px.bar(x=s.values, y=s.index, orientation="h", height=500,
              labels={"x": "Answered yes (%)", "y": ""}, title="How common each factor is"))

st.divider()
if i < len(PAGES) - 1:
    st.button("Next", on_click=go, args=(i + 1,), type="primary", width="stretch")
if i > 0:
    st.button("Back", on_click=go, args=(i - 1,), width="stretch")
