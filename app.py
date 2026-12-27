import os, joblib, pandas as pd, streamlit as st, plotly.express as px
from scipy.stats import chi2_contingency
from analysis import load

st.set_page_config(page_title="LungCheck", page_icon="🫁", layout="wide")
if not os.path.exists("outputs/model.joblib"):
    import subprocess, sys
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
         "5. Compare models", "6. Predict risk", "7. Dashboard"]
st.session_state.setdefault("page", PAGES[0])
def go(i): st.session_state.page = PAGES[i]

st.sidebar.title("Project steps")
page = st.sidebar.radio("Go to", PAGES, key="page")
i = PAGES.index(page)
st.sidebar.progress((i + 1) / len(PAGES), f"Step {i+1} of {len(PAGES)}")

if i == 0:
    with st.container(border=True):
        st.header("🫁 LungCheck")
        st.write("Explore how a machine learning model scores self-reported lung health answers.")
        st.button("Start assessment", type="primary", on_click=go, args=(5,), width="stretch")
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
        "p-value": [chi2_contingency(pd.crosstab(data[f], data.LUNG_CANCER))[1] for f in cats]})
    p["Result"] = p["p-value"].map(lambda v: "Linked" if v < alpha else "No clear link")
    st.write(f"Chi-square test: {(p['p-value'] < alpha).sum()} factors show a link at this level.")
    st.dataframe(p.sort_values("p-value").round(4), hide_index=True)
    st.caption("A link in this survey does not prove cause. No clear link does not mean safe.")
elif i == 4:
    res = pd.read_csv("outputs/model_comparison.csv")
    m = st.selectbox("Compare by", list(res.columns[1:]))
    chart(px.bar(res.sort_values(m), x=m, y="Model", orientation="h", text=m))
    st.dataframe(res, hide_index=True)
    st.success(f"Chosen by cross-validation: {M['name']}")
    if os.path.exists("outputs/confusion_matrix.png"):
        st.image("outputs/confusion_matrix.png", width="stretch")
elif i == 5:
    one, many = st.tabs(["One person", "Upload a CSV"])
    with one:
        with st.form("patient"):
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
            age = st.slider("Age", 20, 90, 55)
            cols = st.columns(3)
            ticks = {f: int(cols[k % 3].toggle(nice(f))) for k, f in enumerate(feats[2:])}
            sent = st.form_submit_button("Check risk", type="primary", width="stretch")
        if sent:
            row = {"GENDER": int(gender == "Male"), "AGE": age, **ticks}
            p = float(score(pd.DataFrame([row]))[0])
            high = p >= M["threshold"]
            advice = ("Flagged by the model. See a doctor for a proper evaluation." if high else
                      "Not flagged. This does not rule out disease; see a doctor about any lasting symptom.")
            st.metric("Model score (not a real-world probability)", f"{p:.0%}")
            st.progress(p)
            (st.warning if high else st.info)(advice)
            if row["SMOKING"]:
                st.write("Stopping smoking is advised whatever the score.")
            st.download_button("Download report", f"Score: {p:.0%}\n{advice}\nInputs: {row}\n", "report.txt")
    with many:
        up = st.file_uploader("CSV with the same columns as the survey", type="csv")
        if up:
            try:
                d = load(up); d["SCORE"] = score(d).round(3)
                st.dataframe(d); st.download_button("Download scores", d.to_csv(index=False), "scores.csv")
            except Exception as e:
                st.error(f"Could not read this file. Check the columns. ({e})")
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
