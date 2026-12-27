import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np, pandas as pd, joblib, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.proportion import proportions_ztest
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import *
os.makedirs("outputs", exist_ok=True)

# Step 3: cleaning and preprocessing
def load(path="survey_lung_cancer.csv"):
    d = pd.read_csv(path)
    d.columns = [c.strip().replace(" ", "_") for c in d.columns]
    d = d.drop_duplicates().reset_index(drop=True)
    d["GENDER"] = d.GENDER.map({"MALE": 1, "FEMALE": 0, "M": 1, "F": 0})
    d["LUNG_CANCER"] = d.LUNG_CANCER.map({"YES": 1, "NO": 0})
    return d

def save(name):
    plt.tight_layout(); plt.savefig(f"outputs/{name}.png", dpi=150); plt.close()

if __name__ == "__main__":
    d = load(); y = d.LUNG_CANCER; X = d.drop(columns="LUNG_CANCER")
    symptoms = [c for c in X if c not in ("GENDER", "AGE")]
    print("Rows:", len(d), "\n", y.value_counts())

    # Step 4: EDA and descriptive statistics
    a = d.AGE; q1, q3 = a.quantile([.25, .75])
    print(a.describe(), "\nIQR", q3-q1, "skew", a.skew(), "kurtosis", a.kurt(),
          "\nAge outliers |z|>3:", int((abs(stats.zscore(a)) > 3).sum()))
    print(X[symptoms].mean().round(2))
    a.hist(bins=15); plt.title("Age distribution"); save("histogram")
    sns.boxplot(data=d, x="LUNG_CANCER", y="AGE"); save("boxplot")
    y.value_counts().plot.bar(title="Class balance"); save("barchart")
    plt.figure(figsize=(11, 9)); sns.heatmap(d.corr(), cmap="vlag", center=0, annot=True, fmt=".1f"); save("heatmap")

    # Step 5: statistical analysis
    s = a.sample(50, random_state=42); se = s.std()/np.sqrt(len(s))
    print("Sample mean", s.mean(), "SE", se, "95% CI", stats.t.interval(.95, len(s)-1, s.mean(), se))
    g = d.groupby("SMOKING").LUNG_CANCER
    print("z-test:", proportions_ztest(g.sum(), g.count()))
    print("t-test:", stats.ttest_ind(d[y==1].AGE, d[y==0].AGE, equal_var=False))
    for c in symptoms:
        print(f"chi-square {c:24s} p={stats.chi2_contingency(pd.crosstab(d[c], y))[1]:.4f}")

    # Step 6: feature engineering, ANOVA, regression
    d["SYMPTOM_COUNT"] = d[["FATIGUE","WHEEZING","COUGHING","SHORTNESS_OF_BREATH","SWALLOWING_DIFFICULTY","CHEST_PAIN"]].sum(axis=1)
    print("One-way ANOVA:", stats.f_oneway(d[y==1].SYMPTOM_COUNT, d[y==0].SYMPTOM_COUNT))
    print(anova_lm(smf.ols("SYMPTOM_COUNT ~ C(SMOKING)*C(GENDER)", d).fit(), typ=2))
    print("Simple R2:", smf.ols("SYMPTOM_COUNT ~ AGE", d).fit().rsquared)
    print("Multiple R2:", smf.ols("SYMPTOM_COUNT ~ AGE+SMOKING+ALCOHOL_CONSUMING+CHRONIC_DISEASE+ALLERGY", d).fit().rsquared)

    # Steps 7-8: training, tuning, evaluation
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)

    from sklearn.feature_selection import SelectKBest, chi2
    sel = SelectKBest(chi2, k="all").fit(Xtr, ytr)
    print(pd.Series(sel.scores_, index=X.columns).sort_values(ascending=False))


    models = {
      "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=2000), {"C":[.01,.1,1,10]}),
      "KNN": (KNeighborsClassifier(), {"n_neighbors":[3,5,7,11]}),
      "Naive Bayes": (GaussianNB(), {}),
      "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=0), {"max_depth":[3,4,6]}),
      "SVM": (SVC(class_weight="balanced", probability=True, random_state=0), {"C":[.1,1,10]}),
      "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=0), {"max_depth":[3,6,None]}),
      "Gradient Boosting": (GradientBoostingClassifier(random_state=0), {"n_estimators":[50,100]}),
    }
    rows, fitted = [], {}
    for name, (m, grid) in models.items():
        grid = {f"{type(m).__name__.lower()}__{k}": v for k, v in grid.items()}
        gs = GridSearchCV(make_pipeline(StandardScaler(), m), grid, scoring="balanced_accuracy",
                          cv=StratifiedKFold(5, shuffle=True, random_state=42)).fit(Xtr, ytr)
        fitted[name] = gs.best_estimator_
        pred = gs.predict(Xte)
        rows.append({"Model":name, "CV balanced acc":gs.best_score_, "Accuracy":accuracy_score(yte,pred),
          "Recall (cancer)":recall_score(yte,pred), "Recall (no cancer)":recall_score(yte,pred,pos_label=0),
          "F1":f1_score(yte,pred), "ROC AUC":roc_auc_score(yte,gs.predict_proba(Xte)[:,1])})
    res = pd.DataFrame(rows).sort_values("CV balanced acc", ascending=False).round(3)
    best = res.iloc[0].Model
    print(res.to_string(index=False), "\nChosen:", best)
    res.to_csv("outputs/model_comparison.csv", index=False)
    ConfusionMatrixDisplay.from_estimator(fitted[best], Xte, yte); save("confusion_matrix")
    km = KMeans(2, n_init=10, random_state=42).fit(X[symptoms])
    print("K-Means cancer rate per cluster:", y.groupby(km.labels_).mean().round(3).to_dict())

    # Threshold optimisation
    pr = cross_val_predict(fitted[best], Xtr, ytr, cv=5, method="predict_proba")[:,1]
    ts = np.arange(.05, .96, .05)
    t = float(ts[int(np.argmax([balanced_accuracy_score(ytr, pr >= k) for k in ts]))])
    print("Best threshold:", round(t,2))
    joblib.dump({"model":fitted[best], "name":best, "threshold":t, "features":list(X)}, "outputs/model.joblib")
