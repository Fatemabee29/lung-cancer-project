import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportions_ztest
os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("survey_lung_cancer.csv").drop_duplicates()
df.columns = [c.strip().replace(" ", "_") for c in df.columns]
y = (df.LUNG_CANCER == "YES").astype(int)

# Scatter plot
score = df[["WHEEZING","COUGHING","CHEST_PAIN","FATIGUE"]].sum(axis=1)
plt.scatter(df.AGE, score, alpha=.3); plt.xlabel("Age"); plt.ylabel("Symptom count")
plt.savefig("outputs/scatter.png"); plt.close()

# One-tailed test: do smokers have a higher cancer rate?
g = y.groupby(df.SMOKING)
print("One-tailed z-test:", proportions_ztest([g.sum()[1], g.sum()[0]],
      [g.count()[1], g.count()[0]], alternative="larger"))

# Monte Carlo simulation: screening 1000 people
rng = np.random.default_rng(42)
found = rng.binomial(int(1000*.05), .85, 10000)  # assumes 5% have cancer, 85% recall
print("Cases caught:", found.mean(), np.percentile(found, [2.5, 97.5]))

# Time series: moving average and trend
if os.path.exists("yearly.csv"):
    t = pd.read_csv("yearly.csv")
    t["MA3"] = t.Deaths.rolling(3).mean()
    slope, c = np.polyfit(t.Year, t.Deaths, 1)
    print("Trend per year:", slope)
    plt.plot(t.Year, t.Deaths, label="Actual"); plt.plot(t.Year, t.MA3, label="3-year average")
    plt.plot(t.Year, slope*t.Year+c, label="Trend"); plt.legend()
    plt.savefig("outputs/trend.png"); plt.close()
else:
    print("yearly.csv not found, time series skipped")