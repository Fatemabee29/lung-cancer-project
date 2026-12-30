# Lung Cancer Risk Prediction and Analytics

A data analytics mini project that uses survey answers to flag possible
lung cancer risk. It is for education only and is not a medical diagnosis.

## Dataset
Kaggle lung cancer survey (309 rows, 16 columns; 276 rows after removing duplicates).
Source: https://www.kaggle.com/datasets/AwaisAzam/lungcancersurvey
## How to run
Requires Python 3. Open a terminal in the project folder.

    pip install -r requirements.txt
    python analysis.py
    streamlit run app.py

Then open http://localhost:8501 in a browser.

## Files
- analysis.py: cleaning, statistics, model training and evaluation
- survey_lung_cancer.csv: dataset
- requirements.txt: dependencies
- app.py: interactive dashboard
- outputs/: saved model, charts and comparison table

## Results
Logistic Regression: 87% accuracy, 85% recall (cancer), 0.98 ROC-AUC on test data.

## Website Link
https://lung-cancer-project.streamlit.app/

## Limitations
Small, imbalanced dataset with very few non-cancer test cases.
