# Fetal Health Classification — Decision Tree

A decision tree classifier that predicts fetal health status (**Normal / Suspect /
Pathological**) from cardiotocogram (CTG) readings, with a full analysis writeup and a
deployable Flask web app.

**Live demo:** _deploy to Render, then paste the URL here_
**Repo:** https://github.com/siddhartha4u2c/FetalHealthClassification

---

## What's in this repo

```
.
├── app.py                     # Flask app (prediction form + analysis dashboard)
├── analysis.py                # Full pipeline: EDA, tuning, evaluation, graph generation
├── data_fetal_health.csv      # Source dataset (2,126 CTG records, UCI/Kaggle CTG dataset)
├── requirements.txt
├── render.yaml                # Render deployment config (Infrastructure as Code)
├── Procfile                   # Process command (gunicorn)
├── model/
│   ├── decision_tree_model.joblib   # Trained + tuned model
│   └── metadata.json                # Metrics, feature importances, tuning results
├── static/images/             # 8 generated analysis charts (PNG)
└── templates/
    ├── base.html
    ├── index.html              # Prediction form
    └── dashboard.html          # Full analysis report
```

## The dataset

2,126 cardiotocogram exams from the UCI/Kaggle Fetal Health Classification dataset, each
with 21 numeric features (baseline heart rate, accelerations, decelerations, short/long-term
variability, histogram statistics) and one of three expert-assigned labels:

| Label | Class | Count |
|---|---|---|
| 1 | Normal | 1,655 |
| 2 | Suspect | 295 |
| 3 | Pathological | 176 |

## The model

A `DecisionTreeClassifier` (scikit-learn) tuned via 5-fold cross-validated grid search over
`max_depth`, `min_samples_split`, `min_samples_leaf`, and `criterion`, optimized for macro
F1 score to account for class imbalance (`class_weight="balanced"`).

**Results on held-out test set (20%, stratified):**
- Accuracy: **89.7%**
- Macro F1: **0.821**
- Tree depth: 12, leaves: 92

Full methodology, graphs (class distribution, correlation heatmap, boxplots, confusion
matrix, feature importance, tree structure, overfitting curve), and written interpretation
are on the `/dashboard` page of the running app.

## Running locally

```bash
git clone https://github.com/siddhartha4u2c/FetalHealthClassification.git
cd FetalHealthClassification
pip install -r requirements.txt

# (Optional) re-run the full analysis — regenerates model + graphs from the CSV
python analysis.py

# Start the app
python app.py
```

Visit `http://localhost:5000` for the prediction form and `http://localhost:5000/dashboard`
for the analysis report.

## Deploying to Render

This repo includes a `render.yaml` so Render can auto-detect the service config.

1. Push this repo to GitHub (see below).
2. Go to [render.com](https://render.com) → **New** → **Blueprint**.
3. Connect your GitHub account and select `siddhartha4u2c/FetalHealthClassification`.
4. Render will read `render.yaml` and configure:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
5. Click **Apply** / **Create**. First deploy takes 2–5 minutes.
6. Once live, Render gives you a URL like `https://fetal-health-decision-tree.onrender.com`.

Alternatively, without the Blueprint flow: **New → Web Service**, point it at this repo,
and manually set the same build/start commands above (Render also respects the `Procfile`
if you don't set a start command).

> **Note:** the free Render plan spins down after inactivity; the first request after idling
> can take ~30–60 seconds to wake the service back up.

## Pushing this repo to GitHub

From inside this project folder:

```bash
git init
git add .
git commit -m "Decision tree fetal health classifier with Flask app"
git branch -M main
git remote add origin https://github.com/siddhartha4u2c/FetalHealthClassification.git
git push -u origin main
```

## Tech stack

- **Modeling:** scikit-learn, pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Web app:** Flask, gunicorn
- **Deployment:** Render

## Disclaimer

This project is an educational/portfolio demonstration of a decision tree ML workflow.
It is **not** a validated medical device and should not be used for actual clinical
decision-making.
