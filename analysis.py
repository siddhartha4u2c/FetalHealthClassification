"""
Fetal Health Classification - Decision Tree Analysis
=====================================================
Loads the CTG (Cardiotocogram) dataset, performs EDA, trains and tunes a
Decision Tree classifier, evaluates it, and saves all graphs + the model.

Target classes (fetal_health):
    1 = Normal
    2 = Suspect
    3 = Pathological
"""

import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", font_scale=1.0)
IMG_DIR = "static/images"
CLASS_NAMES = {1: "Normal", 2: "Suspect", 3: "Pathological"}
CLASS_ORDER = [1, 2, 3]
CLASS_LABELS = [CLASS_NAMES[c] for c in CLASS_ORDER]
PALETTE = {"Normal": "#2E7D32", "Suspect": "#F9A825", "Pathological": "#C62828"}

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("data_fetal_health.csv")
df["fetal_health"] = df["fetal_health"].astype(int)
df["fetal_health_label"] = df["fetal_health"].map(CLASS_NAMES)

FEATURES = [c for c in df.columns if c not in ("fetal_health", "fetal_health_label")]
X = df[FEATURES]
y = df["fetal_health"]

print(f"Dataset shape: {df.shape}")
print(f"Features ({len(FEATURES)}): {FEATURES}")
print("\nClass distribution:")
print(df["fetal_health_label"].value_counts())

# ---------------------------------------------------------------------------
# 2. EDA graphs
# ---------------------------------------------------------------------------

# 2a. Class distribution bar chart
plt.figure(figsize=(6, 4.5))
counts = df["fetal_health_label"].value_counts().reindex(CLASS_LABELS)
bars = plt.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 15, str(val), ha="center", fontweight="bold")
plt.title("Class Distribution: Fetal Health Outcomes", fontsize=13, fontweight="bold")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/01_class_distribution.png", dpi=150)
plt.close()

# 2b. Correlation heatmap
plt.figure(figsize=(14, 12))
corr = df[FEATURES + ["fetal_health"]].corr()
sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, square=True, linewidths=0.3, cbar_kws={"shrink": 0.7})
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/02_correlation_heatmap.png", dpi=150)
plt.close()

# 2c. Top correlated features with target (bar chart)
target_corr = corr["fetal_health"].drop("fetal_health").sort_values(key=abs, ascending=False)
plt.figure(figsize=(8, 8))
colors = ["#C62828" if v < 0 else "#1565C0" for v in target_corr.values]
plt.barh(target_corr.index[::-1], target_corr.values[::-1], color=colors[::-1])
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Feature Correlation with Fetal Health Outcome", fontsize=13, fontweight="bold")
plt.xlabel("Correlation Coefficient")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/03_target_correlation.png", dpi=150)
plt.close()

# 2d. Boxplots of top discriminative features by class
top_features = target_corr.abs().sort_values(ascending=False).head(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, feat in zip(axes.flat, top_features):
    sns.boxplot(data=df, x="fetal_health_label", y=feat, order=CLASS_LABELS,
                palette=PALETTE, ax=ax, hue="fetal_health_label", legend=False)
    ax.set_title(feat, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
fig.suptitle("Distribution of Top Discriminative Features by Class", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/04_top_features_boxplots.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 3. Train/test split
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ---------------------------------------------------------------------------
# 4. Hyperparameter tuning via GridSearchCV
# ---------------------------------------------------------------------------
param_grid = {
    "max_depth": [3, 4, 5, 6, 7, 8, 10, 12, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
    "criterion": ["gini", "entropy"],
}

base_tree = DecisionTreeClassifier(random_state=42, class_weight="balanced")
grid_search = GridSearchCV(
    base_tree, param_grid, cv=5, scoring="f1_macro", n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
print(f"\nBest params: {best_params}")
print(f"Best CV F1-macro: {grid_search.best_score_:.4f}")

model = grid_search.best_estimator_

# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec_macro = precision_score(y_test, y_pred, average="macro")
rec_macro = recall_score(y_test, y_pred, average="macro")
f1_macro = f1_score(y_test, y_pred, average="macro")

print(f"\nTest Accuracy : {acc:.4f}")
print(f"Macro Precision: {prec_macro:.4f}")
print(f"Macro Recall   : {rec_macro:.4f}")
print(f"Macro F1       : {f1_macro:.4f}")

report = classification_report(y_test, y_pred, target_names=CLASS_LABELS, output_dict=True)
report_text = classification_report(y_test, y_pred, target_names=CLASS_LABELS)
print("\nClassification Report:\n", report_text)

# 5a. Confusion matrix (counts + normalized)
cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
ConfusionMatrixDisplay(cm, display_labels=CLASS_LABELS).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
cm_norm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER, normalize="true")
ConfusionMatrixDisplay(cm_norm, display_labels=CLASS_LABELS).plot(ax=axes[1], cmap="Greens", colorbar=False, values_format=".2f")
axes[1].set_title("Confusion Matrix (Normalized)", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/05_confusion_matrix.png", dpi=150)
plt.close()

# 5b. Feature importances
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
plt.figure(figsize=(9, 8))
top_imp = importances.head(15)
plt.barh(top_imp.index[::-1], top_imp.values[::-1], color="#37474F")
plt.title("Decision Tree Feature Importances (Top 15)", fontsize=13, fontweight="bold")
plt.xlabel("Importance (Gini-based)")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/06_feature_importance.png", dpi=150)
plt.close()

# 5c. Decision tree structure (depth-limited view for readability)
plt.figure(figsize=(22, 12))
plot_tree(
    model,
    feature_names=FEATURES,
    class_names=CLASS_LABELS,
    filled=True,
    rounded=True,
    fontsize=8,
    max_depth=3,
    proportion=True,
)
plt.title(f"Decision Tree Structure (top 3 levels shown; full depth={model.get_depth()})",
          fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/07_tree_structure.png", dpi=150)
plt.close()

# 5d. max_depth vs performance curve (to justify tuning / show overfitting)
depths = list(range(1, 16))
train_scores, test_scores = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42, class_weight="balanced")
    m.fit(X_train, y_train)
    train_scores.append(f1_score(y_train, m.predict(X_train), average="macro"))
    test_scores.append(f1_score(y_test, m.predict(X_test), average="macro"))

plt.figure(figsize=(8, 5.5))
plt.plot(depths, train_scores, marker="o", label="Train F1 (macro)", color="#1565C0")
plt.plot(depths, test_scores, marker="s", label="Test F1 (macro)", color="#C62828")
best_depth = best_params.get("max_depth")
if best_depth is not None:
    plt.axvline(best_depth, color="gray", linestyle="--", label=f"Selected max_depth={best_depth}")
plt.title("Model Complexity vs Performance (Overfitting Check)", fontsize=13, fontweight="bold")
plt.xlabel("max_depth")
plt.ylabel("F1 Score (macro)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/08_depth_vs_performance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 6. Save model + metadata
# ---------------------------------------------------------------------------
joblib.dump(model, "model/decision_tree_model.joblib")

def to_py(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


metadata = {
    "features": FEATURES,
    "class_names": CLASS_NAMES,
    "best_params": {k: (v if v is not None else None) for k, v in best_params.items()},
    "cv_f1_macro": grid_search.best_score_,
    "test_accuracy": acc,
    "test_precision_macro": prec_macro,
    "test_recall_macro": rec_macro,
    "test_f1_macro": f1_macro,
    "classification_report": report,
    "feature_importances": importances.to_dict(),
    "tree_depth": model.get_depth(),
    "tree_leaves": model.get_n_leaves(),
    "n_train": int(X_train.shape[0]),
    "n_test": int(X_test.shape[0]),
    "feature_ranges": {
        f: {"min": float(X[f].min()), "max": float(X[f].max()), "median": float(X[f].median())}
        for f in FEATURES
    },
}
with open("model/metadata.json", "w") as f:
    json.dump(to_py(metadata), f, indent=2)

print("\nSaved model to model/decision_tree_model.joblib")
print("Saved metadata to model/metadata.json")
print("Saved 8 graphs to static/images/")
