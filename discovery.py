"""OIM 3641 Assignment 2: Automated ML Pipelines & Model Serving.

Part 1: PyCaret automated pipeline (setup, compare_models, confusion matrix).
Part 2: the same best model rebuilt by hand in scikit-learn, saved with joblib.

Run: uv run discovery.py
"""

import json
import os
import time
from pathlib import Path

# Keep thread counts low: this box has 1.5 shared CPUs and 6 GB RAM, and
# nested parallelism (joblib workers each spawning OpenMP threads) thrashes.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "adult.csv"
IMAGES = ROOT / "images"
IMAGES.mkdir(exist_ok=True)

TARGET = "income"
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
FEATURES = NUMERIC + CATEGORICAL

results = {}

# ---------------------------------------------------------------- load data
df = pd.read_csv(DATA)
df = df.replace("?", np.nan)
print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Target distribution:\n{df[TARGET].value_counts(normalize=True).round(3)}")

# ------------------------------------------------- Part 1: PyCaret workflow
pycaret_start = time.time()
from pycaret.classification import (
    compare_models,
    plot_model,
    pull,
    setup,
)

clf_setup = setup(
    data=df,
    target=TARGET,
    session_id=42,
    fold=5,
    verbose=False,
)
# fold=5 instead of the default 10: same comparison, half the CV work.
# Four default models are excluded: gpc (Gaussian Process is O(n^3) and
# never finishes on 32k rows), mlp, svm and rbfsvm (each takes 10+ minutes
# per 10-fold CV run on this data). The other 13 default models still run.
best = compare_models(n_select=3, exclude=["gpc", "mlp", "svm", "rbfsvm"])
# compare_models with n_select=3 returns a list, best first.
best_models = best if isinstance(best, list) else [best]
best = best_models[0]
print(f"\nTop 3 models: {[type(m).__name__ for m in best_models]}", flush=True)
comparison = pull()
print("\nPyCaret comparison (full table, sorted by accuracy):")
print(comparison.to_string())
comparison.to_csv(ROOT / "pycaret_comparison.csv", index=True)

# Render the actual comparison table as an image.
table_df = comparison.drop(columns=["Model"]).round(4)
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.axis("off")
table = ax.table(
    cellText=table_df.values,
    colLabels=table_df.columns,
    rowLabels=comparison["Model"].tolist(),
    loc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.6)
fig.tight_layout()
fig.savefig(IMAGES / "pycaret_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nBest PyCaret model: {type(best).__name__}", flush=True)
print("Plotting confusion matrix...", flush=True)
plot_model(best, plot="confusion_matrix", save=True)
# plot_model saves "Confusion Matrix.png" in the working directory.
saved_cm = Path("Confusion Matrix.png")
if saved_cm.exists():
    saved_cm.replace(IMAGES / "confusion_matrix.png")
    print("Confusion matrix saved to images/confusion_matrix.png")

pycaret_time = time.time() - pycaret_start
results["pycaret_seconds"] = round(pycaret_time, 1)
results["pycaret_top3"] = {
    str(idx): {k: round(float(v), 4) for k, v in row.items() if k in ("Accuracy", "AUC", "Recall", "Prec.", "F1")}
    for idx, row in comparison.head(3).iterrows()
}
results["pycaret_best"] = type(best).__name__
print(f"PyCaret section took {pycaret_time:.1f} seconds")

# ------------------------------------------- Part 2: scikit-learn by hand
sklearn_start = time.time()

# Rebuild the best PyCaret model by hand. LightGBM ships with PyCaret,
# so rebuilding it in the sklearn pipeline counts as the same model.
BEST_NAME = type(best).__name__
if BEST_NAME == "LGBMClassifier":
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(random_state=42, verbose=-1, num_threads=2)
elif BEST_NAME == "ExtraTreesClassifier":
    model = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=2)
elif BEST_NAME == "RandomForestClassifier":
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)
elif BEST_NAME == "GradientBoostingClassifier":
    model = GradientBoostingClassifier(random_state=42)
else:
    model = LogisticRegression(max_iter=1000, random_state=42)
print(f"\nsklearn rebuild: {type(model).__name__} (PyCaret best was {BEST_NAME})")

X = df[FEATURES]
y = (df[TARGET] == ">50K").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

preprocess = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            NUMERIC,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            CATEGORICAL,
        ),
    ]
)
pipeline = Pipeline([("preprocess", preprocess), ("model", model)])
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
report = classification_report(y_test, y_pred, target_names=["<=50K", ">50K"])
print("\nsklearn classification report (held-out test set):")
print(report)

joblib.dump(pipeline, ROOT / "model.joblib")
print("Saved fitted pipeline to model.joblib")

sklearn_time = time.time() - sklearn_start
results["sklearn_seconds"] = round(sklearn_time, 1)
results["sklearn_model"] = type(model).__name__
results["sklearn_report"] = report
print(f"sklearn section took {sklearn_time:.1f} seconds")

with open(ROOT / "results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Results written to results.json")
