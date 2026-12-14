"""
train_model.py - OBJECTIVE 2: train and compare ML models that predict flood risk 30 minutes ahead.
Models: Random Forest and Logistic Regression. The better one is saved as flood_model.pkl.
Run:  python train_model.py
"""
import sqlite3

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, add_features
from simulator import HORIZON_STEPS, RISK_LABELS, risk_class

DB_PATH = "floodsense.db"
MODEL_PATH = "flood_model.pkl"


def load_dataset():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM readings ORDER BY loc_id, step", conn)
    conn.close()
    df = add_features(df)
    df["current_risk"] = df["depth_cm"].apply(risk_class)
    # Label = the risk level 30 minutes (6 steps) LATER at the same location
    df["label"] = df.groupby("loc_id")["depth_cm"].shift(-HORIZON_STEPS).apply(
        lambda d: risk_class(d) if pd.notna(d) else None)
    return df.dropna(subset=FEATURES + ["label"]).astype({"label": int})


def scores(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def main():
    df = load_dataset()
    # Split by TIME: first 80% of each location's history = train, last 20% = test
    cut = df["step"].quantile(0.8)
    train, test = df[df["step"] <= cut], df[df["step"] > cut]
    X_train, y_train = train[FEATURES], train["label"]
    X_test, y_test = test[FEATURES], test["label"]
    print(f"Train rows: {len(train)}   Test rows: {len(test)}")
    print("Label share in all data:", df["label"].map(dict(enumerate(RISK_LABELS))).value_counts(normalize=True).round(3).to_dict())

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                                random_state=42, n_jobs=-1),
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    results, fitted, preds = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name], preds[name] = model, pred
        results.append({"Model": name, **scores(y_test, pred)})

    # Old system for comparison: "risk 30 min from now = risk right now" (no prediction)
    results.append({"Model": "Old system (no prediction)", **scores(y_test, test["current_risk"])})

    table = pd.DataFrame(results).round(4)
    table.to_csv("model_results.csv", index=False)
    print("\n", table.to_string(index=False))

    best = table[table["Model"].isin(models)].sort_values("Accuracy", ascending=False).iloc[0]["Model"]
    joblib.dump(fitted[best], MODEL_PATH)
    print(f"\nBest model: {best}  -> saved as {MODEL_PATH}")

    # Graph 1: accuracy comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(table["Model"], table["Accuracy"] * 100, color=["#0E5A74", "#6FA8BC", "#B8B8B8"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy comparison")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.2f}%", ha="center")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig("accuracy_comparison.png", dpi=150)
    plt.close()

    # Graph 2: confusion matrix of the best model
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, preds[best], labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=[RISK_LABELS[i] for i in labels]).plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion matrix - {best}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved: model_results.csv, accuracy_comparison.png, confusion_matrix.png")


if __name__ == "__main__":
    main()
