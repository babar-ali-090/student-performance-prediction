"""Train student score regression and performance-category classifiers."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student_performance_demo.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

def make_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), ["study_hours", "attendance_percentage", "previous_exam_score",
             "assignment_completion", "class_participation", "sleep_hours"])
    ])

def main():
    MODELS.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA).drop_duplicates()
    feature_cols = ["study_hours", "attendance_percentage", "previous_exam_score",
                    "assignment_completion", "class_participation", "sleep_hours"]

    # Regression predicts the numerical final exam score.
    reg_df = df.dropna(subset=["final_exam_score"])
    Xr, yr = reg_df[feature_cols], reg_df["final_exam_score"]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        Xr, yr, test_size=0.2, random_state=42
    )
    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        )
    }
    reg_results, reg_pipelines = [], {}
    for name, estimator in regressors.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipe.fit(Xr_train, yr_train)
        pred = pipe.predict(Xr_test)
        mse = mean_squared_error(yr_test, pred)
        reg_results.append({
            "Model": name,
            "MAE": mean_absolute_error(yr_test, pred),
            "MSE": mse,
            "RMSE": mse ** 0.5,
            "R2": r2_score(yr_test, pred)
        })
        reg_pipelines[name] = pipe
    reg_table = pd.DataFrame(reg_results).sort_values("RMSE")
    reg_table.to_csv(OUTPUTS/"regression_metrics.csv", index=False)
    best_reg = reg_table.iloc[0]["Model"]
    joblib.dump(reg_pipelines[best_reg], MODELS/"best_score_regressor.joblib")

    # Classification predicts the category derived from the final score.
    cls_df = df.dropna(subset=["performance_category"])
    Xc, yc = cls_df[feature_cols], cls_df["performance_category"]
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=42, stratify=yc
    )
    classifiers = {
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }
    cls_results, cls_pipelines = [], {}
    for name, estimator in classifiers.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipe.fit(Xc_train, yc_train)
        pred = pipe.predict(Xc_test)
        cls_results.append({
            "Model": name,
            "Accuracy": accuracy_score(yc_test, pred),
            "Precision (macro)": __import__("sklearn.metrics").metrics.precision_score(
                yc_test, pred, average="macro", zero_division=0
            ),
            "Recall (macro)": __import__("sklearn.metrics").metrics.recall_score(
                yc_test, pred, average="macro", zero_division=0
            ),
            "F1 (macro)": f1_score(yc_test, pred, average="macro", zero_division=0)
        })
        cls_pipelines[name] = pipe
    cls_table = pd.DataFrame(cls_results).sort_values("F1 (macro)", ascending=False)
    cls_table.to_csv(OUTPUTS/"classification_metrics.csv", index=False)
    best_cls = cls_table.iloc[0]["Model"]
    joblib.dump(cls_pipelines[best_cls], MODELS/"best_category_classifier.joblib")
    with open(OUTPUTS/"classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(yc_test, cls_pipelines[best_cls].predict(Xc_test),
                                      zero_division=0))

    with open(MODELS/"model_info.json", "w", encoding="utf-8") as f:
        json.dump({"best_regression_model": best_reg,
                   "best_classification_model": best_cls,
                   "features": feature_cols,
                   "categories": ["Needs Improvement", "Average", "Good"]}, f, indent=2)

    ax = reg_table.set_index("Model")[["MAE", "RMSE"]].plot(kind="bar", figsize=(9, 5))
    ax.set_title("Regression Model Comparison")
    ax.set_ylabel("Error (score points)")
    ax.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUTS/"regression_comparison.png", dpi=150)
    plt.close()
    print("\nRegression results (lower MAE/RMSE; higher R2 is better):")
    print(reg_table.to_string(index=False))
    print("\nClassification results (higher scores are better):")
    print(cls_table.to_string(index=False))
    print(f"\nBest regressor: {best_reg}")
    print(f"Best classifier: {best_cls}")

if __name__ == "__main__":
    main()
