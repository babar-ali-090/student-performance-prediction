"""Command-line example prediction for a sample student."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = {
    "study_hours": 4.5,
    "attendance_percentage": 90.0,
    "previous_exam_score": 72.0,
    "assignment_completion": 85.0,
    "class_participation": 7,
    "sleep_hours": 7.5
}

def main():
    reg_path = ROOT/"models"/"best_score_regressor.joblib"
    cls_path = ROOT/"models"/"best_category_classifier.joblib"
    if not reg_path.exists() or not cls_path.exists():
        raise FileNotFoundError("Train models first: python src/train.py")
    sample = pd.DataFrame([FEATURES])
    score = joblib.load(reg_path).predict(sample)[0]
    category = joblib.load(cls_path).predict(sample)[0]
    print(f"Predicted final exam score: {score:.1f}/100")
    print(f"Predicted performance category: {category}")

if __name__ == "__main__":
    main()
