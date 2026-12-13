# AI Developer Internship – Task 8
## Student Performance Prediction Using Machine Learning

### Objective
Build machine-learning models to estimate a student's final exam score and performance category using study hours, attendance, previous exam score, assignment completion, class participation and sleep hours.

### Project features
- Load and inspect a student performance CSV dataset with pandas.
- Handle missing numeric values using median imputation.
- Remove duplicate records.
- Split data into training and testing sets.
- Train Linear Regression, Decision Tree Regressor and Random Forest Regressor for numerical score prediction.
- Train Decision Tree Classifier, Random Forest Classifier and Logistic Regression for category prediction.
- Evaluate regression with MAE, MSE, RMSE and R².
- Evaluate classification with accuracy, precision, recall and F1-score.
- Save the best regression and classification pipelines.
- Make a sample prediction or use the Streamlit interface.

### Dataset notice
`data/student_performance_demo.csv` is a **synthetic demonstration dataset** generated so the project can run immediately. It is not real student data and must not be used for real academic decisions. If your internship requires a real dataset, use a suitable, permitted student-performance dataset and adapt the feature names and target columns in the code. The target score in this project is `final_exam_score`; the category is `performance_category`.

### Requirements
- Python 3.10 or newer
- pip

### Run in VS Code on Windows
Open the extracted project folder in VS Code, then open Terminal → New Terminal:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

Training creates two saved model files in `models/` and evaluation results in `outputs/`.

### Run the Streamlit interface
```bash
streamlit run app.py
```

### Metrics explained
- MAE: average absolute score prediction error; lower is better.
- MSE: average squared prediction error; lower is better.
- RMSE: square root of MSE; lower is better.
- R²: how much score variation is explained by the regression model; closer to 1 is generally better.
- Accuracy: fraction of category predictions that are correct.
- Precision: how often predictions of a category are correct.
- Recall: how many actual members of a category are found.
- F1-score: harmonic mean of precision and recall.

### GitHub upload
Create a repository on GitHub, for example `student-performance-prediction`. Do not initialize it with a README because this project already contains one. In the VS Code terminal, run:

```bash
git init
git add .
git commit -m "Add student performance prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/student-performance-prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If you already configured a remote, use `git remote set-url origin https://github.com/YOUR-USERNAME/student-performance-prediction.git` instead of `git remote add origin ...`.

### Suggested viva explanation
"This project predicts student academic performance using supervised machine learning. It includes both regression to estimate the numerical final exam score and classification to predict a performance category. I preprocess missing values, split the dataset into training and testing sets, train multiple algorithms, compare their evaluation metrics, and save the best-performing pipelines for predictions."
