
# Machine Learning Student Grade Prediction System

A Python-based machine learning application that predicts students' final mathematics grades using academic performance data.

The system uses a **Random Forest Regressor** trained on the Student Performance dataset. It takes students' study habits, previous grades, academic failures and absences as input to estimate their final mathematics grade (G3).

## Features

- Predicts final mathematics grades using a trained Random Forest model.
- Supports predictions for multiple students.
- Validates input types and acceptable value ranges.
- Handles missing or corrupted model files.
- Provides numerical predictions on a 0–20 scale.
- Includes automated tests using pytest.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Saving and loading trained models |
| Pytest | Automated testing |
| Matplotlib | Data visualization |

## Machine Learning

The project uses a **Random Forest Regressor** to estimate students' final mathematics grades.

### Input Features

The model uses five input features:

- `studytime` — weekly study time category:
  - 1: Less than 2 hours
  - 2: 2–5 hours
  - 3: 5–10 hours
  - 4: More than 10 hours
- `failures` — number of past class failures
- `absences` — number of school absences
- `G1` — first-period grade
- `G2` — second-period grade

### Target Variable

- `G3` — final mathematics grade (0–20)

The model learns patterns from historical student performance data and uses them to estimate final grades.

**G3 is excluded from the input features** to prevent target leakage.

## Project Structure

```text
ml-prediction-system/
│
├── data/
│   └── student-mat.csv
│
├── models/
│   └── random_forest_model.pkl
│
├── reports/
│
├── src/
│   └── ml_system/
│       ├── __init__.py
│       └── predictor.py
│
├── tests/
│   └── test_predictor.py
│
├── data_exploration.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/akzhol-akorun/ml-prediction-system.git
```

### 2. Navigate to the project directory

```bash
cd ml-prediction-system
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the prediction system

```bash
python src/ml_system/predictor.py
```

### 5. Run automated tests

```bash
python -m pytest
```

## Model Evaluation

The project compares several regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Model performance is evaluated using:

- **MAE (Mean Absolute Error)** — average absolute prediction error.
- **RMSE (Root Mean Squared Error)** — measures prediction error while giving greater weight to larger errors.
- **R² Score (Coefficient of Determination)** — measures how well the model explains variation in the target variable.

Random Forest achieved the best overall performance during the model comparison and cross-validation experiments.

## Testing

The project includes automated tests covering:

- Model loading and error handling.
- Input validation and feature verification.
- Prediction output and numerical values.
- Multiple student predictions.
- Prediction reproducibility.
- Data integrity and preservation of input data.
- Missing and corrupted model files.

**Current test result: 90 passed.**

## Dataset

This project uses the **Student Performance dataset** from the UCI Machine Learning Repository.

Dataset information:

- 395 student records.
- 33 attributes.
- Academic performance, study habits and school attendance information.

The project focuses on predicting final mathematics grades using the `student-mat.csv` dataset.

## Limitations

- The dataset is relatively small, containing 395 records.
- Predictions are based on historical data and may not generalize to every student.
- The predicted grade is an estimate, not a guaranteed result.
- The model should not be used to make important decisions about individual students.

## Future Improvements

- Develop a graphical user interface.
- Add more data visualizations.
- Experiment with additional machine learning algorithms.
- Improve model performance through hyperparameter tuning.
- Develop a web application for making predictions.

## Acknowledgements

- **Dataset:** UCI Machine Learning Repository — Student Performance.
- **Machine Learning:** Scikit-learn.
- **Testing:** Pytest.

---

*This project was developed for educational purposes to explore machine learning, regression algorithms, software testing and Python application development.*
                    Akorun