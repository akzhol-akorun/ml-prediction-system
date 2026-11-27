import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import joblib

df = pd.read_csv("data/student-mat.csv", sep=";")

print(df.shape)
print(df.head())
print(df.columns.tolist())
print(df.info())
print(df.isnull().sum())
print(df["G3"].describe())
print(df["G3"].value_counts().sort_index())
print(df[["G1", "G2", "G3"]].corr())

# Main numbers
early_features = ["studytime", "failures", "absences"]
late_features = ["studytime", "failures", "absences", "G1", "G2"]

X_early = df[early_features]
X_late = df[late_features]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X_late, y, test_size = 0.2, random_state = 42
)

lr_model = LinearRegression()
lr_scores = cross_val_score(
    lr_model,
    X_train,
    y_train,
    cv=5,
    scoring = "neg_mean_absolute_error"
)

rf_model = RandomForestRegressor(
    n_estimators = 100,
    max_depth = 5,
    random_state = 42
)
rf_scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv = 5,
    scoring = "neg_mean_absolute_error"
)
dt_model = DecisionTreeRegressor(
    max_depth = 3,
    random_state = 42
)
dt_scores = cross_val_score(
    dt_model,
    X_train,
    y_train,
    cv = 5,
    scoring = "neg_mean_absolute_error"
)

lr_mae_scores = -lr_scores
rf_mae_scores = -rf_scores
dt_mae_scores = -dt_scores
print("Cross validation MAE scores:", lr_mae_scores)
print("Average CV MAE:", lr_mae_scores.mean())
print("Random Forest MAE scores:", rf_mae_scores)
print("Average RF MAE:", rf_mae_scores.mean())
print("Decision Tree MAE scores:", dt_mae_scores)
print("Average DT MAE:", dt_mae_scores.mean())

print("Early features:", X_early.shape)
print("Late features:", X_late.shape)
print("Target:", y.shape)

# Early prediction
X_train_early, X_test_early, y_train_early, y_test_early = train_test_split(
    X_early, y, test_size = 0.2, random_state = 42
)
early_model = LinearRegression()
early_model.fit(X_train_early, y_train_early)
early_prediction = early_model.predict(X_test_early)
early_mae = mean_absolute_error(y_test_early, early_prediction)
early_mse = mean_squared_error(y_test, early_prediction)
early_rmse = early_mse ** 0.5
early_r2 = r2_score(y_test_early, early_prediction)

print("Early predictions:", early_prediction[:10])
print("Actual grades:", y_test_early.iloc[:10].tolist())
print(f"Mean Absolute Error: {early_mae:.2f}")
print(f"RMSE: {early_rmse:.2f}")
print(f"R^2: {early_r2:.2f}")

# Late prediction
late_model = LinearRegression()
late_model.fit(X_train, y_train)
late_prediction = late_model.predict(X_test)
late_mae = mean_absolute_error(y_test, late_prediction)
late_mse = mean_squared_error(y_test, late_prediction)
late_rmse = late_mse ** 0.5
late_r2 = r2_score(y_test, late_prediction)

print("Late predictions:", late_prediction[:10])
print("Actual grades:", y_test.iloc[:10].tolist())
print(f"Mean Absolute Error: {late_mae:.2f}")
print(f"RMSE: {late_rmse:.2f}")
print(f"R^2: {late_r2:.2f}")

# Tree Models
Dec_model = DecisionTreeRegressor(
    max_depth = 3,
    random_state = 42
)
Dec_model.fit(X_train, y_train)
Dec_prediction = Dec_model.predict(X_test)
Dec_mae = mean_absolute_error(y_test, Dec_prediction)
print(f"Decision Tree Model MAE: {Dec_mae:.2f}")

Ran_model = RandomForestRegressor(
    n_estimators=100,
    max_depth = 5,
    random_state = 42
)
Ran_model.fit(X_train, y_train)
Ran_prediction = Ran_model.predict(X_test)
Ran_mae = mean_absolute_error(y_test, Ran_prediction)
print(f"Random Forest Model MAE: {Ran_mae:.2f}")

joblib.dump(Ran_model, "models/random_forest_model.pkl")
print("Random Forest model saved successfully!")

# Comparison
comp_mae = early_mae - late_mae
comp_rmse = early_rmse - late_rmse
comp_r2 = early_r2 - late_r2
print("Comparison:")
print(f"Early MAE: {early_mae:.2f} | Late MAE: {late_mae:.2f} | Decision Tree MAE: {Dec_mae:.2f} | Random Forest MAE: {Ran_mae:.2f}")
print(f"Difference: {comp_mae:.2f}")
print(f"Early RMSE: {early_rmse:.2f} | Late RMSE: {late_rmse:.2f}")
print(f"Difference: {comp_rmse:.2f}")
print(f"Early R^2: {early_r2:.2f} | Late R^2: {late_r2:.2f}")
print(f"Difference: {comp_r2:.2f}")

# Bar chart MAE
models = ["Early Model", "Late Model"]
mae_values = [early_mae, late_mae]
bars = plt.bar(models, mae_values)
plt.bar_label(bars, fmt = "%.2f", padding = 3)
plt.title("MAE Comparison: Early vs Late Model")
plt.xlabel("Model")
plt.ylabel("Mean Absolute Error")
plt.savefig("reports/mae_comparison.png", dpi = 300, bbox_inches = "tight")
plt.show()

# Bar chart RMSE
plt.figure()
models = ["Early Model", "Late Model"]
rmse_values = [early_rmse, late_rmse]
rmse_bars = plt.bar(models, rmse_values)
plt.bar_label(rmse_bars, fmt = "%.2f", padding = 3)
plt.title("RMSE Comparison: Early vs Late Model")
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.savefig("reports/rmse_comparison.png", dpi = 300, bbox_inches = "tight")
plt.show()

# Bar chart R^2
plt.figure()
models = ["Early Model", "Late Model"]
r2_values = [early_r2, late_r2]
r2_bars = plt.bar(models, r2_values)
plt.bar_label(r2_bars, fmt = "%.2f", padding = 3)
plt.title(r"$R^2$ Comparison: Early vs Late Model")
plt.xlabel("Model")
plt.ylabel("R^2 Score")
plt.savefig("reports/r2_comparison.png", dpi = 300, bbox_inches = "tight")
plt.show()

# Creating mini table
lr_results = pd.DataFrame({
    "Fold": [1, 2, 3, 4, 5],
    "MAE": lr_mae_scores
})
rf_results = pd.DataFrame({
    "Fold": [1, 2, 3, 4, 5],
    "MAE": rf_mae_scores
})
dt_results = pd.DataFrame({
    "Fold": [1, 2, 3, 4, 5],
    "MAE": dt_mae_scores
})
algorithm_results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "Decision Tree"],
    "Average CV MAE": [lr_mae_scores.mean(), rf_mae_scores.mean(), dt_mae_scores.mean()]
})

results = pd.DataFrame({
    "Model": ["Early Model", "Late Model"],
    "MAE": [early_mae, late_mae],
    "RMSE": [early_rmse, late_rmse], 
    "R^2": [early_r2, late_r2]
})
print(results.round(2))
print("LR results:")
print(lr_results.round(2))
print("RF results:")
print(rf_results.round(2))
print("DT results:")
print(dt_results.round(2))
print(algorithm_results.round(2))
lr_results.to_csv("reports/cross_val_results.csv", index = False)
rf_results.to_csv("reports/random_forest_results.csv", index = False)
dt_results.to_csv("reports/decision_tree_results.csv", index = False)
algorithm_results.to_csv("reports/algorithm_results.csv", index = False)
results.to_csv("reports/model_comparison.csv", index = False)
print("Model comparison report saved Keremettei!")
