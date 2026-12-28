import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.dummy import DummyRegressor

from xgboost import XGBClassifier


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n========== TASK 4: EVALUATION AND TUNING ==========\n")

base_folder = Path(__file__).resolve().parent

possible_files = [
    base_folder / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    base_folder / "day5" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    base_folder.parent / "day5" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
]

csv_file = next((p for p in possible_files if p.exists()), None)

if csv_file is None:
    raise FileNotFoundError(
        "Telco Customer Churn CSV file not found. "
        "Place the CSV in the same folder as task4.py "
        "or inside the day5 folder."
    )

df = pd.read_csv(csv_file)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 2. DATA PREPROCESSING AND FEATURE ENGINEERING
# ============================================================

df.columns = df.columns.str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Convert target into numeric values
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

df = df.dropna(subset=["Churn"])

# Feature engineering
df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Medium", "Long", "Very Long"]
)

df["spend_per_month"] = (
    df["TotalCharges"] / df["tenure"].replace(0, np.nan)
)

service_columns = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

available_services = [
    col for col in service_columns if col in df.columns
]

df["total_services"] = (
    df[available_services]
    .apply(lambda row: row.isin(["Yes"]).sum(), axis=1)
)

df["has_internet"] = (
    df["InternetService"].apply(
        lambda x: 0 if x == "No" else 1
    )
)

df["contract_month_to_month"] = (
    df["Contract"].apply(
        lambda x: 1 if x == "Month-to-month" else 0
    )
)

# Remove customer ID
df = df.drop(columns=["customerID"], errors="ignore")

print("\nPreprocessing completed!")
print("Churn distribution:")
print(df["Churn"].value_counts())


# ============================================================
# 3. CLASSIFICATION DATA SPLIT
# ============================================================

X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

# Final test set is kept separate
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Validation data for model comparison and tuning
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Final test samples:", len(X_test))


# ============================================================
# 4. PREPROCESSING PIPELINE
# ============================================================

numeric_features = X_train.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# ============================================================
# 5. INITIAL CLASSIFICATION MODELS
# ============================================================

class_weight = "balanced"

lr_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight=class_weight,
        random_state=42
    ))
])

rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", RandomForestClassifier(
        random_state=42,
        class_weight=class_weight,
        n_jobs=-1
    ))
])

positive_count = (y_train == 1).sum()
negative_count = (y_train == 0).sum()

xgb_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=negative_count / positive_count,
        n_jobs=-1
    ))
])


# ============================================================
# 6. GRID SEARCH CV - RANDOM FOREST
# ============================================================

print("\n========== RANDOM FOREST GRID SEARCH ==========\n")

rf_parameters = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [10, 20, None],
    "model__min_samples_split": [2, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    scoring="f1",
    cv=3,
    n_jobs=-1,
    verbose=1
)

rf_search.fit(X_train, y_train)

best_rf = rf_search.best_estimator_

print("\nRandom Forest Best Parameters:")
print(rf_search.best_params_)

print("Random Forest Best CV F1 Score:")
print(round(rf_search.best_score_, 4))


# ============================================================
# 7. RANDOMIZED SEARCH CV - XGBOOST
# ============================================================

print("\n========== XGBOOST RANDOMIZED SEARCH ==========\n")

xgb_parameters = {
    "model__n_estimators": [100, 150, 200, 250],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 1.0]
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_parameters,
    n_iter=15,
    scoring="f1",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

xgb_search.fit(X_train, y_train)

best_xgb = xgb_search.best_estimator_

print("\nXGBoost Best Parameters:")
print(xgb_search.best_params_)

print("XGBoost Best CV F1 Score:")
print(round(xgb_search.best_score_, 4))


# ============================================================
# 8. TRAIN THREE CLASSIFIERS
# ============================================================

models = {
    "Logistic Regression": lr_pipeline,
    "Random Forest": best_rf,
    "XGBoost": best_xgb
}

print("\n========== CLASSIFICATION METRICS ==========\n")

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    cm = confusion_matrix(y_val, predictions)

    auc = roc_auc_score(y_val, probabilities)

    results[name] = {
        "model": model,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "probabilities": probabilities
    }

    print("\nModel:", name)
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))

    print("\nConfusion Matrix:")
    print(cm)


# ============================================================
# 9. WHY ACCURACY MISLEADS IN IMBALANCED DATA
# ============================================================

print("\n========== ACCURACY EXPLANATION ==========\n")

print(
    "Accuracy can be misleading when classes are imbalanced. "
    "If most customers belong to the No Churn class, a model "
    "can predict No Churn for almost everyone and still get "
    "high accuracy. However, it may fail to identify customers "
    "who actually churn. Therefore, Precision, Recall, F1 Score "
    "and Confusion Matrix are also important."
)


# ============================================================
# 10. ROC CURVES OF THREE MODELS IN ONE CHART
# ============================================================

print("\n========== ROC CURVE AND AUC ==========\n")

plt.figure(figsize=(9, 7))

for name, result in results.items():

    fpr, tpr, thresholds = roc_curve(
        y_val,
        result["probabilities"]
    )

    auc = result["auc"]

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Three Classification Models")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("task4_roc_curves.png")
plt.show()


# ============================================================
# 11. BEST MODEL SELECTION
# ============================================================

best_model_name = max(
    results,
    key=lambda name: results[name]["f1"]
)

best_model = results[best_model_name]["model"]

print("\n========== BEST MODEL ==========\n")

print("Best Model:", best_model_name)
print("Best Validation F1:",
      round(results[best_model_name]["f1"], 4))


# ============================================================
# 12. DECISION THRESHOLD - AT LEAST 75% RECALL
# ============================================================

print("\n========== DECISION THRESHOLD ==========\n")

best_probabilities = results[
    best_model_name
]["probabilities"]

threshold_values = np.unique(
    np.concatenate((
        [0.0, 1.0],
        best_probabilities
    ))
)

valid_thresholds = []

for threshold in threshold_values:

    threshold_predictions = (
        best_probabilities >= threshold
    ).astype(int)

    threshold_recall = recall_score(
        y_val,
        threshold_predictions,
        zero_division=0
    )

    threshold_precision = precision_score(
        y_val,
        threshold_predictions,
        zero_division=0
    )

    if threshold_recall >= 0.75:

        valid_thresholds.append((
            threshold,
            threshold_precision,
            threshold_recall
        ))

# Choose the highest precision among thresholds
# that achieve at least 75% recall
selected_threshold = max(
    valid_thresholds,
    key=lambda item: (item[1], item[2], item[0])
)

threshold = selected_threshold[0]
threshold_precision = selected_threshold[1]
threshold_recall = selected_threshold[2]

print("Selected Model:", best_model_name)
print("Decision Threshold:", round(threshold, 4))
print("Recall at Threshold:", round(threshold_recall, 4))
print("Precision at Threshold:", round(threshold_precision, 4))


# ============================================================
# 13. REGRESSION MODEL AND MEAN BASELINE
# ============================================================

print("\n========== REGRESSION EVALUATION ==========\n")

# MonthlyCharges is selected as the regression target.
# It is separate from the Churn classification target.

regression_df = df.dropna(subset=["MonthlyCharges"]).copy()

X_reg = regression_df.drop(
    columns=["MonthlyCharges", "Churn"],
    errors="ignore"
)

y_reg = regression_df["MonthlyCharges"]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

reg_numeric = X_reg_train.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

reg_categorical = X_reg_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


def create_regression_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, reg_numeric),
        ("categorical", categorical_pipeline, reg_categorical)
    ])


regression_model = Pipeline([
    ("preprocessor", create_regression_preprocessor()),
    ("model", RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    ))
])

# Train regression model
regression_model.fit(X_reg_train, y_reg_train)

reg_predictions = regression_model.predict(X_reg_test)

# Mean baseline
baseline_model = DummyRegressor(strategy="mean")

baseline_model.fit(X_reg_train, y_reg_train)

baseline_predictions = baseline_model.predict(X_reg_test)


def print_regression_metrics(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R-squared:", round(r2, 4))

    return mae, rmse, r2


model_metrics = print_regression_metrics(
    "Random Forest Regression",
    y_reg_test,
    reg_predictions
)

baseline_metrics = print_regression_metrics(
    "Mean Baseline",
    y_reg_test,
    baseline_predictions
)

print("\nRegression Comparison:")

print(
    "Regression MAE vs Baseline:",
    round(model_metrics[0], 4),
    "vs",
    round(baseline_metrics[0], 4)
)

print(
    "Regression RMSE vs Baseline:",
    round(model_metrics[1], 4),
    "vs",
    round(baseline_metrics[1], 4)
)

print(
    "Regression R2 vs Baseline:",
    round(model_metrics[2], 4),
    "vs",
    round(baseline_metrics[2], 4)
)


# ============================================================
# 14. FINAL TEST EVALUATION - SINGLE BEST CLASSIFIER
# ============================================================

print("\n========== FINAL TEST EVALUATION ==========\n")

# Refit only the selected best classifier on full training data
best_model.fit(X_train_full, y_train_full)

# Evaluate the selected classifier once on the held-out test set
final_predictions = best_model.predict(X_test)

final_accuracy = accuracy_score(y_test, final_predictions)

final_precision = precision_score(
    y_test,
    final_predictions,
    zero_division=0
)

final_recall = recall_score(
    y_test,
    final_predictions,
    zero_division=0
)

final_f1 = f1_score(
    y_test,
    final_predictions,
    zero_division=0
)

final_cm = confusion_matrix(y_test, final_predictions)

print("Final Best Model:", best_model_name)

print("Test Accuracy :", round(final_accuracy, 4))
print("Test Precision:", round(final_precision, 4))
print("Test Recall   :", round(final_recall, 4))
print("Test F1 Score :", round(final_f1, 4))

print("\nFinal Test Confusion Matrix:")
print(final_cm)

print("\nFinal Classification Report:")
print(
    classification_report(
        y_test,
        final_predictions,
        zero_division=0
    )
)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame([
    {
        "Model": name,
        "Accuracy": result["accuracy"],
        "Precision": result["precision"],
        "Recall": result["recall"],
        "F1 Score": result["f1"],
        "ROC AUC": result["auc"]
    }
    for name, result in results.items()
])

results_df.to_csv(
    "task4_classification_results.csv",
    index=False
)

print("\n========== TASK 4 COMPLETED ==========\n")

print("ROC chart saved: task4_roc_curves.png")
print("Classification results saved: task4_classification_results.csv")
print("All five requirements executed successfully!")
