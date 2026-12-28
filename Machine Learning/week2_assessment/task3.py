import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.cluster import KMeans

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\n========== TASK 3 ==========")

file_name = "WA_Fn-UseC_-Telco-Customer-churn.csv"

if not os.path.exists(file_name):
    raise FileNotFoundError(
        f"{file_name} not found. Place the CSV file "
        "in the same folder as task3.py"
    )

df = pd.read_csv(file_name)

df.columns = df.columns.str.strip()

print("\nDataset Loaded Successfully")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())


# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Remove duplicate rows
df = df.drop_duplicates()

# Remove Customer ID
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# ==========================================
# 2. PREPROCESSING
# ==========================================

def create_preprocessor(data):

    numeric_columns = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


# ==========================================
# REQUIREMENT 1
# FOUR CLASSIFIERS INSIDE PIPELINES
# ==========================================

print("\n========== REQUIREMENT 1 ==========")

X = df.drop(columns=["Churn"])
y = df["Churn"]

# Convert target into 0 and 1
y = y.map({"No": 0, "Yes": 1})

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

preprocessor = create_preprocessor(X_train)

# Logistic Regression Pipeline
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

lr_pipeline.fit(X_train, y_train)

lr_predictions = lr_pipeline.predict(X_val)

lr_score = accuracy_score(y_val, lr_predictions)

print("\nLogistic Regression Validation Score:",
      round(lr_score, 4))


# Decision Tree Pipeline
dt_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ))
])

dt_pipeline.fit(X_train, y_train)

dt_predictions = dt_pipeline.predict(X_val)

dt_score = accuracy_score(y_val, dt_predictions)

print("\nDecision Tree Validation Score:",
      round(dt_score, 4))


# Random Forest Pipeline with OOB Score
rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        oob_score=True,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ))
])

rf_pipeline.fit(X_train, y_train)

rf_predictions = rf_pipeline.predict(X_val)

rf_score = accuracy_score(y_val, rf_predictions)

rf_oob = rf_pipeline.named_steps[
    "classifier"
].oob_score_

print("\nRandom Forest Validation Score:",
      round(rf_score, 4))

print("Random Forest OOB Score:",
      round(rf_oob, 4))


# XGBoost with Early Stopping
xgb_preprocessor = create_preprocessor(X_train)

X_train_xgb = xgb_preprocessor.fit_transform(X_train)
X_val_xgb = xgb_preprocessor.transform(X_val)

xgb_pipeline = Pipeline([
    ("preprocessor", "passthrough"),
    ("classifier", XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1
    ))
])

xgb_pipeline.fit(
    X_train_xgb,
    y_train,
    classifier__eval_set=[
        (X_val_xgb, y_val)
    ],
    classifier__verbose=False
)

xgb_predictions = xgb_pipeline.predict(X_val_xgb)

xgb_score = accuracy_score(y_val, xgb_predictions)

print("\nXGBoost Validation Score:",
      round(xgb_score, 4))


# Validation Results Table
results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Validation Score": [
        lr_score,
        dt_score,
        rf_score,
        xgb_score
    ]
})

print("\nClassification Results:")
print(results.to_string(index=False))


# ==========================================
# REQUIREMENT 2
# PREDICT_PROBA AND PREDICT COMPARISON
# ==========================================

print("\n========== REQUIREMENT 2 ==========")

probabilities = lr_pipeline.predict_proba(X_val.iloc[:5])

predictions = lr_pipeline.predict(X_val.iloc[:5])

probability_table = pd.DataFrame({
    "Actual": y_val.iloc[:5].values,
    "Predicted": predictions,
    "Probability_No": probabilities[:, 0],
    "Probability_Yes": probabilities[:, 1]
})

print("\nLogistic Regression Prediction Comparison:")
print(probability_table.to_string(index=False))


# ==========================================
# REQUIREMENT 3
# TOP 5 IMPORTANT FEATURES
# ==========================================

print("\n========== REQUIREMENT 3 ==========")

feature_names = xgb_preprocessor.get_feature_names_out()

# Random Forest feature importance
rf_model = rf_pipeline.named_steps["classifier"]

rf_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

print("\nTop 5 Random Forest Features:")
print(
    rf_importance.sort_values(
        by="Importance", ascending=False
    ).head(5).to_string(index=False)
)


# XGBoost feature importance
xgb_model = xgb_pipeline.named_steps["classifier"]

xgb_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_model.feature_importances_
})

print("\nTop 5 XGBoost Features:")
print(
    xgb_importance.sort_values(
        by="Importance", ascending=False
    ).head(5).to_string(index=False)
)


# ==========================================
# REQUIREMENT 4
# LINEAR REGRESSION, RIDGE AND LASSO
# ==========================================

print("\n========== REQUIREMENT 4 ==========")

regression_df = df.dropna(
    subset=["TotalCharges"]
).copy()

X_reg = regression_df.drop(
    columns=["TotalCharges", "Churn"]
)

y_reg = regression_df["TotalCharges"]

X_reg_train, X_reg_val, y_reg_train, y_reg_val = (
    train_test_split(
        X_reg,
        y_reg,
        test_size=0.2,
        random_state=42
    )
)

reg_preprocessor = create_preprocessor(X_reg_train)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

regression_results = []

lasso_zero_count = 0

for model_name, model in reg_models.items():

    reg_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_reg_train)),
        ("model", model)
    ])

    reg_pipeline.fit(X_reg_train, y_reg_train)

    score = reg_pipeline.score(
        X_reg_val, y_reg_val
    )

    coefficients = reg_pipeline.named_steps[
        "model"
    ].coef_

    if model_name == "Lasso":
        lasso_zero_count = int(
            np.sum(np.isclose(coefficients, 0))
        )

    regression_results.append({
        "Model": model_name,
        "Validation R2 Score": score
    })

    print(f"\n{model_name}")
    print("Validation R2 Score:", round(score, 4))
    print("First 10 Coefficients:")
    print(np.round(coefficients[:10], 4))

print("\nRegression Comparison:")
print(
    pd.DataFrame(regression_results).to_string(
        index=False
    )
)

print("\nLasso Zero Coefficients Count:",
      lasso_zero_count)


# ==========================================
# REQUIREMENT 5
# K-MEANS CLUSTERING K = 2 TO 8
# ==========================================

print("\n========== REQUIREMENT 5 ==========")

cluster_columns = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

cluster_data = df[cluster_columns].copy()

cluster_data = cluster_data.fillna(
    cluster_data.median()
)

cluster_scaler = StandardScaler()

scaled_data = cluster_scaler.fit_transform(
    cluster_data
)

inertia_values = []
silhouette_values = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    inertia_values.append(kmeans.inertia_)

    silhouette = silhouette_score(
        scaled_data,
        labels
    )

    silhouette_values.append(silhouette)

    print(
        f"K = {k}, "
        f"Inertia = {kmeans.inertia_:.2f}, "
        f"Silhouette Score = {silhouette:.4f}"
    )


# Elbow and Silhouette Plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(
    range(2, 9),
    inertia_values,
    marker="o"
)

axes[0].set_title("K-Means Elbow Curve")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")
axes[0].grid(True)

axes[1].plot(
    range(2, 9),
    silhouette_values,
    marker="o"
)

axes[1].set_title("Silhouette Scores")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(True)

plt.tight_layout()

plt.savefig("task3_kmeans_plots.png")

plt.show()


# Choose K with the highest silhouette score
best_k = list(range(2, 9))[
    int(np.argmax(silhouette_values))
]

print("\nBest K:", best_k)

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_kmeans.fit_predict(
    scaled_data
)

print("\nCluster Segment Description:")

print(
    df.groupby("Cluster")[
        cluster_columns
    ].mean().round(2)
)

print("\nCluster Counts:")
print(df["Cluster"].value_counts().sort_index())


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n========== TASK 3 COMPLETED ==========")

print("\nClassification Model Results:")
print(results.to_string(index=False))

print("\nRegression Model Results:")
print(
    pd.DataFrame(regression_results).to_string(
        index=False
    )
)

print("\nElbow and Silhouette plot saved as:")
print("task3_kmeans_plots.png")

print("\nAll 5 Requirements Completed Successfully!")
