
# ============================================================
# BIG DATA ML PIPELINE
# Animal-Related Accident Severity Prediction in Spain
# ============================================================
#
# Objective:
# Predict animal-related accident severity and analyze:
#   1. Most dangerous time periods
#   2. High-risk zones in Spain
#   3. Severity patterns
#
# This version includes:
#   - Custom severity target: SEVERITY_CLASS
#   - Fix for fully empty columns before imputation
#   - Removal of columns with >95% missing values
#   - Multiple ML classifiers
#   - Cross-validation
#   - Grid-search
#   - XGBoost
#   - Evaluation metrics
#   - Timing / performance metrics
#   - Plots and reports
#   - Optional Spark Big Data pipeline
#
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from xgboost import XGBClassifier

import joblib


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "all_years_combined_accidents_animals.xlsx"
OUTPUT_DIR = "animal_accident_bigdata_ml_outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Columns with too much missing data will be removed.
HIGH_MISSING_THRESHOLD = 0.95

# Columns with too many unique categories will be removed to avoid memory problems.
MAX_UNIQUE_VALUES = 300

Path(OUTPUT_DIR).mkdir(exist_ok=True)

sns.set_theme(style="darkgrid")
plt.rcParams["figure.figsize"] = (12, 6)


# ============================================================
# PROJECT METHOD DEFINITION
# ============================================================

print("\n" + "=" * 80)
print("PROJECT METHOD")
print("=" * 80)

print("""
Specific LM method used in this project:

LM-AAS: Large-scale Machine Learning for Animal Accident Severity

LM-AAS is a supervised classification methodology designed for animal-related
traffic accident severity prediction. It combines:

1. Big-data-ready preprocessing
   - Automatic column handling
   - Missing-value treatment
   - Empty-column removal
   - High-missing-column removal
   - Categorical encoding
   - Temporal feature extraction

2. Custom accident severity target
   - Fatal
   - Serious
   - Minor
   - Material Damage

3. Multi-model selection
   - Logistic Regression
   - SGD Linear Classifier
   - Decision Tree
   - Random Forest
   - Extra Trees
   - Gaussian Naive Bayes
   - XGBoost

4. Model selection strategy
   - Stratified train/test split
   - Stratified K-fold cross-validation
   - Grid-search hyperparameter optimization

5. Evaluation layer
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion matrix
   - ROC-AUC when applicable
   - Training time
   - Prediction time
   - Cross-validation time

6. Decision-support outputs
   - Dangerous time periods
   - High-risk Spanish zones
   - Feature importance
   - Model comparison plots
""")


# ============================================================
# LOAD DATA
# ============================================================

start_global = time.perf_counter()

print("\nLoading dataset...")

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
        "Place this script in the same folder as the Excel dataset."
    )

df = pd.read_excel(DATA_FILE)

print("\nDataset loaded successfully.")
print(f"Shape: {df.shape}")
print("\nColumns:")
print(df.columns.tolist())

df_original = df.copy()


# ============================================================
# BASIC DATA REPORT
# ============================================================

print("\n" + "=" * 80)
print("DATASET BASIC INFORMATION")
print("=" * 80)

print("\nFirst rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
missing_values = df.isna().sum().sort_values(ascending=False)
print(missing_values)

missing_values.to_csv(f"{OUTPUT_DIR}/missing_values_report.csv")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def detect_column(possible_keywords):
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in possible_keywords):
            return col
    return None


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{filename}", dpi=300)
    plt.close()


# ============================================================
# COLUMN DETECTION
# ============================================================

date_col = detect_column([
    "date", "fecha", "data"
])

time_col = detect_column([
    "time", "hour", "hora"
])

zone_col = detect_column([
    "province", "provincia", "municipio", "location",
    "zona", "comunidad", "road", "carretera"
])

animal_col = detect_column([
    "animal", "species", "especie", "fauna"
])

print("\n" + "=" * 80)
print("AUTOMATIC COLUMN DETECTION")
print("=" * 80)

print("Detected date column:", date_col)
print("Detected time column:", time_col)
print("Detected zone column:", zone_col)
print("Detected animal column:", animal_col)


# ============================================================
# CUSTOM TARGET CREATION: SEVERITY_CLASS
# ============================================================

print("\n" + "=" * 80)
print("CREATING CUSTOM SEVERITY TARGET")
print("=" * 80)

# Preferred severity source columns in your dataset:
# TOTAL_MU24H = deaths within 24h
# TOTAL_HG24H = seriously injured within 24h
# TOTAL_HL24H = slightly injured within 24h
#
# If your dataset does not have those columns, the script tries the 30-day versions.

fatal_cols = ["TOTAL_MU24H", "TOTAL_MU30DF_TRAFFIC_SOURCE", "TOTAL_MU30DF_ANIMAL_SOURCE"]
serious_cols = ["TOTAL_HG24H", "TOTAL_HG30DF_TRAFFIC_SOURCE", "TOTAL_HG30DF_ANIMAL_SOURCE"]
minor_cols = ["TOTAL_HL24H", "TOTAL_HL30DF_TRAFFIC_SOURCE", "TOTAL_HL30DF_ANIMAL_SOURCE"]

def first_existing_column(possible_cols):
    for c in possible_cols:
        if c in df.columns:
            return c
    return None

fatal_col = first_existing_column(fatal_cols)
serious_col = first_existing_column(serious_cols)
minor_col = first_existing_column(minor_cols)

print("Fatality column used:", fatal_col)
print("Serious injury column used:", serious_col)
print("Minor injury column used:", minor_col)

if fatal_col is None or serious_col is None or minor_col is None:
    raise ValueError(
        "Could not create SEVERITY_CLASS because fatal/serious/minor injury columns were not found.\n"
        "Check your column names and update fatal_cols, serious_cols, and minor_cols."
    )

for c in [fatal_col, serious_col, minor_col]:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

def severity_class(row):
    if row[fatal_col] > 0:
        return "Fatal"
    elif row[serious_col] > 0:
        return "Serious"
    elif row[minor_col] > 0:
        return "Minor"
    else:
        return "Material Damage"

df["SEVERITY_CLASS"] = df.apply(severity_class, axis=1)
severity_col = "SEVERITY_CLASS"

print("\nTarget distribution:")
print(df[severity_col].value_counts())

df[severity_col].value_counts().to_csv(f"{OUTPUT_DIR}/target_severity_distribution.csv")


# ============================================================
# FEATURE ENGINEERING
# ============================================================

print("\nCreating temporal and risk features...")

if date_col is not None:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["year_from_date"] = df[date_col].dt.year
    df["month_from_date"] = df[date_col].dt.month
    df["day_from_date"] = df[date_col].dt.day
    df["weekday_from_date"] = df[date_col].dt.day_name()
    df["quarter_from_date"] = df[date_col].dt.quarter
    df["is_weekend"] = df["weekday_from_date"].isin(["Saturday", "Sunday"]).astype(int)

if time_col is not None:
    parsed_time = pd.to_datetime(df[time_col].astype(str), errors="coerce")
    df["hour_numeric"] = parsed_time.dt.hour

    # If parsing failed because the hour is already numeric, try numeric conversion.
    if df["hour_numeric"].isna().mean() > 0.90:
        df["hour_numeric"] = pd.to_numeric(df[time_col], errors="coerce")

    def time_period(hour):
        if pd.isna(hour):
            return "Unknown"
        if 0 <= hour < 6:
            return "Night"
        if 6 <= hour < 12:
            return "Morning"
        if 12 <= hour < 18:
            return "Afternoon"
        return "Evening"

    df["time_period"] = df["hour_numeric"].apply(time_period)

else:
    df["time_period"] = "Unknown"


# ============================================================
# EXPLORATORY ANALYSIS PLOTS
# ============================================================

print("\nGenerating exploratory plots...")

# Severity distribution
plt.figure(figsize=(12, 6))
severity_counts = df[severity_col].astype(str).value_counts()
sns.barplot(x=severity_counts.index, y=severity_counts.values, palette="Reds_r")
plt.title("Animal-Related Accident Severity Distribution", fontsize=16)
plt.xlabel("Severity")
plt.ylabel("Number of accidents")
plt.xticks(rotation=45)
save_plot("01_severity_distribution.png")

# Dangerous time periods
if "time_period" in df.columns:
    plt.figure(figsize=(10, 6))
    period_counts = df["time_period"].value_counts()
    sns.barplot(x=period_counts.index, y=period_counts.values, palette="viridis")
    plt.title("Most Dangerous Time Periods", fontsize=16)
    plt.xlabel("Time period")
    plt.ylabel("Number of animal accidents")
    save_plot("02_most_dangerous_time_periods.png")

# Hour distribution
if "hour_numeric" in df.columns:
    plt.figure(figsize=(12, 6))
    sns.histplot(df["hour_numeric"].dropna(), bins=24, kde=True, color="darkorange")
    plt.title("Animal Accident Distribution by Hour", fontsize=16)
    plt.xlabel("Hour of day")
    plt.ylabel("Accident count")
    save_plot("03_hour_distribution.png")

# High-risk zones
if zone_col is not None:
    top_zones = df[zone_col].astype(str).value_counts().head(20)
    top_zones.to_csv(f"{OUTPUT_DIR}/top_high_risk_zones.csv")

    plt.figure(figsize=(14, 8))
    sns.barplot(x=top_zones.values, y=top_zones.index, palette="magma")
    plt.title("Top High-Risk Zones in Spain", fontsize=16)
    plt.xlabel("Number of accidents")
    plt.ylabel("Zone")
    save_plot("04_high_risk_zones_spain.png")

# Monthly pattern
if "month_from_date" in df.columns:
    monthly = df["month_from_date"].value_counts().sort_index()
    plt.figure(figsize=(12, 6))
    sns.lineplot(x=monthly.index, y=monthly.values, marker="o", linewidth=3)
    plt.title("Monthly Animal Accident Trend", fontsize=16)
    plt.xlabel("Month")
    plt.ylabel("Accident count")
    plt.xticks(range(1, 13))
    save_plot("05_monthly_trend.png")

# Severity by time period
if "time_period" in df.columns:
    plt.figure(figsize=(12, 6))
    sns.countplot(
        data=df,
        x="time_period",
        hue=severity_col,
        palette="Set2"
    )
    plt.title("Severity by Time Period", fontsize=16)
    plt.xlabel("Time period")
    plt.ylabel("Accident count")
    plt.legend(title="Severity", bbox_to_anchor=(1.05, 1), loc="upper left")
    save_plot("06_severity_by_time_period.png")


# ============================================================
# MACHINE LEARNING DATASET PREPARATION
# ============================================================

print("\n" + "=" * 80)
print("PREPARING MACHINE LEARNING DATASET")
print("=" * 80)

df_ml = df.copy()
df_ml = df_ml.dropna(subset=[severity_col])

target_encoder = LabelEncoder()
df_ml["target"] = target_encoder.fit_transform(df_ml[severity_col].astype(str))

target_mapping = pd.DataFrame({
    "severity_original_label": target_encoder.classes_,
    "encoded_label": range(len(target_encoder.classes_))
})

target_mapping.to_csv(f"{OUTPUT_DIR}/target_label_mapping.csv", index=False)

# Do NOT use the injury columns used to define the target as predictors.
# Otherwise, the model cheats because it directly sees the answer.
leakage_cols = [
    severity_col,
    "target",
    fatal_col,
    serious_col,
    minor_col,
    "TOTAL_VICTIMAS_24H",
    "TOTAL_VICTIMAS_30DF",
    "TOTAL_MU24H",
    "TOTAL_HG24H",
    "TOTAL_HL24H",
    "TOTAL_MU30DF_TRAFFIC_SOURCE",
    "TOTAL_HG30DF_TRAFFIC_SOURCE",
    "TOTAL_HL30DF_TRAFFIC_SOURCE",
    "TOTAL_MU30DF_ANIMAL_SOURCE",
    "TOTAL_HG30DF_ANIMAL_SOURCE",
    "TOTAL_HL30DF_ANIMAL_SOURCE"
]

# Also remove raw date columns after extracting features.
if date_col is not None:
    leakage_cols.append(date_col)

X = df_ml.drop(columns=[c for c in leakage_cols if c in df_ml.columns])
y = df_ml["target"]

print("Initial X shape:", X.shape)

# ------------------------------------------------------------
# Remove fully empty columns
# ------------------------------------------------------------

empty_cols = X.columns[X.isnull().all()].tolist()

print("\nFully empty columns removed:")
print(empty_cols)

X = X.drop(columns=empty_cols)

# ------------------------------------------------------------
# Remove columns with more than 95% missing values
# ------------------------------------------------------------

missing_ratio = X.isnull().mean()
high_missing_cols = missing_ratio[missing_ratio > HIGH_MISSING_THRESHOLD].index.tolist()

print(f"\nColumns removed due to >{int(HIGH_MISSING_THRESHOLD * 100)}% missing values:")
print(high_missing_cols)

X = X.drop(columns=high_missing_cols)

# ------------------------------------------------------------
# Remove high-cardinality columns
# ------------------------------------------------------------

valid_columns = []

for col in X.columns:
    nunique = X[col].nunique(dropna=True)
    if nunique <= MAX_UNIQUE_VALUES:
        valid_columns.append(col)

removed_high_cardinality = [c for c in X.columns if c not in valid_columns]

print(f"\nColumns removed due to more than {MAX_UNIQUE_VALUES} unique values:")
print(removed_high_cardinality)

X = X[valid_columns]

# ------------------------------------------------------------
# Handle categorical and numeric data
# ------------------------------------------------------------

categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

for col in categorical_cols:
    X[col] = X[col].astype(str).fillna("Unknown")

for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Label encode categorical columns
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# ------------------------------------------------------------
# Impute missing values safely
# ------------------------------------------------------------

# This is the important fix:
# after removing fully empty columns, the imputer no longer changes the number of columns.
imputer = SimpleImputer(strategy="most_frequent")

X_imputed = imputer.fit_transform(X)

X = pd.DataFrame(
    X_imputed,
    columns=X.columns,
    index=X.index
)

print("\nFinal ML feature matrix shape:", X.shape)
print("Number of classes:", len(target_encoder.classes_))
print("Classes:", list(target_encoder.classes_))

pd.DataFrame({
    "feature": X.columns
}).to_csv(f"{OUTPUT_DIR}/features_used_for_model.csv", index=False)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTrain/test split:")
print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])


# ============================================================
# MODELS TESTED
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "SGD Linear Classifier": SGDClassifier(
        loss="log_loss",
        penalty="l2",
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gaussian Naive Bayes": GaussianNB(),

    "XGBoost": XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# ============================================================
# CROSS-VALIDATION + HOLDOUT EVALUATION
# ============================================================

print("\n" + "=" * 80)
print("MODEL SELECTION: CROSS-VALIDATION + HOLDOUT EVALUATION")
print("=" * 80)

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision_weighted": "precision_weighted",
    "recall_weighted": "recall_weighted",
    "f1_weighted": "f1_weighted"
}

all_results = {}
predictions_by_model = {}

for model_name, model in models.items():

    print(f"\nTraining and evaluating: {model_name}")
    print("-" * 70)

    cv_start = time.perf_counter()

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    cv_time = time.perf_counter() - cv_start

    train_start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - predict_start

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    auc_score = np.nan

    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)

            if len(target_encoder.classes_) == 2:
                auc_score = roc_auc_score(y_test, y_proba[:, 1])
            else:
                auc_score = roc_auc_score(
                    y_test,
                    y_proba,
                    multi_class="ovr",
                    average="weighted"
                )
        except Exception:
            auc_score = np.nan

    result = {
        "Model": model_name,

        "CV Accuracy Mean": np.mean(cv_results["test_accuracy"]),
        "CV Accuracy Std": np.std(cv_results["test_accuracy"]),

        "CV Precision Mean": np.mean(cv_results["test_precision_weighted"]),
        "CV Precision Std": np.std(cv_results["test_precision_weighted"]),

        "CV Recall Mean": np.mean(cv_results["test_recall_weighted"]),
        "CV Recall Std": np.std(cv_results["test_recall_weighted"]),

        "CV F1 Mean": np.mean(cv_results["test_f1_weighted"]),
        "CV F1 Std": np.std(cv_results["test_f1_weighted"]),

        "Holdout Accuracy": accuracy,
        "Holdout Precision": precision,
        "Holdout Recall": recall,
        "Holdout F1-score": f1,
        "Holdout ROC-AUC": auc_score,

        "CV Time Seconds": cv_time,
        "Training Time Seconds": train_time,
        "Prediction Time Seconds": predict_time
    }

    all_results[model_name] = result
    predictions_by_model[model_name] = y_pred

    print(f"CV F1 mean: {result['CV F1 Mean']:.4f}")
    print(f"Holdout Accuracy: {accuracy:.4f}")
    print(f"Holdout Precision: {precision:.4f}")
    print(f"Holdout Recall: {recall:.4f}")
    print(f"Holdout F1-score: {f1:.4f}")
    print(f"ROC-AUC: {auc_score}")
    print(f"Training time: {train_time:.4f} sec")
    print(f"Prediction time: {predict_time:.4f} sec")
    print(f"Cross-validation time: {cv_time:.4f} sec")

    report = classification_report(
        y_test,
        y_pred,
        target_names=target_encoder.classes_,
        zero_division=0
    )

    with open(f"{OUTPUT_DIR}/{model_name.replace(' ', '_')}_classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_encoder.classes_,
        yticklabels=target_encoder.classes_
    )
    plt.title(f"{model_name} - Confusion Matrix", fontsize=16)
    plt.xlabel("Predicted severity")
    plt.ylabel("Actual severity")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    save_plot(f"{model_name.replace(' ', '_')}_confusion_matrix.png")


results_df = pd.DataFrame(list(all_results.values()))
results_df = results_df.sort_values(by="Holdout F1-score", ascending=False)
results_df.to_csv(f"{OUTPUT_DIR}/model_selection_results.csv", index=False)

print("\n" + "=" * 80)
print("MODEL SELECTION RESULTS")
print("=" * 80)
print(results_df)


# ============================================================
# GRID SEARCH FOR XGBOOST
# ============================================================

print("\n" + "=" * 80)
print("GRID SEARCH HYPERPARAMETER OPTIMIZATION")
print("=" * 80)

# For a 100k+ row dataset, this grid is useful but not too huge.
# If it is slow, reduce the grid.

xgb_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0]
}

xgb_base = XGBClassifier(
    objective="multi:softprob",
    eval_metric="mlogloss",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

grid_start = time.perf_counter()

grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=xgb_grid,
    scoring="f1_weighted",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

grid_time = time.perf_counter() - grid_start

best_xgb = grid_search.best_estimator_

print("\nBest XGBoost parameters:")
print(grid_search.best_params_)

print(f"Best CV F1-score from grid search: {grid_search.best_score_:.4f}")
print(f"Grid-search time: {grid_time:.4f} sec")

pd.DataFrame(grid_search.cv_results_).to_csv(
    f"{OUTPUT_DIR}/xgboost_grid_search_results.csv",
    index=False
)


# ============================================================
# FINAL BEST MODEL EVALUATION
# ============================================================

print("\n" + "=" * 80)
print("FINAL MODEL EVALUATION: OPTIMIZED XGBOOST")
print("=" * 80)

final_train_start = time.perf_counter()
best_xgb.fit(X_train, y_train)
final_train_time = time.perf_counter() - final_train_start

final_pred_start = time.perf_counter()
final_pred = best_xgb.predict(X_test)
final_pred_time = time.perf_counter() - final_pred_start

final_accuracy = accuracy_score(y_test, final_pred)
final_precision = precision_score(y_test, final_pred, average="weighted", zero_division=0)
final_recall = recall_score(y_test, final_pred, average="weighted", zero_division=0)
final_f1 = f1_score(y_test, final_pred, average="weighted", zero_division=0)

final_auc = np.nan

try:
    final_proba = best_xgb.predict_proba(X_test)

    if len(target_encoder.classes_) == 2:
        final_auc = roc_auc_score(y_test, final_proba[:, 1])
    else:
        final_auc = roc_auc_score(
            y_test,
            final_proba,
            multi_class="ovr",
            average="weighted"
        )
except Exception:
    final_auc = np.nan

final_metrics = pd.DataFrame([{
    "Model": "Optimized XGBoost",
    "Accuracy": final_accuracy,
    "Precision": final_precision,
    "Recall": final_recall,
    "F1-score": final_f1,
    "ROC-AUC": final_auc,
    "Training Time Seconds": final_train_time,
    "Prediction Time Seconds": final_pred_time,
    "Grid Search Time Seconds": grid_time
}])

final_metrics.to_csv(f"{OUTPUT_DIR}/final_optimized_xgboost_metrics.csv", index=False)

print(final_metrics)

print("\nClassification report:")
final_report = classification_report(
    y_test,
    final_pred,
    target_names=target_encoder.classes_,
    zero_division=0
)

print(final_report)

with open(f"{OUTPUT_DIR}/final_optimized_xgboost_classification_report.txt", "w") as f:
    f.write(final_report)

# Final confusion matrix
final_cm = confusion_matrix(y_test, final_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    final_cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=target_encoder.classes_,
    yticklabels=target_encoder.classes_
)
plt.title("Optimized XGBoost - Final Confusion Matrix", fontsize=16)
plt.xlabel("Predicted severity")
plt.ylabel("Actual severity")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
save_plot("final_optimized_xgboost_confusion_matrix.png")


# ============================================================
# MODEL COMPARISON PLOTS
# ============================================================

print("\nGenerating model comparison plots...")

plot_metrics = [
    "Holdout Accuracy",
    "Holdout Precision",
    "Holdout Recall",
    "Holdout F1-score",
    "CV F1 Mean",
    "Training Time Seconds",
    "Prediction Time Seconds"
]

for metric in plot_metrics:
    plt.figure(figsize=(14, 7))

    ordered = results_df.sort_values(by=metric, ascending=False)

    sns.barplot(
        data=ordered,
        x=metric,
        y="Model",
        palette="coolwarm"
    )

    plt.title(f"Model Comparison - {metric}", fontsize=16)
    plt.xlabel(metric)
    plt.ylabel("Model")
    save_plot(f"comparison_{metric.replace(' ', '_').replace('-', '_')}.png")


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

if hasattr(best_xgb, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": best_xgb.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    importance_df.to_csv(f"{OUTPUT_DIR}/final_xgboost_feature_importance.csv", index=False)

    plt.figure(figsize=(14, 8))
    sns.barplot(
        data=importance_df.head(25),
        x="Importance",
        y="Feature",
        palette="inferno"
    )
    plt.title("Top 25 Features for Animal Accident Severity Prediction", fontsize=16)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    save_plot("final_xgboost_feature_importance.png")


# ============================================================
# PREDICTION OUTPUT
# ============================================================

predicted_labels = target_encoder.inverse_transform(final_pred)
actual_labels = target_encoder.inverse_transform(y_test)

prediction_output = X_test.copy()
prediction_output["actual_severity"] = actual_labels
prediction_output["predicted_severity"] = predicted_labels

prediction_output.to_csv(
    f"{OUTPUT_DIR}/test_set_predictions.csv",
    index=False
)


# ============================================================
# OPTIONAL SPARK BIG DATA PIPELINE
# ============================================================

spark_script = r"""
# ============================================================
# OPTIONAL SPARK / BIG DATA VERSION
# ============================================================
#
# Use this when the dataset becomes too large for pandas/sklearn.
#
# Save this as spark_animal_accident_pipeline.py and run with:
# spark-submit spark_animal_accident_pipeline.py
#
# Important:
# Spark ML works best with CSV or Parquet.
# Convert Excel to CSV first if needed.
# ============================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
import time

spark = SparkSession.builder \
    .appName("AnimalAccidentSeverityBigDataML") \
    .getOrCreate()

DATA_FILE = "all_years_combined_accidents_animals.csv"

df = spark.read.csv(DATA_FILE, header=True, inferSchema=True)

# Create target
df = df.withColumn(
    "SEVERITY_CLASS",
    when(col("TOTAL_MU24H") > 0, "Fatal")
    .when(col("TOTAL_HG24H") > 0, "Serious")
    .when(col("TOTAL_HL24H") > 0, "Minor")
    .otherwise("Material Damage")
)

target_col = "SEVERITY_CLASS"

# Leakage columns: remove columns that directly define the target
leakage_cols = [
    "SEVERITY_CLASS",
    "TOTAL_MU24H",
    "TOTAL_HG24H",
    "TOTAL_HL24H",
    "TOTAL_VICTIMAS_24H",
    "TOTAL_MU30DF_TRAFFIC_SOURCE",
    "TOTAL_HG30DF_TRAFFIC_SOURCE",
    "TOTAL_HL30DF_TRAFFIC_SOURCE",
    "TOTAL_MU30DF_ANIMAL_SOURCE",
    "TOTAL_HG30DF_ANIMAL_SOURCE",
    "TOTAL_HL30DF_ANIMAL_SOURCE"
]

feature_candidates = [c for c in df.columns if c not in leakage_cols]

categorical_cols = []
numeric_cols = []

for field in df.schema.fields:
    if field.name in feature_candidates:
        if str(field.dataType) == "StringType()":
            categorical_cols.append(field.name)
        else:
            numeric_cols.append(field.name)

indexers = [
    StringIndexer(inputCol=c, outputCol=c + "_indexed", handleInvalid="keep")
    for c in categorical_cols
]

label_indexer = StringIndexer(
    inputCol=target_col,
    outputCol="label",
    handleInvalid="keep"
)

feature_cols = numeric_cols + [c + "_indexed" for c in categorical_cols]

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="keep"
)

models = {
    "Spark Logistic Regression": LogisticRegression(
        labelCol="label",
        featuresCol="features",
        maxIter=50
    ),

    "Spark Random Forest": RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        numTrees=100
    ),

    "Spark GBT Classifier": GBTClassifier(
        labelCol="label",
        featuresCol="features",
        maxIter=50
    )
}

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

for model_name, classifier in models.items():

    start = time.perf_counter()

    pipeline = Pipeline(
        stages=[label_indexer] + indexers + [assembler, classifier]
    )

    fitted_model = pipeline.fit(train_df)

    train_time = time.perf_counter() - start

    pred_start = time.perf_counter()

    predictions = fitted_model.transform(test_df)

    prediction_time = time.perf_counter() - pred_start

    evaluator_accuracy = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )

    evaluator_f1 = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1"
    )

    evaluator_precision = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="weightedPrecision"
    )

    evaluator_recall = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="weightedRecall"
    )

    print("\\n", model_name)
    print("Accuracy:", evaluator_accuracy.evaluate(predictions))
    print("Precision:", evaluator_precision.evaluate(predictions))
    print("Recall:", evaluator_recall.evaluate(predictions))
    print("F1-score:", evaluator_f1.evaluate(predictions))
    print("Training time:", train_time)
    print("Prediction time:", prediction_time)

spark.stop()
"""

with open(f"{OUTPUT_DIR}/spark_big_data_optional_pipeline.py", "w") as f:
    f.write(spark_script)


# ============================================================
# SAVE OBJECTS
# ============================================================

joblib.dump(best_xgb, f"{OUTPUT_DIR}/optimized_xgboost_model.pkl")
joblib.dump(target_encoder, f"{OUTPUT_DIR}/target_encoder.pkl")
joblib.dump(encoders, f"{OUTPUT_DIR}/categorical_encoders.pkl")
joblib.dump(imputer, f"{OUTPUT_DIR}/imputer.pkl")


# ============================================================
# FINAL SUMMARY REPORT
# ============================================================

total_runtime = time.perf_counter() - start_global

summary_text = f"""
ANIMAL-RELATED ACCIDENT SEVERITY PREDICTION
BIG DATA ML PRELIMINARY RESULTS
============================================================

Dataset:
- File: {DATA_FILE}
- Original rows: {df_original.shape[0]}
- Original columns: {df_original.shape[1]}
- Rows after target cleaning: {df_ml.shape[0]}
- Features used: {X.shape[1]}
- Target variable: {severity_col}
- Target classes: {list(target_encoder.classes_)}

Specific LM Method:
- LM-AAS: Large-scale Machine Learning for Animal Accident Severity

Custom target definition:
- Fatal: at least one fatality
- Serious: no fatality, but at least one seriously injured person
- Minor: no fatality or serious injury, but at least one slightly injured person
- Material Damage: no fatality, no serious injury, no minor injury

Columns used to create target:
- Fatality column: {fatal_col}
- Serious injury column: {serious_col}
- Minor injury column: {minor_col}

Preprocessing:
- Fully empty columns removed: {len(empty_cols)}
- Columns with >{int(HIGH_MISSING_THRESHOLD * 100)}% missing removed: {len(high_missing_cols)}
- High-cardinality columns removed: {len(removed_high_cardinality)}
- Missing values imputed with most frequent value
- Categorical variables encoded with LabelEncoder

Models tested:
- Logistic Regression
- SGD Linear Classifier
- Decision Tree
- Random Forest
- Extra Trees
- Gaussian Naive Bayes
- XGBoost
- Optimized XGBoost using GridSearchCV

Validation strategy:
- Stratified train/test split
- {CV_FOLDS}-fold stratified cross-validation
- Grid-search optimization for XGBoost

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC when available
- Training time
- Prediction time
- Cross-validation time
- Grid-search time

Final Optimized XGBoost metrics:
- Accuracy: {final_accuracy:.4f}
- Precision: {final_precision:.4f}
- Recall: {final_recall:.4f}
- F1-score: {final_f1:.4f}
- ROC-AUC: {final_auc}

Performance:
- Optimized XGBoost training time: {final_train_time:.4f} seconds
- Optimized XGBoost prediction time: {final_pred_time:.4f} seconds
- Grid-search time: {grid_time:.4f} seconds
- Total script runtime: {total_runtime:.4f} seconds

Decision-support analysis:
- Dangerous time periods saved as plot
- High-risk zones in Spain saved as plot and CSV
- Monthly accident pattern saved as plot
- Feature importance saved as plot and CSV
- Confusion matrices saved for every model

Big Data resources:
- Optional Spark ML pipeline generated:
  {OUTPUT_DIR}/spark_big_data_optional_pipeline.py

Output folder:
- {OUTPUT_DIR}
"""

with open(f"{OUTPUT_DIR}/final_project_summary.txt", "w") as f:
    f.write(summary_text)

print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)
print(summary_text)

print("\nAll outputs saved to:", OUTPUT_DIR)
print("Analysis completed successfully.")
