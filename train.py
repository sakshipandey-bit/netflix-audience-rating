
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "netflix_titles.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

print("=" * 60)
print("NETFLIX AUDIENCE RATING CLASSIFICATION")
print("IMPROVED MACHINE LEARNING PIPELINE")
print("=" * 60)

# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)

# ==================================================
# 3. DATA CLEANING
# ==================================================

df = df.dropna(subset=["rating"]).copy()

df["rating"] = df["rating"].astype(str).str.strip()

df = df[df["rating"] != ""].copy()

features = [
    "type",
    "release_year",
    "country",
    "listed_in",
    "director",
    "duration"
]

target = "rating"

df = df.dropna(subset=["release_year"]).copy()

X = df[features].copy()
y = df[target].copy()

# Fill missing categorical values
text_columns = ["country", "listed_in", "director"]

for column in text_columns:
    X[column] = X[column].fillna("Unknown").astype(str)

X["type"] = X["type"].fillna("Unknown").astype(str)
X["duration"] = X["duration"].fillna("Unknown").astype(str)

print("\nRating Distribution:")
print(y.value_counts())

print("\nNumber of Categories:", y.nunique())

# ==================================================
# 4. DATA VISUALIZATION
# ==================================================

rating_counts = y.value_counts()

plt.figure(figsize=(12, 6))
sns.barplot(
    x=rating_counts.index,
    y=rating_counts.values
)
plt.title("Netflix Audience Rating Distribution")
plt.xlabel("Rating Category")
plt.ylabel("Number of Titles")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    os.path.join(STATIC_DIR, "rating_distribution.png"),
    dpi=300
)
plt.close()

# ==================================================
# 5. TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==================================================
# 6. FEATURE ENGINEERING
# ==================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "genre",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=3000
            ),
            "listed_in"
        ),

        (
            "country",
            TfidfVectorizer(
                token_pattern=r"(?u)\b[\w&'-]+\b",
                min_df=2,
                max_features=1000
            ),
            "country"
        ),

        (
            "director",
            TfidfVectorizer(
                token_pattern=r"(?u)\b[\w&'-]+\b",
                min_df=2,
                max_features=2000
            ),
            "director"
        ),

        (
            "type",
            OneHotEncoder(handle_unknown="ignore"),
            ["type"]
        ),

        (
            "duration",
            OneHotEncoder(handle_unknown="ignore"),
            ["duration"]
        ),

        (
            "year",
            StandardScaler(),
            ["release_year"]
        )
    ],
    remainder="drop"
)

# ==================================================
# 7. MODEL DEFINITIONS
# ==================================================

decision_tree = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

random_forest = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1
    ))
])

# ==================================================
# 8. HYPERPARAMETER TUNING
# ==================================================

cv = StratifiedKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

dt_params = {
    "classifier__max_depth": [10, 20, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4]
}

rf_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [15, 25, None],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2]
}

print("\nTraining Decision Tree...")

dt_search = GridSearchCV(
    decision_tree,
    dt_params,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

dt_search.fit(X_train, y_train)

best_dt = dt_search.best_estimator_

print("\nDecision Tree Best Parameters:")
print(dt_search.best_params_)

print("\nTraining Random Forest...")

rf_search = GridSearchCV(
    random_forest,
    rf_params,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

rf_search.fit(X_train, y_train)

best_rf = rf_search.best_estimator_

print("\nRandom Forest Best Parameters:")
print(rf_search.best_params_)

# ==================================================
# 9. MAJORITY CLASS BASELINE
# ==================================================

majority_rating = y_train.mode()[0]

baseline_predictions = np.full(
    len(y_test),
    majority_rating
)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

print("\nMajority Class:", majority_rating)
print(
    "Baseline Accuracy:",
    round(baseline_accuracy * 100, 2),
    "%"
)

# ==================================================
# 10. MODEL EVALUATION
# ==================================================

models = {
    "Decision Tree": best_dt,
    "Random Forest": best_rf
}

results = []

labels = sorted(y.unique())

predictions = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Weighted F1": f1_weighted,
        "Macro F1": f1_macro
    })

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Weighted F1:", round(f1_weighted, 4))
    print("Macro F1:", round(f1_macro, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    ))

    # Confusion Matrix

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Rating")
    plt.ylabel("Actual Rating")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            STATIC_DIR,
            f"{filename}_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

# ==================================================
# 11. MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(BASE_DIR, "model_results.csv"),
    index=False
)

# ==================================================
# 12. COMPARISON CHART
# ==================================================

comparison = results_df.set_index("Model")

comparison.plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Performance Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(STATIC_DIR, "model_comparison.png"),
    dpi=300
)

plt.close()

# ==================================================
# 13. SELECT BEST MODEL
# ==================================================

best_model_name = results_df.loc[
    results_df["Macro F1"].idxmax(),
    "Model"
]

best_model = models[best_model_name]

print("\nBest Model Based on Macro F1:", best_model_name)

joblib.dump(
    {
        "model": best_model,
        "features": features,
        "classes": labels,
        "model_name": best_model_name
    },
    os.path.join(MODEL_DIR, "best_model.pkl")
)

# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("IMPROVED MODEL TRAINING COMPLETED")
print("=" * 60)

print("\nBaseline Accuracy:", round(baseline_accuracy * 100, 2), "%")
print("Best Model:", best_model_name)

print("\nSaved Files:")
print("models/best_model.pkl")
print("model_results.csv")
print("static/rating_distribution.png")
print("static/model_comparison.png")
print("static/decision_tree_confusion_matrix.png")
print("static/random_forest_confusion_matrix.png")

print("\nTask 3 Training Finished Successfully!")
