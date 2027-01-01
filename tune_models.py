
import os
import time
from datetime import datetime

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from modules.database_manager import save_experiment


# Create folders
os.makedirs("trained_models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)


# Load Iris dataset
data = pd.read_csv("datasets/iris/iris_extended.csv")

features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

X = data[features]
y = data["species"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Models and parameter combinations
models = {

    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {
            "model__max_depth": [2, 3, 4, 5, 6, None],
            "model__min_samples_split": [2, 5, 10],
            "model__criterion": ["gini", "entropy"]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5],
            "model__max_features": ["sqrt", None]
        }
    ),

    "KNN": (
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]
        }
    )
}


results = []


# Train and tune each model
for name, (model, parameters) in models.items():

    print("\n" + "=" * 50)
    print("TUNING:", name)
    print("=" * 50)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    search = GridSearchCV(
        pipeline,
        parameters,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    # Measure complete tuning duration
    start_time = time.perf_counter()

    search.fit(X_train, y_train)

    tuning_time = time.perf_counter() - start_time

    # Get best model
    best_model = search.best_estimator_

    # Test best model
    predictions = best_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    # Unique model filename
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = (
        f"iris_{name.lower().replace(' ', '_')}_tuned_"
        f"{timestamp}.pkl"
    )

    model_path = os.path.join(
        "trained_models",
        filename
    )

    # Save tuned model
    joblib.dump(best_model, model_path)

    # Experiment metrics
    metrics = {
        "cv_accuracy": round(float(search.best_score_), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4)
    }

    # Save tuned experiment
    experiment_id = save_experiment(
        dataset_name="Iris",
        algorithm=name,
        metrics=metrics,
        parameters=search.best_params_,
        task_type="classification",
        training_time=round(tuning_time, 4),
        model_path=model_path,
        notes="GridSearchCV hyperparameter tuning; "
              "training_time records total tuning duration",
        experiment_type="tuned"
    )

    print("\nBest settings:", search.best_params_)

    print(
        "Cross-validation accuracy:",
        round(search.best_score_ * 100, 2), "%"
    )

    print(
        "Final test accuracy:",
        round(test_accuracy * 100, 2), "%"
    )

    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("Tuning duration:", round(tuning_time, 4), "seconds")

    print("Model saved:", model_path)

    print("Experiment ID:", experiment_id)

    results.append({
        "Dataset": "Iris",
        "Model": name,
        "CV Accuracy (%)": round(search.best_score_ * 100, 2),
        "Test Accuracy (%)": round(test_accuracy * 100, 2),
        "Best Parameters": str(search.best_params_),
        "Experiment ID": experiment_id
    })


# Save tuning summary with a unique filename
results_df = pd.DataFrame(results)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

results_file = (
    f"visualizations/iris_tuning_results_{timestamp}.csv"
)

results_df.to_csv(results_file, index=False)


# Final output
print("\n" + "=" * 50)
print("IRIS TUNING COMPLETED!")
print("=" * 50)

print(
    results_df[
        ["Model", "CV Accuracy (%)", "Test Accuracy (%)"]
    ].to_string(index=False)
)

print("\nAll tuned models saved successfully!")
print("Tuning results:", results_file)
print("Experiments saved in database!")
