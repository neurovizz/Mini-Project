
import os
import time
from datetime import datetime

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

from modules.database_manager import save_experiment


# Create model folder
os.makedirs("trained_models", exist_ok=True)


# Load Iris dataset
data = pd.read_csv("datasets/iris/iris_extended.csv")

X = data[
    ["sepal_length", "sepal_width", "petal_length", "petal_width"]
]

y = data["species"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


def train_and_save_model(model, model_name):

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    # Measure training time
    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # Make predictions
    predictions = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    # Generate a unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    filename = (
        f"iris_{model_name.lower().replace(' ', '_')}_{timestamp}.pkl"
    )

    model_path = os.path.join("trained_models", filename)

    # Save trained model
    joblib.dump(model, model_path)

    # Prepare experiment metrics
    metrics = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4)
    }

    # Save experiment in database
    experiment_id = save_experiment(
        dataset_name="Iris",
        algorithm=model_name,
        metrics=metrics,
        parameters=model.get_params(deep=False),
        task_type="classification",
        training_time=round(training_time, 4),
        model_path=model_path,
        notes="Initial Iris model training",
        experiment_type="baseline"
    )

    # Display results
    print("\nTraining completed!")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("Training time:", round(training_time, 4), "seconds")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Model saved at:", model_path)
    print("Experiment saved with ID:", experiment_id)


# Decision Tree
decision_tree = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

train_and_save_model(decision_tree, "Decision Tree")


# Random Forest
random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

train_and_save_model(random_forest, "Random Forest")


print("\n" + "=" * 50)
print("ALL EXPERIMENTS SAVED SUCCESSFULLY!")
print("=" * 50)
