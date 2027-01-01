
import os
import time
from datetime import datetime

import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    silhouette_score
)

from modules.database_manager import save_experiment


# Create folders
os.makedirs("trained_models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

results = []


# Generate unique model filename
def create_model_path(dataset_name, model_name):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    filename = (
        f"{dataset_name.lower()}_"
        f"{model_name.lower().replace(' ', '_')}_"
        f"{timestamp}.pkl"
    )

    return os.path.join("trained_models", filename)


# Prepare preprocessing
def prepare_data(X):

    numeric = X.select_dtypes(include=np.number).columns.tolist()

    categorical = X.select_dtypes(
        include=["object", "str", "category", "bool"]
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
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    return preprocessor


# Classification training
def train_classification(name, X, y, models):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = prepare_data(X)

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        print(f"\nTraining {name} - {model_name}...")

        start_time = time.perf_counter()

        pipeline.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions,
            average="weighted", zero_division=0
        )
        recall = recall_score(
            y_test, predictions,
            average="weighted", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions,
            average="weighted", zero_division=0
        )

        model_path = create_model_path(name, model_name)

        joblib.dump(pipeline, model_path)

        metrics = {
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4)
        }

        experiment_id = save_experiment(
            dataset_name=name,
            algorithm=model_name,
            metrics=metrics,
            parameters=model.get_params(deep=False),
            task_type="classification",
            training_time=round(training_time, 4),
            model_path=model_path,
            notes="Multi-dataset baseline training",
            experiment_type="baseline"
        )

        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("F1 Score:", round(f1 * 100, 2), "%")
        print("Training time:", round(training_time, 4), "seconds")
        print("Model saved:", model_path)
        print("Experiment ID:", experiment_id)

        results.append({
            "Dataset": name,
            "Model": model_name,
            "Metric": "Accuracy",
            "Score": round(accuracy * 100, 2),
            "Experiment ID": experiment_id
        })


# Regression training
def train_regression(name, X, y, models):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = prepare_data(X)

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        print(f"\nTraining {name} - {model_name}...")

        start_time = time.perf_counter()

        pipeline.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        model_path = create_model_path(name, model_name)

        joblib.dump(pipeline, model_path)

        metrics = {
            "mae": round(float(mae), 4),
            "r2_score": round(float(r2), 4)
        }

        experiment_id = save_experiment(
            dataset_name=name,
            algorithm=model_name,
            metrics=metrics,
            parameters=model.get_params(deep=False),
            task_type="regression",
            training_time=round(training_time, 4),
            model_path=model_path,
            notes="Multi-dataset baseline training",
            experiment_type="baseline"
        )

        print("MAE:", round(mae, 2))
        print("R2 Score:", round(r2, 4))
        print("Training time:", round(training_time, 4), "seconds")
        print("Model saved:", model_path)
        print("Experiment ID:", experiment_id)

        results.append({
            "Dataset": name,
            "Model": model_name,
            "Metric": "R2 Score",
            "Score": round(r2, 4),
            "Experiment ID": experiment_id
        })


# ==========================================
# 1. IRIS - KNN
# ==========================================

iris = pd.read_csv("datasets/iris/iris_extended.csv")

iris_X = iris[
    ["sepal_length", "sepal_width", "petal_length", "petal_width"]
]

iris_y = iris["species"]

train_classification("Iris", iris_X, iris_y, {
    "KNN": KNeighborsClassifier(n_neighbors=5)
})


# ==========================================
# 2. TITANIC
# ==========================================

titanic = pd.read_csv("datasets/titanic/train.csv")

titanic_X = titanic[
    ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
]

titanic_y = titanic["Survived"]

train_classification("Titanic", titanic_X, titanic_y, {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
})


# ==========================================
# 3. HOUSE PRICING
# ==========================================

house = pd.read_csv("datasets/house pricing/train.csv")

house_X = house.drop(columns=["SalePrice", "Id"])
house_y = house["SalePrice"]

train_regression("House Pricing", house_X, house_y, {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
})


# ==========================================
# 4. STUDENT PERFORMANCE
# ==========================================

students = pd.read_csv(
    "datasets/student performance/StudentPerformanceFactors.csv"
)

student_X = students.drop(columns=["Exam_Score"])
student_y = students["Exam_Score"]

train_regression("Student Performance", student_X, student_y, {
    "Decision Tree": DecisionTreeRegressor(
        max_depth=6, random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
})


# ==========================================
# 5. MALL CUSTOMERS - KMEANS
# ==========================================

mall = pd.read_csv(
    "datasets/mall customers/Mall_Customers.csv"
)

mall_X = mall[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
]

mall_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

mall_scaled = mall_preprocessor.fit_transform(mall_X)

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

print("\nTraining Mall Customers - K-Means...")

start_time = time.perf_counter()

clusters = kmeans.fit_predict(mall_scaled)

training_time = time.perf_counter() - start_time

silhouette = silhouette_score(mall_scaled, clusters)

mall_pipeline = Pipeline([
    ("preprocessing", mall_preprocessor),
    ("model", kmeans)
])

model_path = create_model_path("Mall_Customers", "KMeans")

joblib.dump(mall_pipeline, model_path)

mall_metrics = {
    "silhouette_score": round(float(silhouette), 4),
    "number_of_clusters": 5
}

experiment_id = save_experiment(
    dataset_name="Mall Customers",
    algorithm="K-Means",
    metrics=mall_metrics,
    parameters=kmeans.get_params(deep=False),
    task_type="clustering",
    training_time=round(training_time, 4),
    model_path=model_path,
    notes="Mall customer clustering baseline",
    experiment_type="baseline"
)

mall_results = mall.copy()
mall_results["Cluster"] = clusters

mall_results.to_csv(
    "visualizations/mall_customer_clusters.csv",
    index=False
)

print("K-Means training completed!")
print("Silhouette Score:", round(silhouette, 4))
print("Training time:", round(training_time, 4), "seconds")
print("Experiment ID:", experiment_id)

results.append({
    "Dataset": "Mall Customers",
    "Model": "K-Means",
    "Metric": "Silhouette Score",
    "Score": round(silhouette, 4),
    "Experiment ID": experiment_id
})


# ==========================================
# FINAL RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "visualizations/model_results.csv",
    index=False
)

print("\n" + "=" * 50)
print("ALL TRAINING COMPLETED!")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nAll experiment results have been saved to the database!")
