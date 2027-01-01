
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

os.makedirs("trained_models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# 1. Load Titanic training data
data = pd.read_csv("datasets/titanic/train.csv")

# 2. Select features and target
X = data.drop(
    columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"],
    errors="ignore"
)
y = data["Survived"]

# 3. Identify numeric and categorical columns
numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# 4. Prepare data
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

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Models and settings
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {
            "model__C": [0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"],
            "model__solver": ["lbfgs"]
        }
    ),

    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {
            "model__max_depth": [3, 5, 7, 10, None],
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
    )
}

results = []

# 7. Tune models
for name, (model, parameters) in models.items():

    print("\n" + "=" * 50)
    print("TUNING:", name)
    print("=" * 50)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    search = GridSearchCV(
        pipeline,
        parameters,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)

    print("Best settings:", search.best_params_)
    print("Cross-validation accuracy:",
          round(search.best_score_ * 100, 2), "%")
    print("Final test accuracy:",
          round(test_accuracy * 100, 2), "%")

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        best_model,
        f"trained_models/titanic_{filename}_tuned.pkl"
    )

    results.append({
        "Dataset": "Titanic",
        "Model": name,
        "CV Accuracy (%)": round(search.best_score_ * 100, 2),
        "Test Accuracy (%)": round(test_accuracy * 100, 2),
        "Best Parameters": str(search.best_params_)
    })

# 8. Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "visualizations/titanic_tuning_results.csv",
    index=False
)

print("\n" + "=" * 50)
print("TITANIC TUNING COMPLETED!")
print("=" * 50)
print(results_df[["Model", "CV Accuracy (%)", "Test Accuracy (%)"]])
print("\nTuned models saved successfully!")
