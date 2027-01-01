
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

os.makedirs("trained_models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)


def tune_dataset(dataset_name, file_path, target, model_options):

    print("\n" + "#" * 60)
    print("DATASET:", dataset_name)
    print("#" * 60)

    data = pd.read_csv(file_path)

    X = data.drop(columns=[target])
    y = data[target]

    # Remove identifier columns
    id_columns = [
        col for col in X.columns
        if col.lower() in ["id", "customerid"]
    ]
    X = X.drop(columns=id_columns, errors="ignore")

    # Identify feature types
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    # Preprocessing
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

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42
    )

    results = []

    for model_name, (model, parameters) in model_options.items():

        print("\nTUNING:", model_name)

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        search = RandomizedSearchCV(
            pipeline,
            parameters,
            n_iter=12,
            cv=5,
            scoring="r2",
            random_state=42,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        predictions = best_model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print("Best settings:", search.best_params_)
        print("CV R2:", round(search.best_score_, 4))
        print("Test MAE:", round(mae, 2))
        print("Test R2:", round(r2, 4))

        filename = (
            dataset_name.lower().replace(" ", "_")
            + "_"
            + model_name.lower().replace(" ", "_")
            + "_tuned.pkl"
        )

        joblib.dump(
            best_model,
            os.path.join("trained_models", filename)
        )

        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "CV R2": round(search.best_score_, 4),
            "Test MAE": round(mae, 2),
            "Test R2": round(r2, 4),
            "Best Parameters": str(search.best_params_)
        })

    return results


# HOUSE PRICING MODELS
house_models = {
    "Linear Regression": (
        LinearRegression(),
        {
            "model__fit_intercept": [True, False]
        }
    ),

    "Random Forest": (
        RandomForestRegressor(random_state=42, n_jobs=1),
        {
            "model__n_estimators": [100, 150, 200, 250],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0]
        }
    )
}

# STUDENT PERFORMANCE MODELS
student_models = {
    "Decision Tree": (
        DecisionTreeRegressor(random_state=42),
        {
            "model__max_depth": [3, 5, 8, 10, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        }
    ),

    "Random Forest": (
        RandomForestRegressor(random_state=42, n_jobs=1),
        {
            "model__n_estimators": [100, 150, 200, 250],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0]
        }
    )
}

all_results = []

# Run House Pricing
all_results.extend(
    tune_dataset(
        "House Pricing",
        "datasets/house pricing/train.csv",
        "SalePrice",
        house_models
    )
)

# Run Student Performance
all_results.extend(
    tune_dataset(
        "Student Performance",
        "datasets/student performance/StudentPerformanceFactors.csv",
        "Exam_Score",
        student_models
    )
)

# Save results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "visualizations/regression_tuning_results.csv",
    index=False
)

print("\n" + "#" * 60)
print("ALL REGRESSION TUNING COMPLETED!")
print("#" * 60)

print(results_df[
    ["Dataset", "Model", "CV R2", "Test MAE", "Test R2"]
].to_string(index=False))

print("\nTuned models saved in trained_models/")
print("Results saved in visualizations/regression_tuning_results.csv")
