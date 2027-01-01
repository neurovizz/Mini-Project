
import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
import re

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error,
    r2_score, silhouette_score
)

from modules.database_manager import get_unlock_status, save_experiment


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_TASKS = {
    "Iris": "Classification",
    "Titanic": "Classification",
    "House Pricing": "Regression",
    "Student Performance": "Regression",
    "Mall Customers": "Clustering",
}

SUGGESTED_TARGETS = {
    "Iris": "species",
    "Titanic": "Survived",
    "House Pricing": "SalePrice",
    "Student Performance": "Exam_Score",
}

ALGORITHMS = {
    "Classification": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "K-Nearest Neighbors",
    ],
    "Regression": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
    ],
    "Clustering": ["K-Means"],
}

DESCRIPTIONS = {
    "Logistic Regression": "Predicts categories using a statistical classification model.",
    "Decision Tree": "Makes predictions through a sequence of decision rules.",
    "Random Forest": "Combines multiple decision trees to improve predictions.",
    "K-Nearest Neighbors": "Predicts using the closest data points.",
    "Linear Regression": "Predicts numerical values using a linear relationship.",
    "K-Means": "Groups similar records into clusters.",
}


# =====================================================
# TARGET TASK DETECTION
# =====================================================

def detect_target_task(series):
    """
    Suggest a task based on the selected target column.
    Users can manually override this suggestion.
    """

    clean_series = series.dropna()

    if clean_series.empty:
        return "Classification"

    if not pd.api.types.is_numeric_dtype(clean_series):
        return "Classification"

    unique_count = clean_series.nunique()

    if unique_count <= 20:
        return "Classification"

    return "Regression"


# =====================================================
# SESSION STATE
# =====================================================

def initialize_lab():

    defaults = {
        "experiment_step": 1,
        "lab_dataset": None,
        "lab_target": None,
        "lab_task": None,
        "lab_algorithm": None,
        "lab_parameters": {},
        "lab_dataframe": None,
        "training_result": None,
        "experiment_config": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to_step(step):
    st.session_state["experiment_step"] = step
    st.rerun()


def finish_experiment():

    keys_to_clear = [
        "experiment_step",
        "lab_dataset",
        "lab_target",
        "lab_task",
        "lab_algorithm",
        "lab_parameters",
        "lab_dataframe",
        "training_result",
        "experiment_config",
        "dataset_screen_selector",
        "configuration_target",
        "configuration_task",
        "configuration_algorithm",
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)

    st.session_state["active_page"] = "Dashboard"
    st.rerun()


# =====================================================
# HEADER
# =====================================================

def render_header():

    step = st.session_state["experiment_step"]

    st.title("Experiment Lab")
    st.caption("Your interactive machine learning workspace")

    st.progress(step / 4)

    labels = ["Dataset", "Configuration", "Training", "Results"]
    cols = st.columns(4)

    for index, label in enumerate(labels, start=1):

        if index == step:
            cols[index - 1].markdown(f"**● {index}. {label}**")

        elif index < step:
            cols[index - 1].markdown(f"✓ {index}. {label}")

        else:
            cols[index - 1].markdown(f"{index}. {label}")

    st.divider()


# =====================================================
# STEP 1 — DATASET SELECTION
# =====================================================

def render_dataset_page(dataset_paths):

    st.subheader("01 — Choose Your Dataset")

    st.write("Select a dataset to begin your machine learning experiment.")

    dataset_names = list(dataset_paths.keys())

    if not dataset_names:
        st.error("No built-in dataset paths were provided.")
        return

    previous = st.session_state.get("lab_dataset")

    default_index = (
        dataset_names.index(previous)
        if previous in dataset_names
        else 0
    )

    dataset_name = st.selectbox(
        "Select a built-in dataset",
        dataset_names,
        index=default_index,
        key="dataset_screen_selector",
    )

    try:
        df = pd.read_csv(dataset_paths[dataset_name])

    except Exception as error:
        st.error(f"Unable to load dataset: {error}")
        return

    if st.session_state.get("lab_dataset") != dataset_name:

        st.session_state["lab_dataset"] = dataset_name
        st.session_state["lab_target"] = None
        st.session_state["lab_task"] = None
        st.session_state["lab_algorithm"] = None
        st.session_state["lab_parameters"] = {}
        st.session_state["training_result"] = None
        st.session_state["experiment_config"] = None

        st.session_state.pop("configuration_target", None)
        st.session_state.pop("configuration_task", None)
        st.session_state.pop("configuration_algorithm", None)

    st.session_state["lab_dataframe"] = df

    st.success(f"{dataset_name} dataset loaded.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", f"{df.shape[0]:,}")
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    with st.expander("Preview Dataset"):
        st.dataframe(df.head(10), use_container_width=True)

    task = DATASET_TASKS.get(dataset_name, "Classification")

    st.info(f"Suggested machine learning task: **{task}**")

    st.divider()

    unlock = get_unlock_status()

    st.subheader("Custom Dataset Access")

    required = unlock["required"]
    completed = unlock["completed"]

    st.write(f"Successful built-in experiments: **{completed}/{required}**")

    if required > 0:
        st.progress(min(completed / required, 1.0))

    if unlock["unlocked"]:

        st.success("Custom dataset upload is unlocked!")

        uploaded_file = st.file_uploader(
            "Upload your own CSV dataset",
            type=["csv"],
            help="Only CSV files are currently supported.",
            key="custom_dataset_upload",
        )

        if uploaded_file is not None:

            try:
                custom_df = pd.read_csv(uploaded_file)

                if custom_df.empty:
                    st.warning("This CSV file does not contain any data.")

                elif len(custom_df.columns) < 2:
                    st.warning("Your dataset should have at least two columns.")

                else:
                    st.success(f"{uploaded_file.name} uploaded successfully!")

                    st.markdown("#### Custom Dataset Preview")

                    st.dataframe(
                        custom_df.head(10),
                        use_container_width=True,
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Rows", f"{len(custom_df):,}")
                    c2.metric("Total Columns", len(custom_df.columns))
                    c3.metric(
                        "Missing Values",
                        int(custom_df.isnull().sum().sum()),
                    )

                    st.session_state["custom_dataset"] = custom_df
                    st.session_state["custom_dataset_name"] = uploaded_file.name

                    st.info(
                        "Your CSV is uploaded and previewed. "
                        "Custom dataset training is not yet connected."
                    )

            except Exception as error:
                st.error(f"Unable to read this CSV file: {error}")

    else:

        st.warning("🔒 Custom dataset upload is locked.")

        st.caption(
            f"Complete {unlock['remaining']} more successful "
            "built-in experiments to unlock this feature."
        )

        st.caption(
            "Selecting or previewing a dataset does not count "
            "as a completed experiment."
        )

    st.divider()

    if st.button(
        "NEXT — CONFIGURE MODEL  →",
        type="primary",
        use_container_width=True,
        key="dataset_next_button",
    ):

        st.session_state["lab_dataset"] = dataset_name
        st.session_state["lab_dataframe"] = df

        go_to_step(2)


# =====================================================
# STEP 2 — MODEL CONFIGURATION
# =====================================================

def render_configuration_page():

    st.subheader("02 — Configure Your Model")

    dataset_name = st.session_state.get("lab_dataset")
    df = st.session_state.get("lab_dataframe")

    if dataset_name is None or df is None:

        st.error("Please select a dataset first.")

        if st.button("Back to Dataset Selection"):
            go_to_step(1)

        return

    st.write(f"**Dataset:** {dataset_name}")

    # MALL CUSTOMERS — CLUSTERING
    if DATASET_TASKS.get(dataset_name) == "Clustering":

        task = "Clustering"

        st.info(
            "Mall Customers uses clustering. "
            "There is no prediction target because K-Means "
            "discovers groups automatically."
        )

        st.session_state["lab_target"] = None
        st.session_state["lab_task"] = task

    else:

        # ---------------------------------------------
        # SELECT PREDICTION TARGET
        # ---------------------------------------------

        st.markdown("#### What do you want to predict?")

        columns = list(df.columns)

        suggested = SUGGESTED_TARGETS.get(dataset_name)

        default_index = (
            columns.index(suggested)
            if suggested in columns
            else 0
        )

        previous_target = st.session_state.get("lab_target")

        if previous_target in columns:
            default_index = columns.index(previous_target)

        target_column = st.selectbox(
            "Select the column you want the model to predict",
            columns,
            index=default_index,
            key="configuration_target",
        )

        st.caption(
            "The selected column becomes the answer the model learns "
            "to predict. All remaining usable columns become input features."
        )

        # If target changed, suggest a fresh task type.
        if previous_target != target_column:

            suggested_task = detect_target_task(df[target_column])

            st.session_state["lab_task"] = suggested_task

            st.session_state.pop("configuration_task", None)
            st.session_state.pop("configuration_algorithm", None)

            st.session_state["lab_algorithm"] = None
            st.session_state["lab_parameters"] = {}
            st.session_state["training_result"] = None
            st.session_state["experiment_config"] = None

        st.session_state["lab_target"] = target_column

        suggested_task = detect_target_task(df[target_column])

        # ---------------------------------------------
        # MANUAL TASK SELECTION
        # ---------------------------------------------

        st.markdown("#### Choose Prediction Type")

        task_options = ["Classification", "Regression"]

        previous_task = st.session_state.get("lab_task")

        if previous_task not in task_options:
            previous_task = suggested_task

        task_index = task_options.index(previous_task)

        task = st.selectbox(
            "Select how you want the model to learn",
            task_options,
            index=task_index,
            key="configuration_task",
        )

        st.session_state["lab_task"] = task

        st.caption(f"Automatically suggested: **{suggested_task}**")

        if task != suggested_task:
            st.warning(
                f"You selected {task}, while automatic detection "
                f"suggests {suggested_task}. You can continue if "
                "this matches your intended prediction problem."
            )

        # Validate target for selected task.
        if task == "Regression":

            numeric_target = pd.to_numeric(
                df[target_column],
                errors="coerce",
            )

            if numeric_target.notna().sum() < 5:
                st.error(
                    "Regression requires a numeric target with "
                    "at least five valid values."
                )
                return

        elif task == "Classification":

            if df[target_column].dropna().nunique() < 2:
                st.error(
                    "Classification requires at least two different classes."
                )
                return

    st.divider()

    # ---------------------------------------------
    # ALGORITHM SELECTION
    # ---------------------------------------------

    st.markdown("#### Choose ML Algorithm")

    available_algorithms = ALGORITHMS[task]

    previous_algorithm = st.session_state.get("lab_algorithm")

    algorithm_index = (
        available_algorithms.index(previous_algorithm)
        if previous_algorithm in available_algorithms
        else 0
    )

    algorithm = st.selectbox(
        "Select an algorithm",
        available_algorithms,
        index=algorithm_index,
        key="configuration_algorithm",
    )

    st.session_state["lab_algorithm"] = algorithm

    st.info(DESCRIPTIONS[algorithm])

    # ---------------------------------------------
    # PARAMETERS
    # ---------------------------------------------

    st.divider()

    st.markdown("#### Adjust Model Parameters")

    parameters = {}

    if algorithm in ["Decision Tree", "Random Forest"]:

        parameters["max_depth"] = st.slider(
            "Maximum Tree Depth",
            1, 30, 5,
        )

    if algorithm == "Random Forest":

        parameters["n_estimators"] = st.slider(
            "Number of Trees",
            50, 300, 100,
            step=50,
        )

    if algorithm == "K-Nearest Neighbors":

        parameters["n_neighbors"] = st.slider(
            "Number of Neighbors",
            1, 15, 5,
        )

    if algorithm == "K-Means":

        max_clusters = max(2, min(10, len(df) - 1))

        parameters["n_clusters"] = st.slider(
            "Number of Clusters",
            2,
            max_clusters,
            min(3, max_clusters),
        )

    if algorithm == "Logistic Regression":

        parameters["C"] = st.slider(
            "Regularization Strength",
            0.1, 10.0, 1.0,
            step=0.1,
        )

    st.session_state["lab_parameters"] = parameters

    # ---------------------------------------------
    # CONFIGURATION SUMMARY
    # ---------------------------------------------

    st.divider()

    st.markdown("#### Configuration Summary")

    st.write(f"**Dataset:** {dataset_name}")

    st.write(f"**Prediction Target:** {target_column if task != 'Clustering' else 'Not required'}")

    st.write(f"**Prediction Type:** {task}")

    st.write(f"**Algorithm:** {algorithm}")

    st.json(parameters)

    left, right = st.columns(2)

    if left.button("← BACK", use_container_width=True):
        go_to_step(1)

    if right.button(
        "NEXT — MODEL TRAINING",
        type="primary",
        use_container_width=True,
    ):

        st.session_state["training_result"] = None
        st.session_state["experiment_config"] = None

        go_to_step(3)


# =====================================================
# PREPROCESSING
# =====================================================

def create_preprocessor(data):

    numeric_columns = data.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = data.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_columns = [
        col for col in numeric_columns
        if not data[col].isna().all()
    ]

    categorical_columns = [
        col for col in categorical_columns
        if not data[col].isna().all()
    ]

    transformers = []

    if numeric_columns:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No usable input columns were found.")

    return ColumnTransformer(transformers)


# =====================================================
# MODEL CREATION
# =====================================================

def create_estimator(task, algorithm, parameters):

    if task == "Classification":

        if algorithm == "Logistic Regression":

            return LogisticRegression(
                C=parameters.get("C", 1.0),
                max_iter=1000,
                random_state=42,
            )

        if algorithm == "Decision Tree":

            return DecisionTreeClassifier(
                max_depth=parameters.get("max_depth", 5),
                random_state=42,
            )

        if algorithm == "Random Forest":

            return RandomForestClassifier(
                n_estimators=parameters.get("n_estimators", 100),
                max_depth=parameters.get("max_depth", 5),
                random_state=42,
                n_jobs=-1,
            )

        if algorithm == "K-Nearest Neighbors":

            return KNeighborsClassifier(
                n_neighbors=parameters.get("n_neighbors", 5)
            )

    elif task == "Regression":

        if algorithm == "Linear Regression":
            return LinearRegression()

        if algorithm == "Decision Tree":

            return DecisionTreeRegressor(
                max_depth=parameters.get("max_depth", 5),
                random_state=42,
            )

        if algorithm == "Random Forest":

            return RandomForestRegressor(
                n_estimators=parameters.get("n_estimators", 100),
                max_depth=parameters.get("max_depth", 5),
                random_state=42,
                n_jobs=-1,
            )

    elif task == "Clustering":

        if algorithm == "K-Means":

            return KMeans(
                n_clusters=parameters.get("n_clusters", 3),
                random_state=42,
                n_init=10,
            )

    raise ValueError(f"Unsupported algorithm: {algorithm}")


# =====================================================
# STEP 3 — TRAINING ENGINE
# =====================================================

def train_experiment():

    dataset_name = st.session_state["lab_dataset"]

    data = st.session_state["lab_dataframe"].copy()

    task = st.session_state["lab_task"]

    algorithm = st.session_state["lab_algorithm"]

    target = st.session_state["lab_target"]

    parameters = st.session_state["lab_parameters"].copy()

    if not algorithm:
        raise ValueError("Please select an algorithm in Step 2.")

    if task not in ["Classification", "Regression", "Clustering"]:
        raise ValueError("Please select a valid prediction type.")

    start_time = time.time()

    predictions = None
    actual_values = None
    cluster_labels = None
    cluster_coordinates = None

    # =============================================
    # CLASSIFICATION AND REGRESSION
    # =============================================

    if task != "Clustering":

        if target not in data.columns:
            raise ValueError("The selected target column is missing.")

        data = data.dropna(subset=[target])

        if task == "Regression":

            data[target] = pd.to_numeric(
                data[target],
                errors="coerce",
            )

            data = data.dropna(subset=[target])

        X = data.drop(columns=[target])

        y = data[target]

        X = X.dropna(axis=1, how="all")

        if X.empty:
            raise ValueError("No usable input features were found.")

        if task == "Classification" and y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        if len(data) < 5:
            raise ValueError(
                "Not enough records to train and test this model."
            )

        if task == "Classification":

            class_counts = y.value_counts()

            if class_counts.min() < 2:
                raise ValueError(
                    "Each target class needs at least two records "
                    "for a reliable train/test split."
                )

            stratify_values = y

        else:
            stratify_values = None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify_values,
        )

        if algorithm == "K-Nearest Neighbors":

            parameters["n_neighbors"] = min(
                parameters.get("n_neighbors", 5),
                len(X_train),
            )

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(X_train)),
            ("model", create_estimator(task, algorithm, parameters)),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        actual_values = y_test.tolist()

        # =========================================
        # CLASSIFICATION METRICS
        # =========================================

        if task == "Classification":

            classes = sorted(
                pd.Series(y).unique(),
                key=str,
            )

            metrics = {
                "Accuracy": round(
                    accuracy_score(y_test, predictions), 4
                ),

                "Precision": round(
                    precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    4,
                ),

                "Recall": round(
                    recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    4,
                ),

                "F1 Score": round(
                    f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    4,
                ),

                "Confusion Matrix": confusion_matrix(
                    y_test,
                    predictions,
                    labels=classes,
                ).tolist(),

                "Classes": [str(value) for value in classes],

                "Test Records": int(len(y_test)),
            }

            mistakes = []

            for index, actual, predicted in zip(
                X_test.index,
                y_test,
                predictions,
            ):

                if actual != predicted:

                    mistakes.append({
                        "Record": str(index),
                        "Actual": str(actual),
                        "Predicted": str(predicted),
                    })

        # =========================================
        # REGRESSION METRICS
        # =========================================

        else:

            mse = mean_squared_error(y_test, predictions)

            metrics = {
                "MAE": round(
                    mean_absolute_error(y_test, predictions), 4
                ),

                "RMSE": round(
                    np.sqrt(mse), 4
                ),

                "R2 Score": round(
                    r2_score(y_test, predictions), 4
                ),

                "Test Records": int(len(y_test)),
            }

            mistakes = []

            for index, actual, predicted in zip(
                X_test.index,
                y_test,
                predictions,
            ):

                mistakes.append({
                    "Record": str(index),
                    "Actual": round(float(actual), 4),
                    "Predicted": round(float(predicted), 4),
                    "Error": round(float(actual - predicted), 4),
                })

        training_records = len(X_train)

        testing_records = len(X_test)

    # =============================================
    # CLUSTERING
    # =============================================

    else:

        X = data.dropna(axis=1, how="all").copy()

        id_columns = [
            col for col in X.columns
            if col.lower().replace("_", "").replace(" ", "")
            in ["customerid", "id"]
        ]

        X = X.drop(columns=id_columns, errors="ignore")

        if X.empty or len(X) < 3:
            raise ValueError(
                "Clustering requires at least three usable records."
            )

        cluster_count = parameters.get("n_clusters", 3)

        if cluster_count >= len(X):
            raise ValueError(
                "Number of clusters must be smaller than the records."
            )

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(X)),
            ("model", create_estimator(task, algorithm, parameters)),
        ])

        pipeline.fit(X)

        labels = pipeline.predict(X)

        if len(set(labels)) < 2:
            raise ValueError(
                "K-Means produced fewer than two distinct clusters."
            )

        transformed_data = pipeline.named_steps[
            "preprocessor"
        ].transform(X)

        if hasattr(transformed_data, "toarray"):
            transformed_data = transformed_data.toarray()

        score = silhouette_score(
            transformed_data,
            labels,
        )

        metrics = {
            "Silhouette Score": round(float(score), 4),
            "Number of Clusters": int(len(set(labels))),
            "Total Records": int(len(X)),
        }

        cluster_labels = labels.tolist()

        if transformed_data.shape[1] >= 2:

            cluster_coordinates = transformed_data[:, :2].tolist()

        elif transformed_data.shape[1] == 1:

            cluster_coordinates = [
                [float(value), 0.0]
                for value in transformed_data[:, 0]
            ]

        mistakes = []

        training_records = len(X)

        testing_records = 0

    # =============================================
    # SAVE MODEL
    # =============================================

    elapsed_time = round(time.time() - start_time, 3)

    project_dir = Path(__file__).resolve().parent.parent

    model_directory = project_dir / "trained_models"

    model_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_dataset = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        dataset_name,
    )

    safe_algorithm = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        algorithm,
    )

    filename = (
        f"{safe_dataset}_{safe_algorithm}_{int(time.time())}.pkl"
    )

    model_path = model_directory / filename

    joblib.dump(pipeline, model_path)

    # =============================================
    # SAVE DATABASE RECORD
    # =============================================

    try:

        experiment_id = save_experiment(
            dataset_name=dataset_name,
            algorithm=algorithm,
            metrics=metrics,
            parameters=parameters,
            task_type=task,
            training_time=elapsed_time,
            model_path=model_path,
            notes=f"Prediction target: {target or 'Not required'}",
            experiment_type="baseline",
            count_toward_unlock=True,
        )

    except Exception:

        if model_path.exists():
            model_path.unlink()

        raise

    # =============================================
    # RESULT
    # =============================================

    result = {
        "dataset": dataset_name,
        "task": task,
        "algorithm": algorithm,
        "target": target,
        "parameters": parameters,
        "metrics": metrics,
        "mistakes": mistakes,
        "training_records": training_records,
        "testing_records": testing_records,
        "training_time": elapsed_time,
        "model_path": str(model_path),
        "experiment_id": experiment_id,
        "actual_values": actual_values,
        "predictions": (
            predictions.tolist()
            if predictions is not None
            else None
        ),
        "cluster_labels": cluster_labels,
        "cluster_coordinates": cluster_coordinates,
    }

    st.session_state["training_result"] = result

    return result


# =====================================================
# STEP 3 — TRAINING PAGE
# =====================================================

def render_training_page():

    st.subheader("03 — Model Training")

    st.write(
        "Your selected algorithm is ready. "
        "Start training to teach the model using your dataset."
    )

    dataset_name = st.session_state.get("lab_dataset")

    algorithm = st.session_state.get("lab_algorithm")

    target = st.session_state.get("lab_target")

    task = st.session_state.get("lab_task")

    if not dataset_name or not algorithm or not task:

        st.error("Please complete Step 1 and Step 2 first.")

        if st.button("Back to Configuration"):
            go_to_step(2)

        return

    col1, col2 = st.columns(2)

    col1.metric("Dataset", dataset_name)

    col2.metric("Algorithm", algorithm)

    st.write(f"**Prediction target:** {target or 'Not required'}")

    st.write(f"**Prediction type:** {task}")

    st.write("**Parameters:**")

    st.json(st.session_state["lab_parameters"])

    st.divider()

    result = st.session_state.get("training_result")

    current_config = (
        dataset_name,
        task,
        target,
        algorithm,
        tuple(sorted(st.session_state["lab_parameters"].items())),
    )

    if result and st.session_state.get("experiment_config") == current_config:

        st.success("This experiment has already been trained.")

        st.write(f"Saved model: `{Path(result['model_path']).name}`")

        if st.button(
            "GO TO RESULTS & ANALYSIS",
            type="primary",
            use_container_width=True,
        ):

            go_to_step(4)

        if st.button(
            "Train Again",
            use_container_width=True,
        ):

            st.session_state.pop("training_result", None)

            st.session_state.pop("experiment_config", None)

            st.rerun()

        if st.button("← BACK", use_container_width=True):
            go_to_step(2)

        return

    if st.button(
        "START TRAINING",
        type="primary",
        use_container_width=True,
    ):

        progress = st.progress(0)

        status = st.empty()

        try:

            status.info("Preparing dataset...")

            progress.progress(15)

            status.info("Training and evaluating your model...")

            result = train_experiment()

            st.session_state["experiment_config"] = current_config

            progress.progress(100)

            status.success("Training and evaluation completed!")

            st.success(
                f"Experiment #{result['experiment_id']} saved successfully."
            )

            st.metric(
                "Training Time",
                f"{result['training_time']} seconds",
            )

            st.write(
                f"**Saved model:** `{Path(result['model_path']).name}`"
            )

            if st.button(
                "GO TO RESULTS & ANALYSIS",
                type="primary",
                use_container_width=True,
            ):

                go_to_step(4)

        except Exception as error:

            progress.empty()

            status.empty()

            st.error(f"Training failed: {error}")

            st.info(
                "Your experiment was not counted toward the "
                "custom dataset unlock."
            )

    if st.button("← BACK TO CONFIGURATION"):
        go_to_step(2)


# =====================================================
# STEP 4 — RESULTS & ANALYSIS
# =====================================================

def render_results_page():

    st.subheader("04 — Results & Analysis")

    result = st.session_state.get("training_result")

    if not result:

        st.warning(
            "No completed training result is available yet."
        )

        if st.button("FINISH AND RETURN TO DASHBOARD"):
            finish_experiment()

        return

    st.success("Your model has been trained and evaluated!")

    st.write(f"**Dataset:** {result['dataset']}")

    st.write(f"**Prediction target:** {result['target'] or 'Not required'}")

    st.write(f"**Algorithm:** {result['algorithm']}")

    st.write(f"**Task:** {result['task']}")

    st.divider()

    st.markdown("#### Model Performance")

    metrics = result["metrics"]

    metric_items = [
        (key, value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    ]

    columns = st.columns(max(1, min(4, len(metric_items))))

    for index, (name, value) in enumerate(metric_items):

        columns[index % len(columns)].metric(
            name,
            f"{value:.4f}" if isinstance(value, float) else value,
        )

    try:

        import plotly.express as px

        if result["task"] == "Classification":

            st.markdown("#### Confusion Matrix")

            matrix = metrics["Confusion Matrix"]

            classes = metrics["Classes"]

            fig = px.imshow(
                matrix,
                x=classes,
                y=classes,
                text_auto=True,
                color_continuous_scale="Purples",
                labels={
                    "x": "Predicted Class",
                    "y": "Actual Class",
                    "color": "Records",
                },
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            if result["mistakes"]:

                st.markdown("#### Incorrect Predictions")

                st.dataframe(
                    pd.DataFrame(result["mistakes"]),
                    use_container_width=True,
                )

            else:

                st.success(
                    "No incorrect predictions in the test set."
                )

        elif result["task"] == "Regression":

            st.markdown("#### Actual vs Predicted Values")

            actual = result.get("actual_values") or []

            predicted = result.get("predictions") or []

            plot_df = pd.DataFrame({
                "Actual": actual,
                "Predicted": predicted,
            })

            fig = px.scatter(
                plot_df,
                x="Actual",
                y="Predicted",
                title="Actual values compared with model predictions",
            )

            if not plot_df.empty:

                minimum = min(
                    plot_df["Actual"].min(),
                    plot_df["Predicted"].min(),
                )

                maximum = max(
                    plot_df["Actual"].max(),
                    plot_df["Predicted"].max(),
                )

                fig.add_shape(
                    type="line",
                    x0=minimum,
                    y0=minimum,
                    x1=maximum,
                    y1=maximum,
                    line=dict(dash="dash"),
                )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.markdown("#### Prediction Analysis")

            st.dataframe(
                pd.DataFrame(result["mistakes"]).head(50),
                use_container_width=True,
            )

        elif result["task"] == "Clustering":

            st.markdown("#### Clustering Visualization")

            coordinates = result.get("cluster_coordinates")

            labels = result.get("cluster_labels")

            if coordinates and labels:

                cluster_df = pd.DataFrame(
                    coordinates,
                    columns=["Feature 1", "Feature 2"],
                )

                cluster_df["Cluster"] = [
                    str(value) for value in labels
                ]

                fig = px.scatter(
                    cluster_df,
                    x="Feature 1",
                    y="Feature 2",
                    color="Cluster",
                    title="K-Means Cluster Visualization",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

            else:

                st.info(
                    "The selected dataset did not provide enough "
                    "features for a two-dimensional visualization."
                )

            st.write(
                "The Silhouette Score measures how well-separated "
                "the discovered clusters are. A higher score generally "
                "indicates better-separated clusters."
            )

    except ImportError:

        st.warning(
            "Install Plotly to view interactive charts: "
            "`pip install plotly`"
        )

        if result["task"] == "Classification":

            st.dataframe(
                pd.DataFrame(
                    metrics["Confusion Matrix"],
                    index=metrics["Classes"],
                    columns=metrics["Classes"],
                ),
                use_container_width=True,
            )

        elif result["task"] == "Regression":

            st.dataframe(
                pd.DataFrame(result["mistakes"]).head(50),
                use_container_width=True,
            )

    st.divider()

    st.markdown("#### Experiment Information")

    st.write(f"Experiment ID: {result['experiment_id']}")

    st.write(f"Training time: {result['training_time']} seconds")

    st.write(f"Training records: {result['training_records']}")

    st.write(f"Testing records: {result['testing_records']}")

    st.write(f"Saved model: `{result['model_path']}`")

    st.divider()

    st.success(
        "Your experiment has been saved. "
        "You can revisit it later through Experiment History."
    )

    if st.button(
        "FINISH EXPERIMENT  ✓",
        type="primary",
        use_container_width=True,
    ):

        finish_experiment()


# =====================================================
# MAIN EXPERIMENT LAB
# =====================================================

def render_experiment_lab(dataset_paths):

    initialize_lab()

    render_header()

    step = st.session_state["experiment_step"]

    if step == 1:

        render_dataset_page(dataset_paths)

    elif step == 2:

        render_configuration_page()

    elif step == 3:

        render_training_page()

    elif step == 4:

        render_results_page()
