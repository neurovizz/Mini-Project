
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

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
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score
)

from sklearn.decomposition import PCA


# =========================================================
# DATASET CONFIGURATION
# =========================================================

DATASET_CONFIG = {
    "Iris": {
        "target": "species",
        "task": "Classification",
        "description": "Discover how flower measurements help identify species.",
        "features": [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "sepal_area",
            "petal_area"
        ],
        "algorithms": [
            "Decision Tree",
            "Random Forest",
            "Logistic Regression",
            "K-Nearest Neighbors"
        ]
    },

    "Titanic": {
        "target": "Survived",
        "task": "Classification",
        "description": "Explore how passenger information can help predict survival.",
        "features": [
            "Pclass",
            "Sex",
            "Age",
            "SibSp",
            "Parch",
            "Fare",
            "Embarked"
        ],
        "algorithms": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ]
    },

    "House Pricing": {
        "target": "SalePrice",
        "task": "Regression",
        "description": "Learn how property characteristics relate to house prices.",
        "features": [
            "OverallQual",
            "GrLivArea",
            "GarageCars",
            "TotalBsmtSF",
            "YearBuilt",
            "FullBath",
            "LotArea",
            "Neighborhood"
        ],
        "algorithms": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ]
    },

    "Student Performance": {
        "target": "Exam_Score",
        "task": "Regression",
        "description": "Explore how study habits and student information relate to exam scores.",
        "features": [
            "Hours_Studied",
            "Attendance",
            "Previous_Scores",
            "Sleep_Hours",
            "Tutoring_Sessions",
            "Motivation_Level",
            "Access_to_Resources",
            "Parental_Involvement"
        ],
        "algorithms": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ]
    },

    "Mall Customers": {
        "target": None,
        "task": "Clustering",
        "description": "Discover groups of customers with similar characteristics.",
        "features": [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ],
        "algorithms": ["K-Means"]
    }
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def load_learning_dataset(dataset_name, dataset_paths):

    try:
        path = dataset_paths[dataset_name]

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return pd.read_csv(path)

    except Exception as error:
        st.error(f"Unable to load dataset: {error}")
        return None


def make_preprocessor(X, scale_numeric=False):

    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = [
        column for column in X.columns
        if column not in numeric_features
    ]

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers = []

    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(numeric_steps),
                numeric_features
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]),
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def make_model(task, algorithm, parameters, X):

    scale = algorithm in [
        "Logistic Regression",
        "Linear Regression",
        "K-Nearest Neighbors"
    ]

    preprocessor = make_preprocessor(
        X,
        scale_numeric=scale
    )

    if algorithm == "Decision Tree":
        if task == "Classification":
            estimator = DecisionTreeClassifier(
                max_depth=parameters["depth"],
                random_state=42
            )
        else:
            estimator = DecisionTreeRegressor(
                max_depth=parameters["depth"],
                random_state=42
            )

    elif algorithm == "Random Forest":
        if task == "Classification":
            estimator = RandomForestClassifier(
                n_estimators=parameters["trees"],
                max_depth=parameters["depth"],
                random_state=42,
                n_jobs=-1
            )
        else:
            estimator = RandomForestRegressor(
                n_estimators=parameters["trees"],
                max_depth=parameters["depth"],
                random_state=42,
                n_jobs=-1
            )

    elif algorithm == "Logistic Regression":
        estimator = LogisticRegression(
            max_iter=1500
        )

    elif algorithm == "Linear Regression":
        estimator = LinearRegression()

    elif algorithm == "K-Nearest Neighbors":
        estimator = KNeighborsClassifier(
            n_neighbors=parameters["neighbors"]
        )

    else:
        raise ValueError("Unsupported algorithm.")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])


def get_numeric_features(df, excluded=None):

    excluded = excluded or []

    return [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in excluded
    ]


def build_clustering_data(df, features):

    X = df[features].copy()

    numeric = X.select_dtypes(include=np.number).columns.tolist()

    categorical = [
        column for column in features
        if column not in numeric
    ]

    transformers = []

    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric
            )
        )

    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]),
                categorical
            )
        )

    processor = ColumnTransformer(
        transformers=transformers
    )

    transformed = processor.fit_transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return transformed, processor


# =========================================================
# NEW FEATURE: HOW YOUR MODEL LEARNS
# =========================================================

def render_learning_journey(result):

    st.divider()
    st.subheader("06 · How Your Model Learns")

    st.caption(
        "Follow the steps your model completed during this training session."
    )

    task = result["task"]
    algorithm = result["algorithm"]

    # -----------------------------------------------------
    # CLUSTERING LEARNING JOURNEY
    # -----------------------------------------------------

    if task == "Clustering":

        st.info(
            "K-Means is an unsupervised learning algorithm. "
            "It does not use a target column or labelled answers. "
            "Instead, it discovers groups from similarities in the data."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Step 1 · Prepared", len(result["X"]))
        col2.metric("Step 2 · Algorithm", "K-Means")
        col3.metric("Step 3 · Groups", result["cluster_count"])

        silhouette = result.get("silhouette")

        col4.metric(
            "Step 4 · Silhouette",
            f"{silhouette:.3f}" if silhouette is not None else "N/A"
        )

        with st.expander("Step 1 · Prepare customer data"):
            st.write(
                f"The model received {len(result['X']):,} customer records "
                f"and {len(result['features'])} selected features."
            )
            st.write(
                "Missing values were handled, categorical values were "
                "encoded when needed, and numerical features were scaled "
                "so that measurements with larger ranges would not "
                "automatically dominate the distance calculations."
            )

        with st.expander("Step 2 · Discover similarities"):
            st.write(
                "K-Means examines the selected customer characteristics "
                "and represents each customer as a point in the prepared "
                "feature space."
            )
            st.write(
                "It begins with the requested number of cluster centres "
                "and compares customers with those centres."
            )

        with st.expander("Step 3 · Form customer groups"):
            st.write(
                f"The algorithm assigned the {len(result['X']):,} "
                f"customers to {result['cluster_count']} groups."
            )
            st.write(
                "It repeatedly assigns each customer to the nearest "
                "centre and updates the centres based on the assigned "
                "customers until the grouping stabilizes or the "
                "algorithm reaches its stopping condition."
            )

        with st.expander("Step 4 · Evaluate the groups"):
            if silhouette is not None:
                st.write(
                    f"The silhouette score for this run is "
                    f"{silhouette:.3f}."
                )
                st.write(
                    "A higher silhouette score generally indicates "
                    "that groups are more compact and better separated. "
                    "It is a clustering quality measure, not prediction accuracy."
                )
            else:
                st.write(
                    "A silhouette score could not be calculated for "
                    "this result because the grouping did not contain "
                    "a valid number of distinct clusters for that measure."
                )

        return

    # -----------------------------------------------------
    # SUPERVISED LEARNING JOURNEY
    # -----------------------------------------------------

    X_train = result["X_train"]
    X_test = result["X_test"]

    training_count = len(X_train)
    testing_count = len(X_test)

    if task == "Classification":
        score_label = "Testing accuracy"
        score_value = f"{result['testing_accuracy'] * 100:.2f}%"
        training_score = (
            f"{result['training_accuracy'] * 100:.2f}%"
        )
    else:
        score_label = "Testing R²"
        score_value = f"{result['testing_r2']:.3f}"
        training_score = f"{result['training_r2']:.3f}"

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Step 1 · Training", f"{training_count:,}")
    col2.metric("Step 2 · Testing", f"{testing_count:,}")
    col3.metric("Step 3 · Algorithm", algorithm)
    col4.metric(score_label, score_value)

    # -----------------------------------------------------
    # ALGORITHM EXPLANATIONS
    # -----------------------------------------------------

    algorithm_explanations = {
        "Decision Tree": (
            "The Decision Tree learns by asking a sequence of "
            "questions about the input features. It chooses splits "
            "that help separate the training examples into more "
            "useful groups. The final path through the tree produces "
            "a prediction."
        ),

        "Random Forest": (
            "The Random Forest builds multiple decision trees using "
            "different samples and feature choices. For classification, "
            "the trees vote for a class. For regression, their numerical "
            "predictions are combined, usually by averaging."
        ),

        "Logistic Regression": (
            "Logistic Regression learns relationships between input "
            "features and the possible classes. It estimates class "
            "probabilities and uses them to select a predicted class."
        ),

        "K-Nearest Neighbors": (
            "K-Nearest Neighbors keeps the training examples. When a "
            "new example is presented, it finds the closest training "
            "examples and uses their labels to decide the prediction."
        ),

        "Linear Regression": (
            "Linear Regression learns coefficients that describe how "
            "input features relate to a numerical target. It uses the "
            "learned relationship to estimate values for new examples."
        )
    }

    st.markdown("#### Step 1 · Prepare the learning examples")

    st.write(
        f"The selected dataset was divided into {training_count:,} "
        f"training examples and {testing_count:,} testing examples. "
        f"The model learned from the training examples. The testing "
        f"examples were kept aside to evaluate how well it handles "
        f"data it did not train on."
    )

    st.markdown("#### Step 2 · Learn patterns from the data")

    st.write(
        algorithm_explanations.get(
            algorithm,
            "The selected algorithm learns patterns from the training data."
        )
    )

    if algorithm == "Decision Tree":
        depth = result.get("parameters", {}).get("depth")
        st.caption(
            f"Maximum tree depth setting: "
            f"{depth if depth is not None else 'Unlimited'}."
        )

    elif algorithm == "Random Forest":
        parameters = result.get("parameters", {})
        depth = parameters.get("depth")
        st.caption(
            f"Trees used: {parameters.get('trees', 'N/A')} · "
            f"Maximum depth: "
            f"{depth if depth is not None else 'Unlimited'}."
        )

    elif algorithm == "K-Nearest Neighbors":
        neighbors = result.get("parameters", {}).get("neighbors")
        st.caption(
            f"Number of neighbours considered: {neighbors}."
        )

    st.markdown("#### Step 3 · Test with unseen examples")

    st.write(
        f"After training, the model made predictions for "
        f"{testing_count:,} testing examples. These examples were "
        f"not used to fit the model, so they provide a more useful "
        f"check of how it may perform on new data."
    )

    st.markdown("#### Step 4 · Evaluate the learning result")

    if task == "Classification":

        st.write(
            f"The model achieved {result['testing_accuracy'] * 100:.2f}% "
            f"testing accuracy. Its weighted F1 score was "
            f"{result['f1'] * 100:.2f}%, which combines precision and "
            f"recall into one measure."
        )

        st.caption(
            "Accuracy is the proportion of testing predictions that "
            "were correct. Precision and recall provide additional "
            "information about the types of classification errors."
        )

    else:

        st.write(
            f"The model achieved a testing R² of "
            f"{result['testing_r2']:.3f}, with a mean absolute error "
            f"of {result['mae']:,.2f} and a root mean squared error "
            f"of {result['rmse']:,.2f}."
        )

        st.caption(
            "R² describes how much variation is explained by the model. "
            "MAE and RMSE measure prediction errors in the target's units."
        )

    st.success(
        "Your model has completed its learning process. "
        "Continue below to explore its predictions and performance."
    )

# =========================================================
# MAIN LEARNING STUDIO
# =========================================================

def render_learning_studio(dataset_paths):

    st.title("Learning Studio")
    st.caption("YOUR INTERACTIVE MACHINE LEARNING EXPERIENCE")

    st.write(
        "Explore real datasets, train intelligent models, "
        "watch how they learn patterns and understand their predictions."
    )

    st.divider()

    # -----------------------------------------------------
    # DATASET SELECTION
    # -----------------------------------------------------

    st.subheader("Choose your learning experience")

    dataset_name = st.selectbox(
        "Select a dataset",
        list(DATASET_CONFIG.keys()),
        key="studio_dataset"
    )

    config = DATASET_CONFIG[dataset_name]

    st.info(
        f"**{config['task']}** · {config['description']}"
    )

    df = load_learning_dataset(
        dataset_name,
        dataset_paths
    )

    if df is None:
        return

    target = config["target"]
    task = config["task"]

    if target and target not in df.columns:
        st.error(f"Target column '{target}' was not found.")
        return

    # -----------------------------------------------------
    # DATA OVERVIEW
    # -----------------------------------------------------

    st.divider()
    st.subheader("01 · Meet your dataset")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Data Samples", f"{len(df):,}")
    col2.metric("Total Features", len(df.columns))
    col3.metric("Learning Type", task)
    col4.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    with st.expander("Explore dataset examples"):

        st.dataframe(
            df.head(12),
            use_container_width=True
        )

        info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            info,
            use_container_width=True,
            hide_index=True
        )

    # -----------------------------------------------------
    # FEATURE SELECTION
    # -----------------------------------------------------

    st.divider()
    st.subheader("02 · Choose what the model should learn")

    if task != "Clustering":

        available_features = [
            column for column in df.columns
            if column != target
        ]

        defaults = [
            feature
            for feature in config["features"]
            if feature in available_features
        ]

        if not defaults:
            defaults = available_features[:5]

        features = st.multiselect(
            "Select input features",
            available_features,
            default=defaults,
            key=f"features_{dataset_name}"
        )

        if not features:
            st.warning("Select at least one feature.")
            return

        working_df = df[features + [target]].copy()

        if task == "Classification":
            working_df[target] = working_df[target].astype("string")

        else:
            working_df[target] = pd.to_numeric(
                working_df[target],
                errors="coerce"
            )

        working_df = working_df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        working_df = working_df.dropna(
            subset=[target]
        )

        if task == "Regression":
            working_df = working_df[
                working_df[target].notna()
            ]

        X = working_df[features]
        y = working_df[target]

        if len(working_df) < 20:
            st.error("Not enough valid samples for training.")
            return

        if task == "Classification":

            if y.nunique() < 2:
                st.error("The target needs at least two classes.")
                return

            if y.value_counts().min() < 2:
                st.error(
                    "Every class needs at least two examples "
                    "for a stratified train/test split."
                )
                return

    else:

        available_features = [
            column for column in df.columns
            if column != "CustomerID"
        ]

        defaults = [
            feature
            for feature in config["features"]
            if feature in available_features
        ]

        features = st.multiselect(
            "Select customer characteristics",
            available_features,
            default=defaults,
            key="features_Mall_Customers"
        )

        if len(features) < 2:
            st.warning(
                "Select at least two features to discover customer groups."
            )
            return

        X = df[features].copy()

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        X = X.dropna(
            how="all"
        )

        if len(X) < 10:
            st.error("Not enough customer samples.")
            return

    st.caption(
        f"Selected {len(features)} feature(s): "
        + ", ".join(features)
    )

    # -----------------------------------------------------
    # TRAIN / TEST SPLIT
    # -----------------------------------------------------

    st.divider()

    if task != "Clustering":

        st.subheader("03 · Separate learning and testing examples")

        test_percentage = st.slider(
            "Testing data percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key=f"split_{dataset_name}"
        )

        stratify = y if task == "Classification" else None

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_percentage / 100,
                random_state=42,
                stratify=stratify
            )

        except ValueError as error:
            st.error(f"Unable to split data: {error}")
            return

        col1, col2 = st.columns(2)

        col1.metric("Training Examples", len(X_train))
        col2.metric("Testing Examples", len(X_test))

        split_fig = px.pie(
            pd.DataFrame({
                "Group": ["Training", "Testing"],
                "Samples": [len(X_train), len(X_test)]
            }),
            names="Group",
            values="Samples",
            hole=0.55,
            title="How the data is divided"
        )

        st.plotly_chart(
            split_fig,
            use_container_width=True
        )

    else:

        st.subheader("03 · Prepare customer data")

        st.write(
            "Clustering does not require a target column or "
            "a traditional train/test split. K-Means studies "
            "the selected customer characteristics and groups "
            "similar examples together."
        )

    # -----------------------------------------------------
    # ALGORITHM SELECTION
    # -----------------------------------------------------

    st.divider()
    st.subheader("04 · Choose the learning algorithm")

    algorithm = st.selectbox(
        "Learning algorithm",
        config["algorithms"],
        key=f"algorithm_{dataset_name}"
    )

    parameters = {}

    if algorithm == "Decision Tree":

        parameters["depth"] = st.slider(
            "Maximum tree depth",
            1,
            20,
            5,
            key=f"depth_{dataset_name}"
        )

    elif algorithm == "Random Forest":

        col1, col2 = st.columns(2)

        with col1:
            parameters["trees"] = st.slider(
                "Number of trees",
                10,
                200,
                100,
                step=10,
                key=f"trees_{dataset_name}"
            )

        with col2:
            parameters["depth"] = st.slider(
                "Maximum tree depth (0 = unlimited)",
                0,
                20,
                0,
                key=f"rf_depth_{dataset_name}"
            )

        if parameters["depth"] == 0:
            parameters["depth"] = None

    elif algorithm == "K-Nearest Neighbors":

        parameters["neighbors"] = st.slider(
            "Number of neighbours",
            1,
            15,
            5,
            key="mall_knn_neighbors"
        )

    # -----------------------------------------------------
    # CLUSTERING CONFIGURATION
    # -----------------------------------------------------

    if task == "Clustering":

        cluster_count = st.slider(
            "Number of customer groups",
            min_value=2,
            max_value=10,
            value=5,
            key="mall_cluster_count"
        )

    # -----------------------------------------------------
    # TRAIN MODEL
    # -----------------------------------------------------

    st.divider()
    st.subheader("05 · Let the model learn")

    st.write(
        "The model will now study your selected examples "
        "and discover patterns in the data."
    )

    if st.button(
        "TRAIN THE MODEL",
        type="primary",
        use_container_width=True,
        key=f"train_{dataset_name}"
    ):

        try:

            with st.spinner("Learning from your data..."):

                if task == "Clustering":

                    transformed, processor = build_clustering_data(
                        X,
                        features
                    )

                    model = KMeans(
                        n_clusters=cluster_count,
                        random_state=42,
                        n_init=10
                    )

                    labels = model.fit_predict(transformed)

                    unique_labels = np.unique(labels)

                    silhouette = None

                    if len(unique_labels) > 1 and len(unique_labels) < len(labels):
                        silhouette = silhouette_score(
                            transformed,
                            labels
                        )

                    result = {
                        "task": task,
                        "dataset": dataset_name,
                        "features": features,
                        "algorithm": algorithm,
                        "model": model,
                        "processor": processor,
                        "labels": labels,
                        "X": X.copy(),
                        "cluster_count": cluster_count,
                        "silhouette": silhouette
                    }

                else:

                    model = make_model(
                        task,
                        algorithm,
                        parameters,
                        X
                    )

                    model.fit(X_train, y_train)

                    train_predictions = model.predict(X_train)
                    test_predictions = model.predict(X_test)

                    result = {
                        "task": task,
                        "dataset": dataset_name,
                        "features": features,
                        "algorithm": algorithm,
                        "parameters": parameters.copy(),
                        "model": model,
                        "X_train": X_train.copy(),
                        "X_test": X_test.copy(),
                        "y_train": y_train.copy(),
                        "y_test": y_test.copy(),
                        "train_predictions": train_predictions,
                        "test_predictions": test_predictions,
                        "test_percentage": test_percentage
                    }

                    if task == "Classification":

                        result["training_accuracy"] = accuracy_score(
                            y_train,
                            train_predictions
                        )

                        result["testing_accuracy"] = accuracy_score(
                            y_test,
                            test_predictions
                        )

                        result["precision"] = precision_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0
                        )

                        result["recall"] = recall_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0
                        )

                        result["f1"] = f1_score(
                            y_test,
                            test_predictions,
                            average="weighted",
                            zero_division=0
                        )

                    else:

                        result["training_r2"] = r2_score(
                            y_train,
                            train_predictions
                        )

                        result["testing_r2"] = r2_score(
                            y_test,
                            test_predictions
                        )

                        result["mae"] = mean_absolute_error(
                            y_test,
                            test_predictions
                        )

                        result["rmse"] = np.sqrt(
                            mean_squared_error(
                                y_test,
                                test_predictions
                            )
                        )

                st.session_state.learning_result = result

            st.success("Your model has successfully learned!")

        except Exception as error:
            st.error(f"Training failed: {error}")
            return

    # -----------------------------------------------------
    # DISPLAY RESULTS AND CHECK CURRENT SETTINGS
    # -----------------------------------------------------

    result = st.session_state.get("learning_result")

    if not result:
        st.info(
            "Choose your settings and click TRAIN THE MODEL "
            "to begin your learning experience."
        )
        return

    settings_match = (
        result["dataset"] == dataset_name
        and result["task"] == task
        and result["algorithm"] == algorithm
        and result["features"] == features
    )

    if task == "Clustering":

        settings_match = (
            settings_match
            and result.get("cluster_count") == cluster_count
        )

    else:

        settings_match = (
            settings_match
            and result.get("test_percentage") == test_percentage
            and result.get("parameters") == parameters
        )

    if not settings_match:

        st.warning(
            "Your settings have changed. Train the model again "
            "to display results for the current configuration."
        )
        return

    # -----------------------------------------------------
    # NEW: DISPLAY THE LEARNING JOURNEY BEFORE RESULTS
    # -----------------------------------------------------

    render_learning_journey(result)

    # -----------------------------------------------------
    # CLASSIFICATION RESULTS
    # -----------------------------------------------------

    if task == "Classification":

        st.divider()
        st.subheader("07 · What did the model learn?")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Training Accuracy",
            f"{result['training_accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Testing Accuracy",
            f"{result['testing_accuracy'] * 100:.2f}%"
        )

        col3.metric(
            "F1 Score",
            f"{result['f1'] * 100:.2f}%"
        )

        st.write(
            "Training accuracy measures performance on examples "
            "the model learned from. Testing accuracy measures "
            "performance on examples it did not see during training."
        )

        # Confusion matrix

        st.markdown("#### Where did the predictions go?")

        classes = sorted(
            result["y_test"].unique().tolist(),
            key=str
        )

        cm = confusion_matrix(
            result["y_test"],
            result["test_predictions"],
            labels=classes
        )

        cm_fig = px.imshow(
            cm,
            x=[str(value) for value in classes],
            y=[str(value) for value in classes],
            text_auto=True,
            color_continuous_scale="Blues",
            labels={
                "x": "Predicted",
                "y": "Actual",
                "color": "Samples"
            },
            title="Confusion Matrix"
        )

        st.plotly_chart(
            cm_fig,
            use_container_width=True
        )

        st.caption(
            "Values on the diagonal are correct predictions. "
            "Values outside the diagonal are mistakes."
        )

        # Mistake analysis

        st.markdown("#### Understand the mistakes")

        test_results = result["X_test"].copy()

        test_results["Actual"] = result["y_test"].values
        test_results["Predicted"] = result["test_predictions"]

        test_results["Result"] = np.where(
            test_results["Actual"].astype(str)
            == pd.Series(
                result["test_predictions"]
            ).astype(str).values,
            "Correct",
            "Incorrect"
        )

        correct = int(
            (test_results["Result"] == "Correct").sum()
        )

        incorrect = int(
            (test_results["Result"] == "Incorrect").sum()
        )

        col1, col2 = st.columns(2)

        col1.metric("Correct Predictions", correct)
        col2.metric("Incorrect Predictions", incorrect)

        st.dataframe(
            test_results,
            use_container_width=True,
            hide_index=True
        )

        if incorrect:

            with st.expander("View only incorrect predictions"):

                st.dataframe(
                    test_results[
                        test_results["Result"] == "Incorrect"
                    ],
                    use_container_width=True
                )

        else:
            st.success("All testing examples were classified correctly.")

        # Feature importance

        estimator = result["model"].named_steps["model"]

        if hasattr(estimator, "feature_importances_"):

            st.markdown("#### Which features influenced learning?")

            transformed_names = (
                result["model"]
                .named_steps["preprocessor"]
                .get_feature_names_out()
            )

            importance = pd.DataFrame({
                "Feature": transformed_names,
                "Importance": estimator.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            ).head(15)

            importance_fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance"
            )

            st.plotly_chart(
                importance_fig,
                use_container_width=True
            )

            st.caption(
                "Feature importance indicates how much a feature "
                "contributed to the tree model's decisions. "
                "It does not prove cause and effect."
            )

    # -----------------------------------------------------
    # REGRESSION RESULTS
    # -----------------------------------------------------

    elif task == "Regression":

        st.divider()
        st.subheader("07 · How accurate are the predictions?")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Testing R²",
            f"{result['testing_r2']:.3f}"
        )

        col2.metric(
            "Mean Absolute Error",
            f"{result['mae']:,.2f}"
        )

        col3.metric(
            "Root Mean Squared Error",
            f"{result['rmse']:,.2f}"
        )

        st.write(
            "R² indicates how much variation the model explains. "
            "MAE shows the average absolute prediction error. "
            "RMSE gives larger errors more influence."
        )

        # Actual vs predicted

        predictions_df = pd.DataFrame({
            "Actual": result["y_test"].values,
            "Predicted": result["test_predictions"]
        })

        predictions_df["Error"] = (
            predictions_df["Actual"]
            - predictions_df["Predicted"]
        )

        predictions_df["Absolute Error"] = (
            predictions_df["Error"].abs()
        )

        regression_fig = px.scatter(
            predictions_df,
            x="Actual",
            y="Predicted",
            hover_data=["Error"],
            title="Actual Values vs Predicted Values"
        )

        low = min(
            predictions_df["Actual"].min(),
            predictions_df["Predicted"].min()
        )

        high = max(
            predictions_df["Actual"].max(),
            predictions_df["Predicted"].max()
        )

        regression_fig.add_trace(
            go.Scatter(
                x=[low, high],
                y=[low, high],
                mode="lines",
                name="Perfect prediction"
            )
        )

        st.plotly_chart(
            regression_fig,
            use_container_width=True
        )

        st.caption(
            "Points closer to the diagonal line represent "
            "more accurate predictions."
        )

        # Error analysis

        st.markdown("#### Understand prediction errors")

        st.dataframe(
            predictions_df.head(30),
            use_container_width=True,
            hide_index=True
        )

        worst_errors = predictions_df.sort_values(
            "Absolute Error",
            ascending=False
        ).head(10)

        with st.expander("Inspect the 10 largest prediction errors"):

            st.dataframe(
                worst_errors,
                use_container_width=True,
                hide_index=True
            )

        # Feature importance

        estimator = result["model"].named_steps["model"]

        if hasattr(estimator, "feature_importances_"):

            transformed_names = (
                result["model"]
                .named_steps["preprocessor"]
                .get_feature_names_out()
            )

            importance = pd.DataFrame({
                "Feature": transformed_names,
                "Importance": estimator.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            ).head(15)

            st.markdown("#### Features used by the model")

            importance_fig = px.bar(
                importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance"
            )

            st.plotly_chart(
                importance_fig,
                use_container_width=True
            )

    # -----------------------------------------------------
    # CLUSTERING RESULTS
    # -----------------------------------------------------

    else:

        st.divider()
        st.subheader("07 · Discover customer groups")

        labels = result["labels"]

        clustered_df = result["X"].copy()
        clustered_df["Customer Group"] = [
            f"Group {value + 1}"
            for value in labels
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Customer Groups",
            result["cluster_count"]
        )

        col2.metric(
            "Customers Analysed",
            len(clustered_df)
        )

        if result["silhouette"] is not None:

            st.metric(
                "Silhouette Score",
                f"{result['silhouette']:.3f}"
            )

            st.caption(
                "A silhouette score closer to 1 generally indicates "
                "better-separated clusters. It is not an accuracy score."
            )

        # PCA visualization

        transformed, _ = build_clustering_data(
            result["X"],
            result["features"]
        )

        if transformed.shape[1] >= 2:

            pca = PCA(n_components=2)

            coordinates = pca.fit_transform(
                transformed
            )

            plot_df = pd.DataFrame({
                "Component 1": coordinates[:, 0],
                "Component 2": coordinates[:, 1],
                "Customer Group": clustered_df[
                    "Customer Group"
                ].values
            })

            pca_fig = px.scatter(
                plot_df,
                x="Component 1",
                y="Component 2",
                color="Customer Group",
                title="Customer Groups Visualized Using PCA"
            )

            st.plotly_chart(
                pca_fig,
                use_container_width=True
            )

            st.caption(
                "PCA compresses the selected features into two "
                "dimensions for visualization. The clusters were "
                "created using the full selected feature set."
            )

        # Cluster sizes

        st.markdown("#### How many customers are in each group?")

        cluster_sizes = (
            clustered_df["Customer Group"]
            .value_counts()
            .rename_axis("Group")
            .reset_index(name="Customers")
        )

        cluster_fig = px.bar(
            cluster_sizes,
            x="Group",
            y="Customers",
            color="Group",
            title="Customer Distribution"
        )

        st.plotly_chart(
            cluster_fig,
            use_container_width=True
        )

        st.dataframe(
            clustered_df,
            use_container_width=True,
            hide_index=True
        )

        # Cluster profiles

        st.markdown("#### Understand each customer group")

        numeric_columns = clustered_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            profiles = clustered_df.groupby(
                "Customer Group"
            )[numeric_columns].mean().round(2)

            st.dataframe(
                profiles,
                use_container_width=True
            )

    # -----------------------------------------------------
    # LIVE PREDICTION PLAYGROUND
    # -----------------------------------------------------

    st.divider()
    st.subheader("08 · Try it yourself")

    if task != "Clustering":

        st.write(
            "Change the input values and ask your trained model "
            "to make a prediction."
        )

        model = result["model"]

        sample = {}

        for feature in features:

            column = df[feature]

            if pd.api.types.is_numeric_dtype(column):

                valid_values = pd.to_numeric(
                    column,
                    errors="coerce"
                ).dropna()

                if valid_values.empty:
                    continue

                minimum = float(valid_values.min())
                maximum = float(valid_values.max())
                default = float(valid_values.median())

                if minimum == maximum:
                    sample[feature] = minimum
                    st.write(f"**{feature}:** {minimum:g}")
                else:

                    sample[feature] = st.slider(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        key=f"play_{dataset_name}_{feature}"
                    )

            else:

                options = sorted(
                    column.dropna().astype(str).unique().tolist()
                )

                if not options:
                    continue

                sample[feature] = st.selectbox(
                    feature,
                    options,
                    key=f"play_{dataset_name}_{feature}"
                )

        if st.button(
            "PREDICT NEW EXAMPLE",
            use_container_width=True,
            key=f"predict_{dataset_name}"
        ):

            try:

                new_example = pd.DataFrame(
                    [sample],
                    columns=features
                )

                prediction = model.predict(new_example)[0]

                st.success(
                    f"Model prediction: {prediction:,.2f}"
                    if isinstance(prediction, (int, float, np.number))
                    else f"Model prediction: {prediction}"
                )

                if task == "Classification" and hasattr(
                    model.named_steps["model"],
                    "predict_proba"
                ):

                    probabilities = model.predict_proba(
                        new_example
                    )[0]

                    classes = model.named_steps["model"].classes_

                    probability_df = pd.DataFrame({
                        "Class": classes,
                        "Probability": probabilities
                    })

                    probability_fig = px.bar(
                        probability_df,
                        x="Class",
                        y="Probability",
                        color="Class",
                        title="Prediction Probabilities"
                    )

                    probability_fig.update_layout(
                        yaxis_tickformat=".0%",
                        yaxis_range=[0, 1.1]
                    )

                    st.plotly_chart(
                        probability_fig,
                        use_container_width=True
                    )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

    else:

        st.write(
            "Try changing the number of customer groups and "
            "observe how the clustering changes. Train again "
            "to generate the new grouping."
        )

    # -----------------------------------------------------
    # FINAL LEARNING TAKEAWAY
    # -----------------------------------------------------

    st.divider()
    st.subheader("What did you discover?")

    if task == "Classification":

        takeaway = (
            "The model learned patterns from labelled examples "
            "and used those patterns to assign classes to new data."
        )

    elif task == "Regression":

        takeaway = (
            "The model learned relationships between input features "
            "and numerical outcomes, then used those relationships "
            "to estimate values for unseen examples."
        )

    else:

        takeaway = (
            "K-Means grouped customers according to similarities "
            "in their selected characteristics, without needing "
            "pre-existing group labels."
        )

    st.success(takeaway)

    st.caption(
        "This is an educational model trained during your current "
        "Learning Studio session. It does not overwrite your saved "
        "project models or add entries to your experiment history."
    )
