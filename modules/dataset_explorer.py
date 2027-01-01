
import streamlit as st
import pandas as pd
import os


DATASETS = {
    "Iris": {
        "path": "datasets/iris/iris_extended.csv",
        "target": "species",
        "description": "Explore flower measurements and understand how ML classifies three Iris species.",
        "type": "Classification"
    },
    "Titanic": {
        "path": "datasets/titanic/train.csv",
        "target": "Survived",
        "description": "Explore passenger information and discover patterns related to survival.",
        "type": "Classification"
    },
    "House Pricing": {
        "path": "datasets/house pricing/train.csv",
        "target": "SalePrice",
        "description": "Study property features and understand how they influence house prices.",
        "type": "Regression"
    },
    "Student Performance": {
        "path": "datasets/student performance/StudentPerformanceFactors.csv",
        "target": "Exam_Score",
        "description": "Explore student-related factors and their relationship with exam scores.",
        "type": "Regression"
    },
    "Mall Customers": {
        "path": "datasets/mall customers/Mall_Customers.csv",
        "target": None,
        "description": "Explore customer information and discover groups with similar shopping behaviour.",
        "type": "Clustering"
    }
}


def show_dataset_explorer():

    st.markdown("## Dataset Explorer")
    st.caption("Understand your data before teaching machines to learn.")

    selected = st.selectbox(
        "Choose a dataset",
        list(DATASETS.keys())
    )

    info = DATASETS[selected]

    if not os.path.exists(info["path"]):
        st.error(f"Dataset file not found: {info['path']}")
        return

    try:
        df = pd.read_csv(info["path"])
    except Exception as error:
        st.error(f"Unable to load dataset: {error}")
        return

    st.markdown("---")

    st.markdown(f"### {selected}")
    st.write(info["description"])

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total Records", f"{len(df):,}")

    with c2:
        st.metric("Total Features", len(df.columns))

    with c3:
        st.metric("ML Problem", info["type"])

    st.markdown("### Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### Feature Information")

    feature_info = pd.DataFrame({
        "Feature": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(feature_info, use_container_width=True)

    st.markdown("### Data Quality")

    missing = int(df.isnull().sum().sum())
    total = int(df.size)
    completeness = ((total - missing) / total * 100) if total else 0

    q1, q2 = st.columns(2)

    with q1:
        st.metric("Missing Values", f"{missing:,}")

    with q2:
        st.metric("Data Completeness", f"{completeness:.2f}%")

    if info["target"] and info["target"] in df.columns:
        st.markdown("### Target Feature")
        st.write(f"Selected target: **{info['target']}**")

        st.markdown("### Target Distribution")

        if pd.api.types.is_numeric_dtype(df[info["target"]]):
            st.bar_chart(df[info["target"]].value_counts().sort_index())
        else:
            st.bar_chart(df[info["target"]].value_counts())

    st.markdown("### Statistical Summary")
    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )
