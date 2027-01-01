
import streamlit as st
import pandas as pd
from pathlib import Path
import json

from modules.experiment_lab import render_experiment_lab
from modules.comparison import render_comparison
from modules.learning import render_learning_studio

from modules.database_manager import (
    get_experiments,
    get_unlock_status
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ML Learning Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# DATASET PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATHS = {
    "Iris": BASE_DIR / "datasets" / "iris" / "iris_extended.csv",
    "Titanic": BASE_DIR / "datasets" / "titanic" / "train.csv",
    "House Pricing": BASE_DIR / "datasets" / "house pricing" / "train.csv",
    "Student Performance": BASE_DIR / "datasets" / "student performance" / "StudentPerformanceFactors.csv",
    "Mall Customers": BASE_DIR / "datasets" / "mall customers" / "Mall_Customers.csv"
}


# =====================================================
# DATASET LOADER
# =====================================================

@st.cache_data
def load_dataset(dataset_name):

    file_path = DATASET_PATHS[dataset_name]

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path)


# =====================================================
# SESSION STATE
# =====================================================

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"

if "navigation" not in st.session_state:
    st.session_state.navigation = "Dashboard"


# =====================================================
# DATABASE INFORMATION
# =====================================================

try:

    experiments = get_experiments()
    unlock_status = get_unlock_status()

    saved_experiment_count = len(experiments)

except Exception as error:

    experiments = []

    unlock_status = {
        "completed": 0,
        "required": 3,
        "remaining": 3,
        "unlocked": False
    }

    saved_experiment_count = 0

    st.error(
        f"Database connection problem: {error}"
    )


# =====================================================
# CUSTOM STYLING
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #171416;
    color: #F5ECE9;
}

section[data-testid="stSidebar"] {
    background-color: #21191D;
    border-right: 1px solid #49343B;
}

h1, h2, h3 {
    color: #F0C9B8;
}

p, label {
    color: #E8DCD8;
}

.stButton > button {
    background: linear-gradient(100deg, #A96F69, #D6A28F);
    color: #21191D;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #F0C9B8;
    color: #21191D;
}

[data-testid="stMetric"] {
    background-color: #282025;
    border: 1px solid #49343B;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #F0C9B8;
}

hr {
    border-color: #49343B;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# NAVIGATION
# =====================================================

pages = [
    "Dashboard",
    "Dataset Explorer",
    "Compare Experiments",
    "Experiment History",
    "Learning Studio"
]


def open_page(page):
    # Only change active_page.
    # Never modify the navigation widget key here.
    st.session_state.active_page = page


def sidebar_changed():
    st.session_state.active_page = st.session_state.navigation


def return_to_dashboard():
    st.session_state.active_page = "Dashboard"
    st.rerun()


# =====================================================
# REUSABLE DATASET PREVIEW
# =====================================================

def show_dataset_preview(df):

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Rows",
        f"{df.shape[0]:,}"
    )

    col2.metric(
        "Total Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    with st.expander("View column information"):

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🧠 ML Learning Studio")

    st.caption("YOUR AI LABORATORY")

    st.divider()

    st.radio(
        "WORKSPACE",
        pages,
        key="navigation",
        on_change=sidebar_changed,
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("AI/ML LAB")
    st.caption("Interactive Machine Learning Platform")


selected_page = st.session_state.active_page



# =====================================================
# DASHBOARD
# =====================================================

if selected_page == "Dashboard":

    st.caption("WELCOME TO YOUR PERSONAL ML LABORATORY")

    st.title("Understand. Experiment. Discover.")

    st.write(
        "Explore real datasets, train intelligent models, "
        "compare algorithms and discover how machine learning "
        "learns from data."
    )

    st.divider()

    # =================================================
    # LAB OVERVIEW
    # =================================================

    st.subheader("Your Laboratory at a Glance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Available Datasets", "05")
    col2.metric("ML Algorithms", "06")
    col3.metric("Saved Experiments", saved_experiment_count)

    st.divider()

    # =================================================
    # FEATURED LEARNING STUDIO
    # =================================================

    st.markdown(
        """
        <div style="
            background: linear-gradient(120deg, #241C20, #39252D);
            border: 1px solid #A77C70;
            border-radius: 16px;
            padding: 28px;
            margin-bottom: 12px;
        ">
            <div style="
                color: #D9AD9E;
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 2px;
                margin-bottom: 12px;
            ">
                ✦ YOUR FEATURED EXPERIENCE
            </div>
            <div style="
                color: #F5E9E3;
                font-size: 30px;
                font-weight: 700;
                margin-bottom: 8px;
            ">
                Learning Studio
            </div>
            <div style="
                color: #D7C7C1;
                font-size: 16px;
                line-height: 1.6;
            ">
                See how machines learn from data.
                Explore training, discover patterns,
                test predictions and understand mistakes
                through interactive visual experiments.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "✦  EXPLORE LEARNING STUDIO",
        use_container_width=True,
        type="primary",
        key="featured_learning_studio"
    ):
        open_page("Learning Studio")
        st.rerun()

    st.caption(
        "A hands-on experience designed to help you understand "
        "what happens inside a machine learning model."
    )

    st.divider()

    # =================================================
    # EXPERIMENT LAB
    # =================================================

    st.subheader("Ready to Experiment?")

    st.write(
        "Move beyond observation. Train your own models, "
        "experiment with algorithms and explore their performance."
    )

    if st.button(
        "🚀 START EXPERIMENT",
        use_container_width=True,
        key="start_experiment"
    ):
        open_page("Experiment Lab")
        st.rerun()

    st.divider()

    # =================================================
    # CUSTOM DATASET ACCESS
    # =================================================

    st.subheader("Custom Dataset Access")

    completed = unlock_status["completed"]
    required = unlock_status["required"]

    st.write(
        f"Successful built-in experiments: "
        f"**{completed}/{required}**"
    )

    if required > 0:
        st.progress(min(completed / required, 1.0))

    if unlock_status["unlocked"]:
        st.success("Custom dataset upload is unlocked!")
    else:
        st.info(
            f"Complete {unlock_status['remaining']} more "
            "successful built-in dataset experiment(s) "
            "to unlock custom uploads."
        )

    st.divider()

    # =================================================
    # OTHER WORKSPACE TOOLS
    # =================================================

    st.subheader("Explore Your Workspace")

    st.caption(
        "Everything you need to explore, compare and review "
        "your machine learning experiments."
    )

    features = [
        (
            "📂",
            "Dataset Explorer",
            "Discover datasets, features and patterns."
        ),
        (
            "⚖️",
            "Compare Experiments",
            "Compare different models side by side."
        ),
        (
            "🕘",
            "Experiment History",
            "Revisit your saved machine learning experiments."
        )
    ]

    for i in range(0, len(features), 2):

        col1, col2 = st.columns(2)

        for col, feature in zip(
            [col1, col2],
            features[i:i + 2]
        ):

            icon, title, description = feature

            with col:

                with st.container(border=True):

                    st.subheader(f"{icon} {title}")

                    st.write(description)

                    if st.button(
                        f"Explore {title} ↗",
                        key=f"open_{title}",
                        use_container_width=True
                    ):
                        open_page(title)
                        st.rerun()

# =====================================================
# EXPERIMENT LAB
# =====================================================

elif selected_page == "Experiment Lab":

    # Only one Experiment Lab interface.
    render_experiment_lab(DATASET_PATHS)


# =====================================================
# DATASET EXPLORER
# =====================================================

elif selected_page == "Dataset Explorer":

    st.title("📂 Dataset Explorer")

    st.write(
        "Explore the datasets available in your ML laboratory."
    )

    selected_dataset = st.selectbox(
        "Select a dataset to explore",
        list(DATASET_PATHS.keys()),
        key="explorer_dataset"
    )

    try:

        df = load_dataset(selected_dataset)

        st.success(
            f"{selected_dataset} dataset loaded successfully!"
        )

        show_dataset_preview(df)

    except Exception as error:

        st.error(
            f"Unable to load dataset: {error}"
        )

    st.divider()
    back_col, finish_col = st.columns(2)

    with back_col:
        if st.button("← Back", key="dataset_explorer_back", use_container_width=True):
            return_to_dashboard()

    with finish_col:
        if st.button("✓ Finish", key="dataset_explorer_finish", use_container_width=True):
            return_to_dashboard()


# =====================================================
# COMPARE EXPERIMENTS
# =====================================================

elif selected_page == "Compare Experiments":

    render_comparison()

    st.divider()
    if st.button("✓ Finish", key="compare_experiments_finish", use_container_width=True):
        return_to_dashboard()

# =====================================================
# EXPERIMENT HISTORY
# =====================================================

elif selected_page == "Experiment History":

    st.title("🕘 Experiment History")

    st.write(
        "Your previously saved machine learning experiments."
    )

    try:

        history = get_experiments()

        if history:

            history_df = pd.DataFrame([
                {
                    "Experiment ID": item["experiment_id"],
                    "Date": item["timestamp"],
                    "Dataset": item["dataset_name"],
                    "Algorithm": item["algorithm"],
                    "Type": item["experiment_type"],
                    "Metrics": json.dumps(item["metrics"])
                }
                for item in history
            ])

            st.dataframe(
                history_df,
                use_container_width=True
            )

        else:

            st.info(
                "No saved experiments found."
            )

    except Exception as error:

        st.error(
            f"Unable to load experiment history: {error}"
        )

    st.divider()
    back_col, finish_col = st.columns(2)

    with back_col:
        if st.button("← Back", key="experiment_history_back", use_container_width=True):
            return_to_dashboard()

    with finish_col:
        if st.button("✓ Finish", key="experiment_history_finish", use_container_width=True):
            return_to_dashboard()


# =====================================================
# LEARNING STUDIO
# =====================================================

elif selected_page == "Learning Studio":

    render_learning_studio(DATASET_PATHS)

    st.divider()
    if st.button(
        "✓ Finish & Return to Dashboard",
        key="learning_studio_finish",
        use_container_width=True
    ):
        return_to_dashboard()
