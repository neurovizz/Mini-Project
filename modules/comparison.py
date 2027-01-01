
import json
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.database_manager import get_experiments


# =========================================================
# PAGE CONFIGURATION
# =========================================================

def render_comparison():

    st.markdown(
        """
        <div class="page-heading">
            <div class="eyebrow">MODEL ANALYSIS</div>
            <h1>Compare Experiments</h1>
            <p>Discover which machine learning approach performs best.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    experiments = get_experiments()

    if not experiments:
        st.info(
            "No saved experiments yet. Train and save a model "
            "in Experiment Lab to start comparing results."
        )
        return

    # Keep only experiments with usable dataset and task details.
    valid_experiments = [
        exp for exp in experiments
        if exp.get("dataset_name") and exp.get("task_type")
    ]

    if not valid_experiments:
        st.warning(
            "Saved experiments were found, but they do not contain "
            "enough dataset and task information for comparison."
        )
        return

    # =====================================================
    # DATASET AND TASK FILTERS
    # =====================================================

    st.markdown("### 1. Choose your experiment group")

    dataset_names = sorted({
        exp["dataset_name"] for exp in valid_experiments
    })

    selected_dataset = st.selectbox(
        "Select dataset",
        dataset_names,
        key="comparison_dataset"
    )

    dataset_experiments = [
        exp for exp in valid_experiments
        if exp["dataset_name"] == selected_dataset
    ]

    task_names = sorted({
        str(exp["task_type"]).title()
        for exp in dataset_experiments
    })

    selected_task = st.selectbox(
        "Select machine learning task",
        task_names,
        key="comparison_task"
    )

    # Filter to one dataset and one task.
    comparable_experiments = [
        exp for exp in dataset_experiments
        if str(exp["task_type"]).lower() == selected_task.lower()
    ]

    if len(comparable_experiments) < 2:
        st.warning(
            "You need at least two saved experiments for this "
            "dataset and task before you can compare performance."
        )
        st.caption(
            "Run another experiment using this dataset and task "
            "in Experiment Lab."
        )
        return

    # =====================================================
    # EXPERIMENT SELECTION
    # =====================================================

    st.markdown("### 2. Select experiments")

    experiment_options = {}

    for exp in comparable_experiments:
        label = (
            f"Experiment #{exp['experiment_id']}  |  "
            f"{exp.get('algorithm', 'Unknown algorithm')}  |  "
            f"{exp.get('timestamp', 'Date unavailable')}"
        )
        experiment_options[label] = exp["experiment_id"]

    selected_labels = st.multiselect(
        "Choose at least two experiments",
        options=list(experiment_options.keys()),
        default=list(experiment_options.keys())[:min(
            3, len(experiment_options)
        )],
        key="comparison_selected_experiments"
    )

    selected_ids = [
        experiment_options[label] for label in selected_labels
    ]

    selected_experiments = [
        exp for exp in comparable_experiments
        if exp["experiment_id"] in selected_ids
    ]

    if len(selected_experiments) < 2:
        st.info("Select at least two experiments to see the comparison.")
        return

    st.divider()

    # =====================================================
    # EXPERIMENT OVERVIEW
    # =====================================================

    st.markdown("### 3. Experiment overview")

    overview_rows = []

    for exp in selected_experiments:
        overview_rows.append({
            "Experiment ID": f"#{exp['experiment_id']}",
            "Algorithm": exp.get("algorithm", "Unknown"),
            "Experiment Type": exp.get("experiment_type", "baseline"),
            "Date": exp.get("timestamp", "—"),
            "Training Time (s)": exp.get("training_time"),
        })

    overview_df = pd.DataFrame(overview_rows)

    st.dataframe(
        overview_df,
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # METRIC PREPARATION
    # =====================================================

    def clean_metric_name(name):
        return str(name).replace("_", " ").replace("-", " ").title()

    def get_metric_value(metrics, metric_name):
        """Safely retrieve a numeric metric value."""
        value = metrics.get(metric_name)

        if isinstance(value, bool):
            return None

        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    metric_names = sorted({
        key
        for exp in selected_experiments
        for key in (exp.get("metrics") or {}).keys()
    })

    # Keep metrics that have numeric values.
    numeric_metrics = []

    for metric in metric_names:
        values = [
            get_metric_value(exp.get("metrics") or {}, metric)
            for exp in selected_experiments
        ]

        if any(value is not None for value in values):
            numeric_metrics.append(metric)

    if not numeric_metrics:
        st.warning(
            "No numeric evaluation metrics were found in these "
            "experiments. Check that the experiments were saved "
            "with their evaluation results."
        )
        return

    # =====================================================
    # METRIC COMPARISON TABLE
    # =====================================================

    st.markdown("### 4. Performance comparison")

    comparison_rows = []

    for exp in selected_experiments:
        row = {
            "Experiment": f"#{exp['experiment_id']}",
            "Algorithm": exp.get("algorithm", "Unknown"),
        }

        metrics = exp.get("metrics") or {}

        for metric in numeric_metrics:
            value = get_metric_value(metrics, metric)
            row[clean_metric_name(metric)] = (
                round(value, 4) if value is not None else "—"
            )

        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # VISUAL COMPARISON
    # =====================================================

    st.markdown("### 5. Visual performance analysis")

    selected_metric = st.selectbox(
        "Choose a metric to visualize",
        numeric_metrics,
        format_func=clean_metric_name,
        key="comparison_metric"
    )

    chart_rows = []

    for exp in selected_experiments:
        value = get_metric_value(
            exp.get("metrics") or {},
            selected_metric
        )

        if value is not None:
            chart_rows.append({
                "Experiment": f"#{exp['experiment_id']}",
                "Algorithm": exp.get("algorithm", "Unknown"),
                "Metric Value": value
            })

    if chart_rows:
        chart_df = pd.DataFrame(chart_rows)

        fig = px.bar(
            chart_df,
            x="Algorithm",
            y="Metric Value",
            color="Algorithm",
            text="Metric Value",
            hover_data=["Experiment"],
            title=f"{clean_metric_name(selected_metric)} Comparison"
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside"
        )

        fig.update_layout(
            showlegend=False,
            height=420,
            xaxis_title="Machine Learning Algorithm",
            yaxis_title=clean_metric_name(selected_metric),
            margin=dict(t=65, b=40, l=20, r=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # BEST RESULT
    # =====================================================

    st.markdown("### 6. Best-performing experiment")

    # Metrics where a lower value is generally better.
    lower_is_better = {
        "mae",
        "mean_absolute_error",
        "mse",
        "mean_squared_error",
        "rmse",
        "root_mean_squared_error",
        "loss",
        "log_loss",
        "logloss",
        "inertia"
    }

    # Choose a suitable primary metric when available.
    preferred_metrics = {
        "classification": [
            "accuracy", "f1", "f1_score", "weighted_f1",
            "precision", "recall"
        ],
        "regression": [
            "r2", "r2_score", "mae", "mean_absolute_error",
            "rmse", "root_mean_squared_error"
        ],
        "clustering": [
            "silhouette_score", "silhouette"
        ]
    }

    task_key = selected_task.lower()
    preferred = preferred_metrics.get(task_key, [])

    primary_metric = next(
        (
            metric for metric in preferred
            if metric in numeric_metrics
        ),
        selected_metric
    )

    best_candidates = []

    for exp in selected_experiments:
        value = get_metric_value(
            exp.get("metrics") or {},
            primary_metric
        )

        if value is not None:
            best_candidates.append((exp, value))

    if best_candidates:
        metric_key = primary_metric.lower()

        if metric_key in lower_is_better:
            best_exp, best_value = min(
                best_candidates,
                key=lambda item: item[1]
            )
            direction = "lowest"
        else:
            best_exp, best_value = max(
                best_candidates,
                key=lambda item: item[1]
            )
            direction = "highest"

        st.success(
            f"Experiment #{best_exp['experiment_id']} "
            f"({best_exp.get('algorithm', 'Unknown')}) "
            f"has the {direction} {clean_metric_name(primary_metric)} "
            f"among the selected experiments."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Algorithm",
            best_exp.get("algorithm", "Unknown")
        )

        col2.metric(
            clean_metric_name(primary_metric),
            f"{best_value:.4f}"
        )

        col3.metric(
            "Experiment ID",
            f"#{best_exp['experiment_id']}"
        )

    else:
        st.info("A best result could not be identified for this metric.")

    # =====================================================
    # PARAMETERS AND NOTES
    # =====================================================

    st.divider()
    st.markdown("### 7. Model configuration details")

    for exp in selected_experiments:
        with st.expander(
            f"Experiment #{exp['experiment_id']} — "
            f"{exp.get('algorithm', 'Unknown')}"
        ):
            st.markdown("**Parameters**")
            st.json(exp.get("parameters") or {})

            st.markdown("**Saved notes**")
            notes = exp.get("notes")

            if notes:
                st.write(notes)
            else:
                st.caption("No additional notes were saved.")

            st.markdown("**Saved model**")
            model_path = exp.get("model_path")

            if model_path:
                st.code(str(model_path))
            else:
                st.caption("No model file path was saved.")

    st.caption(
        "Comparison uses saved experiment results. "
        "The best result is selected using the available task metric; "
        "it is not a guarantee of performance on unseen data."
    )
