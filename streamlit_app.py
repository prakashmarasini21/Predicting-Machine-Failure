from pathlib import Path
import importlib
import json
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Maintenance Intelligence",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 Predictive Maintenance Intelligence")
st.caption(
    "Machine-failure risk estimation using machine operating "
    "conditions and sensor data."
)


# ============================================================
# 2. FIND PROJECT FILES
# Expected structure:
# repository/
# ├── streamlit_app.py
# ├── models/predictive_maintenance_model.joblib
# └── outputs/test_metrics.json
# ============================================================

APP_DIR = Path(__file__).resolve().parent

ROOT_CANDIDATES = [
    APP_DIR,
    APP_DIR.parent,
    *APP_DIR.parents,
]

# Remove duplicate paths while preserving order.
ROOT_CANDIDATES = list(dict.fromkeys(ROOT_CANDIDATES))

ROOT = next(
    (
        folder
        for folder in ROOT_CANDIDATES
        if (
            folder / "models" / "predictive_maintenance_model.joblib"
        ).is_file()
    ),
    APP_DIR,
)

MODEL_PATH = (
    ROOT / "models" / "predictive_maintenance_model.joblib"
)
OUTPUTS_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUTS_DIR / "test_metrics.json"
COMPARISON_PATH = (
    OUTPUTS_DIR / "model_comparison_validation.csv"
)

CHARTS = [
    ("confusion_matrix.png", "Confusion Matrix"),
    ("roc_curve.png", "ROC Curve"),
    ("precision_recall_curve.png", "Precision-Recall Curve"),
    ("feature_importance.png", "Feature Importance"),
    ("model_comparison.png", "Model Comparison"),
]


# ============================================================
# 3. FEATURE PREPARATION
# Keep these calculations consistent with model training.
# ============================================================

REQUIRED_INPUT_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

EXCLUDED_COLUMNS = [
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Validate sensor columns and create the model's engineered features."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    frame = data.copy()
    frame.columns = frame.columns.astype(str).str.strip()

    missing = [
        col for col in REQUIRED_INPUT_COLUMNS
        if col not in frame.columns
    ]
    if missing:
        raise ValueError(
            "The uploaded data is missing required columns: "
            + ", ".join(missing)
        )

    frame = frame.drop(
        columns=[
            col for col in EXCLUDED_COLUMNS
            if col in frame.columns
        ],
        errors="ignore",
    )

    frame["Type"] = frame["Type"].astype(str).str.strip().str.upper()
    invalid_types = sorted(set(frame["Type"].dropna()) - {"L", "M", "H"})
    if invalid_types:
        raise ValueError(
            "Invalid Type value(s): "
            + ", ".join(invalid_types)
            + ". Use L, M, or H."
        )

    numeric_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]

    for col in numeric_columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    if frame[numeric_columns].isna().any().any():
        bad_columns = frame[numeric_columns].columns[
            frame[numeric_columns].isna().any()
        ].tolist()
        raise ValueError(
            "Missing or non-numeric sensor values in: "
            + ", ".join(bad_columns)
        )

    if not np.isfinite(frame[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Sensor measurements must contain finite numbers.")

    frame["Temperature difference [K]"] = (
        frame["Process temperature [K]"]
        - frame["Air temperature [K]"]
    )

    frame["Estimated power [W]"] = (
        frame["Torque [Nm]"]
        * (2 * np.pi * frame["Rotational speed [rpm]"] / 60)
    )

    return frame


# ============================================================
# 4. LOAD MODEL AND METRICS
# Cache key includes file modification time and file size so a
# replaced model file is not silently reused from the old cache.
# ============================================================

@st.cache_resource(show_spinner="Loading the trained prediction model...")
def load_model(model_path: str, modified_time: float, file_size: int):
    del modified_time, file_size  # Included to invalidate the cache.
    return joblib.load(model_path)


def load_metrics():
    if not METRICS_PATH.is_file():
        return {}

    try:
        with METRICS_PATH.open("r", encoding="utf-8") as file:
            result = json.load(file)
        if not isinstance(result, dict):
            raise ValueError("The metrics JSON must contain an object.")
        return result
    except Exception as exc:
        st.warning(f"Evaluation metrics could not be read: {exc}")
        return {}


# ============================================================
# 5. REQUIRED MODEL CHECK AND CLEAR DIAGNOSTICS
# ============================================================

if not MODEL_PATH.is_file():
    st.error("The trained model file was not found.")
    st.markdown(
        """
        Place the model in this location inside your repository:

        `models/predictive_maintenance_model.joblib`

        Check that the folder and filename use the exact spelling shown.
        """
    )
    st.code(f"Application folder: {APP_DIR}\nProject root detected: {ROOT}")
    st.stop()

model_stat = MODEL_PATH.stat()

try:
    model = load_model(
        str(MODEL_PATH),
        model_stat.st_mtime,
        model_stat.st_size,
    )
except Exception:
    st.error("The model file exists, but it could not be loaded.")
    st.markdown(
        """
        This commonly happens when a model saved with one version of
        scikit-learn is loaded with a different version. The app cannot
        safely repair an incompatible serialized model automatically.

        Compare the scikit-learn version used in the training notebook
        with the version installed by Streamlit Cloud. They should match.
        If they do not, install the training version in the app environment,
        restart the training runtime, retrain/re-export the model, and
        replace the repository's model file.
        """
    )

    st.subheader("Runtime diagnostics")
    st.write("Python:", sys.version)
    st.write("Scikit-learn:", sklearn.__version__)
    st.write("Scikit-learn location:", sklearn.__file__)
    st.write("Joblib:", joblib.__version__)
    st.write("Model file:", str(MODEL_PATH))
    st.write("Model size:", f"{model_stat.st_size:,} bytes")

    try:
        column_transformer_module = importlib.import_module(
            "sklearn.compose._column_transformer"
        )
        st.write(
            "Scikit-learn _RemainderColsList available:",
            hasattr(column_transformer_module, "_RemainderColsList"),
        )
    except Exception as diagnostic_error:
        st.write("Additional diagnostic:", str(diagnostic_error))

    with st.expander("Show full model-loading error"):
        st.code(traceback.format_exc())

    st.stop()


metrics = load_metrics()

# Use the saved threshold if present; otherwise use a neutral default.
try:
    saved_threshold = float(metrics.get("threshold", 0.50))
except (TypeError, ValueError):
    saved_threshold = 0.50

if not 0.0 < saved_threshold < 1.0:
    saved_threshold = 0.50


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🏭 Maintenance AI")
    st.caption("Equipment Failure Prediction")
    st.divider()

    st.success("Prediction model loaded")

    st.write("**Model file**")
    st.caption(MODEL_PATH.name)

    if metrics.get("selected_model"):
        st.write("**Selected algorithm**")
        st.write(str(metrics["selected_model"]))

    st.write("**Default decision threshold**")
    st.write(f"{saved_threshold:.2f}")

    st.divider()
    st.caption(
        "Predictions are estimates. Review alerts alongside sensor "
        "quality checks and qualified maintenance inspections."
    )


# ============================================================
# 7. MODEL PREDICTION HELPERS
# ============================================================

def predict_failure_probabilities(features: pd.DataFrame) -> np.ndarray:
    """Return the model's probability for the failure class."""
    expected_columns = getattr(model, "feature_names_in_", None)

    if expected_columns is not None:
        expected_columns = list(expected_columns)
        missing_model_features = [
            col for col in expected_columns
            if col not in features.columns
        ]
        if missing_model_features:
            raise ValueError(
                "The model expects feature(s) that were not generated: "
                + ", ".join(missing_model_features)
                + ". Check that the app's feature engineering matches "
                  "the training notebook."
            )
        features = features.reindex(columns=expected_columns)

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "The loaded model does not support predict_proba(). "
            "Export the fitted probability-enabled pipeline."
        )

    probabilities = np.asarray(model.predict_proba(features))

    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("The model did not return two-class probabilities.")

    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError("The loaded model does not contain failure class 1.")

    failure_column = classes.index(1)
    return probabilities[:, failure_column].astype(float)


def make_prediction_output(
    original_data: pd.DataFrame,
    probabilities: np.ndarray,
    threshold_value: float,
) -> pd.DataFrame:
    output = original_data.copy()
    output["Predicted failure probability"] = probabilities
    output["Predicted failure"] = (
        probabilities >= threshold_value
    ).astype(int)
    output["Risk flag"] = np.where(
        probabilities >= threshold_value,
        "Higher predicted risk",
        "Lower predicted risk",
    )
    return output


def display_metric(column, label: str, key: str, help_text: str = ""):
    value = metrics.get(key)
    if value is None:
        column.metric(label, "Not available")
        return
    try:
        column.metric(label, f"{float(value):.3f}", help=help_text or None)
    except (TypeError, ValueError):
        column.metric(label, "Not available")


# ============================================================
# 8. APPLICATION TABS
# ============================================================

tab_predict, tab_performance, tab_batch, tab_about = st.tabs(
    [
        "🔎 Predict Equipment Risk",
        "📊 Model Performance",
        "📁 Batch Predictions",
        "ℹ️ About",
    ]
)


# ============================================================
# 9. INDIVIDUAL PREDICTION
# ============================================================

with tab_predict:
    st.subheader("Equipment Operating Measurements")
    st.write(
        "Enter the machine's current operating measurements to estimate "
        "its probability of failure."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        equipment_type = st.selectbox("Product Type", ["L", "M", "H"])
        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=295.0,
            max_value=305.0,
            value=300.0,
            step=0.1,
        )

    with col2:
        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=305.0,
            max_value=315.0,
            value=310.0,
            step=0.1,
        )
        rpm = st.number_input(
            "Rotational Speed (rpm)",
            min_value=1000,
            max_value=3000,
            value=1500,
            step=10,
        )

    with col3:
        torque = st.number_input(
            "Torque (Nm)",
            min_value=3.0,
            max_value=80.0,
            value=40.0,
            step=0.1,
        )
        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100,
            step=1,
        )

    threshold = st.slider(
        "Failure Alert Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(np.clip(saved_threshold, 0.05, 0.95)),
        step=0.01,
        help=(
            "A lower threshold creates more alerts; a higher threshold "
            "requires a higher estimated probability to trigger an alert."
        ),
    )

    if st.button(
        "Predict Failure Risk",
        type="primary",
        use_container_width=True,
    ):
        input_row = pd.DataFrame(
            [
                {
                    "Type": equipment_type,
                    "Air temperature [K]": air_temp,
                    "Process temperature [K]": process_temp,
                    "Rotational speed [rpm]": rpm,
                    "Torque [Nm]": torque,
                    "Tool wear [min]": tool_wear,
                }
            ]
        )

        try:
            prepared = engineer_features(input_row)
            probability = float(
                predict_failure_probabilities(prepared)[0]
            )
            is_failure = probability >= threshold

            st.divider()
            result_col, explanation_col = st.columns([1, 2])

            with result_col:
                st.metric(
                    "Estimated Failure Probability",
                    f"{probability:.1%}",
                )
                st.metric("Alert Threshold", f"{threshold:.0%}")

            with explanation_col:
                if is_failure:
                    st.error("⚠️ HIGHER PREDICTED FAILURE RISK")
                    st.write(
                        "The estimated probability meets or exceeds "
                        "the selected alert threshold."
                    )
                    st.write(
                        "Suggested next step: verify the sensor readings "
                        "and arrange a qualified equipment inspection."
                    )
                else:
                    st.success("✅ LOWER PREDICTED FAILURE RISK")
                    st.write(
                        "The estimated probability is below the selected "
                        "alert threshold."
                    )
                    st.write(
                        "Continue routine monitoring and follow the "
                        "established maintenance schedule."
                    )

            st.progress(float(np.clip(probability, 0.0, 1.0)))
            st.caption(
                "This is a model estimate, not a guarantee of failure "
                "or a calibrated real-world risk."
            )

        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


# ============================================================
# 10. MODEL PERFORMANCE
# ============================================================

with tab_performance:
    st.subheader("Model Evaluation Results")

    if not metrics:
        st.info(
            "Evaluation metrics are not available. The prediction feature "
            "can still be used because the trained model loaded successfully."
        )
    else:
        st.caption(
            "The following values are read from outputs/test_metrics.json."
        )

        row1 = st.columns(4)
        display_metric(
            row1[0], "Precision", "precision",
            "Share of predicted failures that were actual failures."
        )
        display_metric(
            row1[1], "Recall", "recall",
            "Share of actual failures detected by the model."
        )
        display_metric(
            row1[2], "F1-Score", "f1",
            "Harmonic mean of precision and recall."
        )
        display_metric(
            row1[3], "Accuracy", "accuracy",
            "Overall share of correct predictions."
        )

        row2 = st.columns(3)
        display_metric(row2[0], "ROC-AUC", "roc_auc")
        display_metric(
            row2[1], "PR-AUC", "pr_auc",
            "Useful when failure cases are relatively uncommon."
        )
        row2[2].metric("Decision Threshold", f"{saved_threshold:.2f}")

        selected_model = metrics.get("selected_model", "Not specified")
        test_rows = metrics.get("test_rows")
        test_failures = metrics.get("test_failures")

        details = [f"Selected model: {selected_model}"]
        if test_rows is not None:
            details.append(f"Test records: {int(test_rows):,}")
        if test_failures is not None:
            details.append(f"Actual failures: {int(test_failures):,}")
        st.info(" | ".join(details))

    st.divider()
    st.subheader("Evaluation Charts")

    available_charts = [
        (filename, caption)
        for filename, caption in CHARTS
        if (OUTPUTS_DIR / filename).is_file()
    ]

    if available_charts:
        for index in range(0, len(available_charts), 2):
            chart_cols = st.columns(2)
            for col, (filename, caption) in zip(
                chart_cols, available_charts[index:index + 2]
            ):
                col.image(
                    str(OUTPUTS_DIR / filename),
                    caption=caption,
                    use_container_width=True,
                )
    else:
        st.caption("No evaluation chart images were found in the outputs folder.")

    if COMPARISON_PATH.is_file():
        st.subheader("Model Comparison")
        try:
            comparison = pd.read_csv(COMPARISON_PATH)
            st.dataframe(comparison, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not read the model comparison file: {exc}")


# ============================================================
# 11. ADVANCED BATCH ANALYTICS DASHBOARD
# ============================================================

with tab_batch:
    st.subheader("Predictive Maintenance Dashboard")
    st.write(
        "Upload machine operating records to review predicted risk, "
        "compare equipment groups, and export the results."
    )

    st.markdown(
        """
        **Required CSV columns**
        - `Type` (L, M, or H)
        - `Air temperature [K]`
        - `Process temperature [K]`
        - `Rotational speed [rpm]`
        - `Torque [Nm]`
        - `Tool wear [min]`

        Optional identifier columns such as `UDI` and `Product ID` are
        retained in the results but are not used as model inputs.
        """
    )

    dashboard_col1, dashboard_col2 = st.columns([2, 1])
    with dashboard_col1:
        uploaded_file = st.file_uploader(
            "Upload Machine Sensor Data (CSV)",
            type=["csv"],
            key="dashboard_batch_csv",
        )
    with dashboard_col2:
        batch_threshold = st.slider(
            "Failure Alert Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(np.clip(saved_threshold, 0.05, 0.95)),
            step=0.01,
            key="dashboard_batch_threshold",
            help=(
                "Records at or above this estimated probability are "
                "classified as higher predicted risk."
            ),
        )

    if uploaded_file is None:
        st.info(
            "Upload a CSV file to populate the dashboard with batch "
            "predictions and analytics."
        )
        st.markdown(
            """
            **Dashboard features**
            - Total records and predicted risk counts
            - Average estimated failure probability
            - Risk distribution and probability histogram
            - Product-type comparison
            - Filterable prediction results and CSV export
            """
        )
    else:
        try:
            batch_data = pd.read_csv(uploaded_file)
            if batch_data.empty:
                raise ValueError("The uploaded CSV contains no records.")

            batch_features = engineer_features(batch_data)
            batch_probabilities = predict_failure_probabilities(
                batch_features
            )
            results = make_prediction_output(
                batch_data,
                batch_probabilities,
                batch_threshold,
            )

            higher_risk_count = int(
                (results["Predicted failure"] == 1).sum()
            )
            lower_risk_count = int(len(results) - higher_risk_count)
            average_probability = float(
                results["Predicted failure probability"].mean()
            )
            high_risk_share = (
                higher_risk_count / len(results) if len(results) else 0.0
            )

            st.divider()
            st.subheader("Dashboard Overview")

            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Records Analyzed", f"{len(results):,}")
            kpi2.metric("Higher-Risk Flags", f"{higher_risk_count:,}")
            kpi3.metric("Lower-Risk Records", f"{lower_risk_count:,}")
            kpi4.metric(
                "Average Failure Probability",
                f"{average_probability:.1%}",
            )

            st.progress(float(np.clip(high_risk_share, 0.0, 1.0)))
            st.caption(
                f"{high_risk_share:.1%} of uploaded records were flagged "
                f"at the selected {batch_threshold:.0%} threshold."
            )

            st.divider()
            st.subheader("Risk Analytics")
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown("**Predicted Risk Distribution**")
                risk_counts = pd.DataFrame(
                    {
                        "Risk category": [
                            "Higher predicted risk",
                            "Lower predicted risk",
                        ],
                        "Records": [
                            higher_risk_count,
                            lower_risk_count,
                        ],
                    }
                ).set_index("Risk category")
                st.bar_chart(risk_counts)

            with chart_col2:
                st.markdown("**Failure Probability Distribution**")
                probability_histogram = pd.cut(
                    results["Predicted failure probability"],
                    bins=np.linspace(0.0, 1.0, 11),
                    include_lowest=True,
                ).value_counts(sort=False)
                histogram_frame = pd.DataFrame(
                    {"Records": probability_histogram}
                )
                histogram_frame.index = histogram_frame.index.astype(str)
                st.bar_chart(histogram_frame)

            if "Type" in results.columns:
                st.markdown("**Risk by Product Type**")
                type_summary = (
                    results.groupby("Type", dropna=False)
                    .agg(
                        Records=("Predicted failure", "size"),
                        Higher_Risk=("Predicted failure", "sum"),
                        Average_Probability=(
                            "Predicted failure probability",
                            "mean",
                        ),
                    )
                    .reset_index()
                )
                type_summary["Higher-Risk Rate"] = (
                    type_summary["Higher_Risk"] / type_summary["Records"]
                )
                display_summary = type_summary.rename(
                    columns={
                        "Higher_Risk": "Higher-Risk Records",
                        "Average_Probability": "Average Failure Probability",
                    }
                )
                display_summary["Average Failure Probability"] = (
                    display_summary["Average Failure Probability"].map(
                        lambda value: f"{value:.1%}"
                    )
                )
                display_summary["Higher-Risk Rate"] = (
                    display_summary["Higher-Risk Rate"].map(
                        lambda value: f"{value:.1%}"
                    )
                )
                st.dataframe(
                    display_summary,
                    use_container_width=True,
                    hide_index=True,
                )

            st.divider()
            st.subheader("Prediction Explorer")

            filter_col1, filter_col2 = st.columns(2)
            risk_options = ["All", "Higher predicted risk", "Lower predicted risk"]
            with filter_col1:
                selected_risk = st.selectbox(
                    "Filter by risk category",
                    risk_options,
                    key="dashboard_risk_filter",
                )
            with filter_col2:
                available_types = sorted(
                    results["Type"].dropna().astype(str).unique().tolist()
                ) if "Type" in results.columns else []
                selected_types = st.multiselect(
                    "Filter by product type",
                    available_types,
                    default=available_types,
                    key="dashboard_type_filter",
                )

            filtered_results = results.copy()
            if selected_risk != "All":
                filtered_results = filtered_results[
                    filtered_results["Risk flag"] == selected_risk
                ]
            if "Type" in filtered_results.columns:
                filtered_results = filtered_results[
                    filtered_results["Type"].astype(str).isin(selected_types)
                ]

            st.caption(
                f"Showing {len(filtered_results):,} of {len(results):,} records."
            )
            st.dataframe(
                filtered_results,
                use_container_width=True,
                hide_index=True,
            )

            export_col1, export_col2 = st.columns(2)
            with export_col1:
                filtered_csv = filtered_results.to_csv(
                    index=False
                ).encode("utf-8")
                st.download_button(
                    "Download Filtered Results",
                    data=filtered_csv,
                    file_name="predictive_maintenance_filtered_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with export_col2:
                complete_csv = results.to_csv(
                    index=False
                ).encode("utf-8")
                st.download_button(
                    "Download All Predictions",
                    data=complete_csv,
                    file_name="predictive_maintenance_all_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            st.caption(
                "Risk categories depend on the selected threshold. "
                "Predicted probabilities are model estimates, not "
                "confirmed equipment failures."
            )

        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")


# ============================================================
# 12. ABOUT
# ============================================================

with tab_about:
    st.subheader("About Predictive Maintenance Intelligence")

    st.markdown(
        """
        ### Machine Failure Prediction

        Predictive Maintenance Intelligence analyzes machine operating
        conditions and estimates the likelihood of equipment failure.

        ### How It Works

        1. Enter individual machine sensor measurements or upload a CSV.
        2. The app validates the measurements and calculates engineered features.
        3. The trained machine-learning pipeline estimates failure probability.
        4. A configurable threshold determines whether a record is flagged.
        5. Batch results can be downloaded as a CSV file.

        ### Model Development

        The model development process compared Logistic Regression,
        Random Forest, and HistGradientBoosting. The exported trained
        pipeline is used by this application.

        ### Technology

        Python, Pandas, NumPy, scikit-learn, Streamlit, and Joblib.

        ### Dataset

        UCI AI4I 2020 Predictive Maintenance Dataset.

        ### Important Notice

        This application is a predictive maintenance prototype. The dataset
        is synthetic, and model outputs are estimates rather than confirmed
        failure diagnoses. Validate the model with representative real-world
        equipment data before relying on it for operational decisions.
        """
    )

    st.divider()
    st.caption(
        "Predictive Maintenance Intelligence | "
        "Machine Learning-Based Equipment Risk Estimation"
    )
