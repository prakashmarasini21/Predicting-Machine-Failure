
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# 1. PROJECT PATH CONFIGURATION
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

# Support both root-level and app/ folder deployment
possible_roots = [
    CURRENT_DIR,
    CURRENT_DIR.parent
]

ROOT = None

for folder in possible_roots:
    model_file = (
        folder / "models" / "predictive_maintenance_model.joblib"
    )
    metrics_file = folder / "outputs" / "test_metrics.json"

    if model_file.exists() and metrics_file.exists():
        ROOT = folder
        break

if ROOT is None:
    ROOT = (
        CURRENT_DIR.parent
        if CURRENT_DIR.name == "app"
        else CURRENT_DIR
    )

MODEL_PATH = (
    ROOT / "models" / "predictive_maintenance_model.joblib"
)

METRICS_PATH = ROOT / "outputs" / "test_metrics.json"

COMPARISON_PATH = (
    ROOT / "outputs" / "model_comparison_validation.csv"
)

FEATURE_IMPORTANCE_PATH = (
    ROOT / "outputs" / "permutation_feature_importance.csv"
)

OUTPUTS = ROOT / "outputs"


# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Maintenance Intelligence",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Predictive Maintenance Intelligence")

st.caption(
    "Machine-failure risk estimation using machine operating "
    "conditions and sensor data."
)


# ============================================================
# 3. CHECK REQUIRED FILES
# ============================================================

missing_files = []

if not MODEL_PATH.exists():
    missing_files.append(MODEL_PATH)

if not METRICS_PATH.exists():
    missing_files.append(METRICS_PATH)

if missing_files:

    st.error("Required model or evaluation files could not be found.")

    st.markdown("### Missing files")

    for file in missing_files:
        st.code(str(file))

    st.markdown("### Project directory")

    st.code(str(ROOT))

    if ROOT.exists():
        st.markdown("### Available files and folders")

        for item in ROOT.iterdir():
            icon = "📁" if item.is_dir() else "📄"
            st.write(f"{icon} {item.name}")

    st.warning(
        "Please ensure that the trained model is located in the "
        "models folder and the evaluation metrics are located "
        "in the outputs folder."
    )

    st.stop()


# ============================================================
# 4. LOAD TRAINED MODEL AND EVALUATION METRICS
# ============================================================

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


try:

    model = load_model(str(MODEL_PATH))

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    required_metrics = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "roc_auc",
        "pr_auc",
        "selected_model",
        "test_rows",
        "test_failures"
    ]

    missing_metrics = [
        key for key in required_metrics
        if key not in metrics
    ]

    if missing_metrics:
        st.error(
            "Missing evaluation metrics: "
            + ", ".join(missing_metrics)
        )
        st.stop()

    default_threshold = float(metrics["threshold"])

except Exception as error:

    st.error(f"Unable to load model or evaluation data: {error}")
    st.stop()


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🏭 Maintenance AI")

    st.caption("Equipment Failure Prediction")

    st.divider()

    st.success("Model loaded successfully")

    st.write("**Selected Model**")
    st.write(metrics["selected_model"])

    st.write("**Decision Threshold**")
    st.write(f"{default_threshold:.2f}")

    st.divider()

    st.caption(
        "Predictions are estimates and should be reviewed "
        "alongside qualified maintenance inspections."
    )


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:

    x = frame.copy()

    # Remove identifiers and target/failure-mode fields
    drop_cols = [
        "UDI",
        "Product ID",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]

    x = x.drop(
        columns=[
            column for column in drop_cols
            if column in x.columns
        ],
        errors="ignore"
    )

    required = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    missing = [
        column for column in required
        if column not in x.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    # Engineered feature 1: Temperature difference
    x["Temperature difference [K]"] = (
        x["Process temperature [K]"]
        - x["Air temperature [K]"]
    )

    # Engineered feature 2: Estimated mechanical power
    x["Estimated power [W]"] = (
        x["Torque [Nm]"]
        * (
            2 * np.pi
            * x["Rotational speed [rpm]"]
            / 60
        )
    )

    return x


# ============================================================
# 7. METRIC DISPLAY FUNCTION
# ============================================================

def metric_card(col, label, value, help_text=None):

    col.metric(
        label,
        f"{value:.3f}",
        help=help_text
    )


# ============================================================
# 8. APPLICATION NAVIGATION
# ============================================================

tab_predict, tab_performance, tab_batch, tab_about = st.tabs(
    [
        "🔎 Predict Equipment Risk",
        "📊 Model Performance",
        "📁 Batch Predictions",
        "ℹ️ About"
    ]
)


# ============================================================
# 9. INDIVIDUAL EQUIPMENT RISK PREDICTION
# ============================================================

with tab_predict:

    st.subheader("Equipment Operating Measurements")

    st.write(
        "Enter the current machine sensor readings to estimate "
        "the probability of equipment failure."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        equipment_type = st.selectbox(
            "Product Type",
            ["L", "M", "H"],
            help="Machine product quality category."
        )

        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=295.0,
            max_value=305.0,
            value=300.0,
            step=0.1
        )

    with c2:

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=305.0,
            max_value=315.0,
            value=310.0,
            step=0.1
        )

        rpm = st.number_input(
            "Rotational Speed (rpm)",
            min_value=1000,
            max_value=3000,
            value=1500,
            step=10
        )

    with c3:

        torque = st.number_input(
            "Torque (Nm)",
            min_value=3.0,
            max_value=80.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100,
            step=1
        )

    st.divider()

    threshold = st.slider(
        "Failure Alert Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(
            np.clip(default_threshold, 0.05, 0.95)
        ),
        step=0.01,
        help=(
            "Adjust the threshold to change the balance "
            "between false alerts and missed failures."
        )
    )

    if st.button(
        "Predict Failure Risk",
        type="primary",
        use_container_width=True
    ):

        raw_input = pd.DataFrame([{

            "Type": equipment_type,

            "Air temperature [K]": air_temp,

            "Process temperature [K]": process_temp,

            "Rotational speed [rpm]": rpm,

            "Torque [Nm]": torque,

            "Tool wear [min]": tool_wear

        }])

        try:

            features = engineer_features(raw_input)

            probability = float(
                model.predict_proba(features)[0, 1]
            )

            predicted_failure = int(
                probability >= threshold
            )

            st.divider()

            left, right = st.columns([1, 2])

            with left:

                st.metric(
                    "Estimated Failure Probability",
                    f"{probability:.1%}"
                )

                st.metric(
                    "Selected Alert Threshold",
                    f"{threshold:.0%}"
                )

            with right:

                if predicted_failure:

                    st.error(
                        "⚠️ HIGHER PREDICTED FAILURE RISK"
                    )

                    st.write(
                        "The model predicts the failure class "
                        "at the selected threshold."
                    )

                    st.write(
                        "Recommended action: arrange a qualified "
                        "equipment inspection and verify the "
                        "sensor measurements."
                    )

                else:

                    st.success(
                        "✅ LOWER PREDICTED FAILURE RISK"
                    )

                    st.write(
                        "The model does not flag the failure class "
                        "at the selected threshold."
                    )

                    st.write(
                        "Continue routine monitoring and follow "
                        "the established maintenance schedule."
                    )

            st.progress(
                min(max(probability, 0.0), 1.0)
            )

            st.caption(
                "The probability is a model estimate, not a "
                "guarantee of failure or a calibrated real-world risk."
            )

        except Exception as error:

            st.error(f"Prediction error: {error}")


# ============================================================
# 10. MODEL PERFORMANCE
# ============================================================

with tab_performance:

    st.subheader("Model Evaluation Results")

    st.caption(
        "Performance measurements are based on the held-out "
        "test dataset."
    )

    m1, m2, m3, m4 = st.columns(4)

    metric_card(
        m1,
        "Precision",
        metrics["precision"],
        "Proportion of predicted failures that were actual failures."
    )

    metric_card(
        m2,
        "Recall",
        metrics["recall"],
        "Proportion of actual failures detected by the model."
    )

    metric_card(
        m3,
        "F1-Score",
        metrics["f1"],
        "Harmonic mean of precision and recall."
    )

    metric_card(
        m4,
        "Accuracy",
        metrics["accuracy"],
        "Overall proportion of correct predictions."
    )

    m5, m6, m7 = st.columns(3)

    metric_card(
        m5,
        "ROC-AUC",
        metrics["roc_auc"]
    )

    metric_card(
        m6,
        "PR-AUC",
        metrics["pr_auc"],
        "Useful for evaluating performance with rare failures."
    )

    m7.metric(
        "Decision Threshold",
        f"{metrics['threshold']:.2f}"
    )

    st.divider()

    st.info(
        f"Selected Model: {metrics['selected_model']} | "
        f"Test Records: {metrics['test_rows']:,} | "
        f"Actual Failures: {metrics['test_failures']}"
    )

    # Display evaluation charts
    chart_files = [

        (
            "confusion_matrix.png",
            "Confusion Matrix"
        ),

        (
            "roc_curve.png",
            "ROC Curve"
        ),

        (
            "precision_recall_curve.png",
            "Precision-Recall Curve"
        ),

        (
            "feature_importance.png",
            "Feature Importance"
        ),

        (
            "model_comparison.png",
            "Model Comparison"
        )

    ]

    for i in range(0, len(chart_files), 2):

        col1, col2 = st.columns(2)

        for col, chart in zip(
            [col1, col2],
            chart_files[i:i + 2]
        ):

            filename, caption = chart

            chart_path = OUTPUTS / filename

            if chart_path.exists():

                col.image(
                    str(chart_path),
                    caption=caption,
                    use_container_width=True
                )

    # Display model comparison table
    if COMPARISON_PATH.exists():

        st.subheader("Machine Learning Model Comparison")

        comparison = pd.read_csv(
            COMPARISON_PATH
        )

        st.dataframe(
            comparison.round(3),
            use_container_width=True
        )


# ============================================================
# 11. BATCH PREDICTIONS
# ============================================================

with tab_batch:

    st.subheader("Batch Equipment Failure Predictions")

    st.write(
        "Upload a CSV file containing multiple machine "
        "operating records."
    )

    st.markdown(
        """
        **Required columns:**

        - Type
        - Air temperature [K]
        - Process temperature [K]
        - Rotational speed [rpm]
        - Torque [Nm]
        - Tool wear [min]
        """
    )

    uploaded = st.file_uploader(
        "Upload Sensor Data CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            batch = pd.read_csv(uploaded)

            batch_features = engineer_features(batch)

            batch_prob = model.predict_proba(
                batch_features
            )[:, 1]

            batch_out = batch.copy()

            batch_out[
                "Predicted failure probability"
            ] = batch_prob

            batch_out[
                "Predicted failure"
            ] = (
                batch_prob >= default_threshold
            ).astype(int)

            batch_out[
                "Risk flag"
            ] = np.where(
                batch_prob >= default_threshold,
                "Higher predicted risk",
                "Lower predicted risk"
            )

            st.success(
                f"Successfully processed {len(batch_out):,} records."
            )

            st.dataframe(
                batch_out.head(100),
                use_container_width=True
            )

            st.download_button(
                label="Download Prediction Results",
                data=batch_out.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="predictive_maintenance_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Unable to process uploaded file: {error}"
            )


# ============================================================
# 12. ABOUT THE APPLICATION
# ============================================================

with tab_about:

    st.subheader(
        "About Predictive Maintenance Intelligence"
    )

    st.markdown(
        """
        ### Machine Failure Prediction

        Predictive Maintenance Intelligence analyzes machine
        operating conditions and estimates the likelihood
        of equipment failure.

        ### How It Works

        - Collects machine operating measurements.
        - Processes temperature, rotational speed, torque,
          and tool wear.
        - Uses machine learning to estimate failure probability.
        - Generates risk alerts based on a configurable threshold.
        - Supports individual and batch predictions.

        ### Machine Learning Models

        Three algorithms were evaluated:

        1. Logistic Regression
        2. Random Forest
        3. HistGradientBoosting

        The selected model is used to generate machine failure
        predictions.

        ### Key Capabilities

        - Individual machine risk prediction
        - Failure probability estimation
        - Adjustable alert threshold
        - Model performance visualization
        - Batch CSV predictions
        - Downloadable prediction results

        ### Technology Stack

        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - Streamlit
        - Matplotlib
        - Joblib

        ### Dataset

        UCI AI4I 2020 Predictive Maintenance Dataset.

        ### Important Notice

        This application is a research prototype. Its predictions
        are estimates and should not be treated as guaranteed
        failure diagnoses.

        The dataset is synthetic. Real-world performance must be
        independently validated before operational use.
        """
    )

    st.divider()

    st.caption(
        "Predictive Maintenance Intelligence | "
        "Machine Learning-Based Equipment Risk Estimation"
    )
