from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "predictive_maintenance_model.joblib"
METRICS_PATH = ROOT / "outputs" / "test_metrics.json"
COMPARISON_PATH = ROOT / "outputs" / "model_comparison_validation.csv"
FEATURE_IMPORTANCE_PATH = ROOT / "outputs" / "permutation_feature_importance.csv"
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="Predictive Maintenance AI", page_icon="🏭", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw AI4I input columns in the same way as the training notebook."""
    x = frame.copy()
    # Ignore identifiers and target/failure-mode fields if present in uploaded data.
    drop_cols = ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    x = x.drop(columns=[c for c in drop_cols if c in x.columns], errors="ignore")
    required = [
        "Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
    ]
    missing = [c for c in required if c not in x.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    x["Temperature difference [K]"] = x["Process temperature [K]"] - x["Air temperature [K]"]
    x["Estimated power [W]"] = x["Torque [Nm]"] * (2 * np.pi * x["Rotational speed [rpm]"] / 60)
    return x

def metric_card(col, label, value, help_text=None):
    col.metric(label, f"{value:.3f}", help=help_text)

st.title("🏭 Predictive Maintenance Intelligence")
st.caption("Machine-failure risk estimation using the UCI AI4I 2020 dataset. This is a research prototype, not a certified safety system.")

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Model or evaluation files are missing. Run the Google Colab notebook and place its exported files in the project folders.")
    st.stop()

model = load_model()
metrics = json.loads(METRICS_PATH.read_text())
default_threshold = float(metrics["threshold"])

tab_predict, tab_performance, tab_batch, tab_about = st.tabs(
    ["🔎 Predict equipment risk", "📊 Model performance", "📁 Batch predictions", "ℹ️ About"]
)

with tab_predict:
    st.subheader("Enter equipment operating measurements")
    st.write("Enter the current sensor readings. The model returns a failure probability and a threshold-based alert.")
    c1, c2, c3 = st.columns(3)
    with c1:
        equipment_type = st.selectbox("Product type", ["L", "M", "H"], index=0,
                                       help="AI4I product quality category.")
        air_temp = st.number_input("Air temperature (K)", min_value=295.0, max_value=305.0, value=300.0, step=0.1)
    with c2:
        process_temp = st.number_input("Process temperature (K)", min_value=305.0, max_value=315.0, value=310.0, step=0.1)
        rpm = st.number_input("Rotational speed (rpm)", min_value=1000, max_value=3000, value=1500, step=10)
    with c3:
        torque = st.number_input("Torque (Nm)", min_value=3.0, max_value=80.0, value=40.0, step=0.1)
        tool_wear = st.number_input("Tool wear (min)", min_value=0, max_value=300, value=100, step=1)

    threshold = st.slider(
        "Alert threshold", min_value=0.05, max_value=0.95,
        value=float(np.clip(default_threshold, 0.05, 0.95)), step=0.01,
        help="The threshold was selected on validation data by maximizing F1. Moving it changes the precision/recall trade-off."
    )

    if st.button("Predict failure risk", type="primary", use_container_width=True):
        raw_input = pd.DataFrame([{
            "Type": equipment_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])
        features = engineer_features(raw_input)
        probability = float(model.predict_proba(features)[0, 1])
        predicted_failure = int(probability >= threshold)
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            st.metric("Estimated failure probability", f"{probability:.1%}")
            st.metric("Decision threshold", f"{threshold:.0%}")
        with right:
            if predicted_failure:
                st.error("⚠️ HIGHER RISK FLAG — model predicts the failure class at the selected threshold.")
                st.write("Recommended action: arrange a qualified inspection and verify the sensor readings. Do not treat this prediction as a diagnosis.")
            else:
                st.success("✅ LOWER PREDICTED RISK — model does not flag the failure class at the selected threshold.")
                st.write("Continue routine monitoring and follow the site's established maintenance schedule.")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption("The probability is a model estimate, not a guarantee of failure or a calibrated real-world risk. The threshold is adjustable and changes the false-positive/false-negative balance.")

with tab_performance:
    st.subheader("Held-out test-set performance")
    st.caption("Metrics below were generated from the held-out test partition. The threshold was selected using validation data only.")
    m1, m2, m3, m4 = st.columns(4)
    metric_card(m1, "Precision", metrics["precision"], "Of alerts predicted as failures, the proportion that were actual failures.")
    metric_card(m2, "Recall", metrics["recall"], "Of actual failures, the proportion detected by the model.")
    metric_card(m3, "F1-score", metrics["f1"], "Harmonic mean of precision and recall.")
    metric_card(m4, "Accuracy", metrics["accuracy"], "Overall fraction correctly classified; interpret carefully because classes are imbalanced.")
    m5, m6, m7 = st.columns(3)
    metric_card(m5, "ROC-AUC", metrics["roc_auc"])
    metric_card(m6, "PR-AUC", metrics["pr_auc"], "Especially informative when failures are rare.")
    m7.metric("Decision threshold", f"{metrics['threshold']:.2f}")
    st.info(f"Selected model: **{metrics['selected_model']}** | Test observations: **{metrics['test_rows']:,}** | Actual failures in test set: **{metrics['test_failures']}**")
    col_a, col_b = st.columns(2)
    with col_a:
        cm_path = OUTPUTS / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion matrix on held-out test data", use_container_width=True)
        roc_path = OUTPUTS / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), caption="ROC curve on held-out test data", use_container_width=True)
    with col_b:
        pr_path = OUTPUTS / "precision_recall_curve.png"
        if pr_path.exists():
            st.image(str(pr_path), caption="Precision–recall curve on held-out test data", use_container_width=True)
        fi_path = OUTPUTS / "feature_importance.png"
        if fi_path.exists():
            st.image(str(fi_path), caption="Permutation feature importance measured on validation data", use_container_width=True)
    comp_path = OUTPUTS / "model_comparison.png"
    if comp_path.exists():
        st.image(str(comp_path), caption="Model comparison on validation data at threshold 0.50", use_container_width=True)
    if COMPARISON_PATH.exists():
        st.dataframe(pd.read_csv(COMPARISON_PATH).round(3), use_container_width=True)

with tab_batch:
    st.subheader("Upload multiple equipment records")
    st.write("Upload a CSV with the six required sensor columns. The file may also contain the original AI4I identifier and label columns; these are ignored.")
    uploaded = st.file_uploader("Upload sensor data CSV", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        try:
            batch_features = engineer_features(batch)
            batch_prob = model.predict_proba(batch_features)[:, 1]
            batch_out = batch.copy()
            batch_out["Predicted failure probability"] = batch_prob
            batch_out["Predicted failure"] = (batch_prob >= default_threshold).astype(int)
            batch_out["Risk flag"] = np.where(batch_prob >= default_threshold, "Higher predicted risk", "Lower predicted risk")
            st.dataframe(batch_out.head(100), use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                data=batch_out.to_csv(index=False).encode("utf-8"),
                file_name="predictive_maintenance_predictions.csv",
                mime="text/csv"
            )
        except Exception as exc:
            st.error(str(exc))

with tab_about:
    st.subheader("Project information and limitations")
    st.markdown("""
    **Dataset:** AI4I 2020 Predictive Maintenance Dataset (10,000 rows).

    **Target:** `Machine failure` (0 = no failure, 1 = failure).

    **Excluded from model inputs:** UDI, Product ID, and the five failure-mode flags (TWF, HDF, PWF, OSF, RNF). These columns are identifiers or direct failure-mode indicators and could leak target information.

    **Feature engineering:** temperature difference and estimated mechanical power.

    **Model:** selected from Logistic Regression, Random Forest, and HistGradientBoosting using validation F1. The alert threshold is selected on validation data, then final metrics are reported on a separate test set.

    **Limitations:** AI4I is a synthetic benchmark dataset. Its results do not establish real factory performance. Sensor distributions, equipment types, failure rates, and maintenance processes can differ in production. Validate locally, monitor drift, and retain qualified human oversight before any operational use.
    """)
    st.caption("Developed as an academic CS 661 project prototype.")
