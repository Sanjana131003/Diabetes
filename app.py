import io
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_FILE = "diabetes_model.pkl"
FEATURE_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

SAMPLE_DIABETIC = {
    "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72,
    "SkinThickness": 35, "Insulin": 0, "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627, "Age": 50,
}
SAMPLE_HEALTHY = {
    "Pregnancies": 1, "Glucose": 85, "BloodPressure": 66,
    "SkinThickness": 29, "Insulin": 0, "BMI": 26.6,
    "DiabetesPedigreeFunction": 0.351, "Age": 31,
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DiabetesAI | Prediction Dashboard",
    page_icon="\U0001fa7a",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #f0f4ff 0%, #faf5ff 50%, #f0fff4 100%);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e3a5f 0%, #2d6a9f 100%);
}
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #90cdf4 !important; }

.result-card-diabetic {
    background: linear-gradient(135deg, #fff5f5, #fed7d7);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 8px 32px rgba(229,62,62,0.2);
    border: 2px solid #fc8181;
    text-align: center;
}
.result-card-healthy {
    background: linear-gradient(135deg, #f0fff4, #c6f6d5);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 8px 32px rgba(56,161,105,0.2);
    border: 2px solid #68d391;
    text-align: center;
}
.result-title { font-size: 2.2rem; font-weight: 800; margin: 0.5rem 0; }
.result-diabetic { color: #c53030; }
.result-healthy   { color: #276749; }

.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #2d3748;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem 0;
}

.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
}

input[type="number"] {
    border-radius: 10px !important;
    border: 1.5px solid #e2e8f0 !important;
}

.footer {
    text-align: center;
    color: #a0aec0;
    font-size: 0.8rem;
    padding: 2rem 0 1rem 0;
    border-top: 1px solid #e2e8f0;
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helper functions ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained model from disk (cached)."""
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


def validate_inputs(inputs: dict) -> list:
    """Return a list of validation error messages."""
    errors = []
    if inputs["Glucose"] <= 0:
        errors.append("\u26a0\ufe0f Glucose must be greater than 0.")
    if inputs["BloodPressure"] <= 0:
        errors.append("\u26a0\ufe0f Blood Pressure must be greater than 0.")
    if inputs["BMI"] <= 0:
        errors.append("\u26a0\ufe0f BMI must be greater than 0.")
    if inputs["Age"] <= 0:
        errors.append("\u26a0\ufe0f Age must be greater than 0.")
    return errors


def make_prediction(model, inputs: dict):
    """Run model inference and return (prediction, probability)."""
    df = pd.DataFrame([inputs], columns=FEATURE_COLUMNS)
    prediction  = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return prediction, probability


def risk_label(prob: float) -> tuple:
    """Return (label, colour) based on probability."""
    if prob >= 0.75:
        return "\U0001f534 Very High Risk", "#c53030"
    elif prob >= 0.50:
        return "\U0001f7e0 High Risk", "#dd6b20"
    elif prob >= 0.30:
        return "\U0001f7e1 Moderate Risk", "#d69e2e"
    else:
        return "\U0001f7e2 Low Risk", "#276749"


def generate_report(inputs: dict, prediction: int, probability: float) -> str:
    """Generate a plain-text prediction report for download."""
    label = "DIABETIC" if prediction == 1 else "NOT DIABETIC"
    risk, _ = risk_label(probability)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 50,
        "   DIABETES PREDICTION REPORT",
        "=" * 50,
        f"Date       : {ts}",
        "",
        "--- Patient Inputs ---",
    ]
    for k, v in inputs.items():
        lines.append(f"  {k:<30}: {v}")
    lines += [
        "",
        "--- Prediction Result ---",
        f"  Outcome      : {label}",
        f"  Probability  : {probability:.1%}",
        f"  Risk Level   : {risk}",
        "",
        "=" * 50,
        "DISCLAIMER: For educational purposes only.",
        "Not a substitute for professional medical advice.",
        "=" * 50,
    ]
    return "\n".join(lines)


def init_session():
    """Initialise all session-state keys."""
    defaults = {
        "prediction_history": [],
        "last_prediction":    None,
        "last_probability":   None,
        "last_inputs":        None,
        "autofill":           None,
        "show_celebration":   False,
        # form field values (used for autofill)
        "inp_Pregnancies":              1,
        "inp_Glucose":                  120,
        "inp_BloodPressure":            70,
        "inp_SkinThickness":            20,
        "inp_Insulin":                  80,
        "inp_BMI":                      25.0,
        "inp_DiabetesPedigreeFunction": 0.500,
        "inp_Age":                      30,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## \U0001fa7a DiabetesAI")
        st.markdown("*Intelligent Diabetes Risk Assessment*")
        st.markdown("---")

        st.markdown("### \U0001f4cb About")
        st.markdown(
            "This tool uses a **Logistic Regression** model trained on the "
            "*Pima Indians Diabetes Dataset* to estimate diabetes risk from "
            "8 routine medical measurements."
        )

        st.markdown("### \U0001f4d6 How to Use")
        st.markdown(
            "1. Fill in the patient measurements\n"
            "2. Click **Predict** to run the model\n"
            "3. Review the result and probability\n"
            "4. Download the report if needed"
        )

        st.markdown("### \u26a1 Quick Fill")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("\U0001f534 Diabetic", use_container_width=True):
                for k, v in SAMPLE_DIABETIC.items():
                    st.session_state[f"inp_{k}"] = v
                st.session_state.autofill = "diabetic"
                st.rerun()
        with c2:
            if st.button("\U0001f7e2 Healthy", use_container_width=True):
                for k, v in SAMPLE_HEALTHY.items():
                    st.session_state[f"inp_{k}"] = v
                st.session_state.autofill = "healthy"
                st.rerun()

        st.markdown("---")
        st.markdown("### \U0001f4ca Model Info")
        st.markdown("""
| Property  | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| Accuracy  | ~77% |
| Features  | 8 |
| Dataset   | Pima Indians |
""")
        st.markdown("---")
        st.markdown("### \U0001f9d1\u200d\U0001f4bb Developer")
        st.markdown("Built with **Streamlit** & **scikit-learn**")
        st.markdown("*For educational purposes only*")


# ── Main app ──────────────────────────────────────────────────────────────────

def main():
    init_session()
    inject_css()
    render_sidebar()

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 1.5rem 0 0.5rem 0;">
        <div style="font-size:3.5rem;">\U0001fa7a</div>
        <h1 style="font-size:2.8rem; font-weight:800; color:#1a365d; margin:0.2rem 0;">
            DiabetesAI
        </h1>
        <p style="font-size:1.15rem; color:#4a5568; margin:0;">
            Intelligent Diabetes Risk Prediction Dashboard
        </p>
        <p style="font-size:0.85rem; color:#a0aec0; margin-top:0.3rem;">
            Powered by Logistic Regression &nbsp;|&nbsp; Pima Indians Diabetes Dataset
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border:1px solid #e2e8f0; margin:1rem 0 1.5rem 0;'>",
                unsafe_allow_html=True)

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        model = load_model()
    except FileNotFoundError:
        st.error(
            "\U0001f6ab **Model file not found.**  "
            "Please run `python model.py` first to train and save the model."
        )
        st.stop()
    except Exception as e:
        st.error(f"\U0001f6ab Could not load model: {e}")
        st.stop()

    # ── Autofill banner ───────────────────────────────────────────────────────
    if st.session_state.autofill == "diabetic":
        st.session_state.autofill = None
        st.info("\U0001f4cb Diabetic sample data loaded into the form. Click **Predict** to run.")
    elif st.session_state.autofill == "healthy":
        st.session_state.autofill = None
        st.info("\U0001f4cb Healthy sample data loaded into the form. Click **Predict** to run.")

    # ── Input form ────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>\U0001f9ea Patient Medical Information</div>",
                unsafe_allow_html=True)

    with st.form("prediction_form", clear_on_submit=False):
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("**\U0001f930 Obstetric & Metabolic**")
            pregnancies = st.number_input(
                "\U0001f476 Pregnancies (times)",
                min_value=0, max_value=20, step=1,
                key="inp_Pregnancies",
                help="Number of times pregnant"
            )
            glucose = st.number_input(
                "\U0001f9ea Glucose (mg/dL)",
                min_value=0, max_value=300, step=1,
                key="inp_Glucose",
                help="Plasma glucose concentration — 2-hour oral glucose tolerance test"
            )
            blood_pressure = st.number_input(
                "\u2764\ufe0f Blood Pressure (mm Hg)",
                min_value=0, max_value=200, step=1,
                key="inp_BloodPressure",
                help="Diastolic blood pressure"
            )
            skin_thickness = st.number_input(
                "\U0001f4cf Skin Thickness (mm)",
                min_value=0, max_value=100, step=1,
                key="inp_SkinThickness",
                help="Triceps skinfold thickness"
            )

        with col2:
            st.markdown("**\U0001f9ec Biochemical & Demographic**")
            insulin = st.number_input(
                "\U0001f489 Insulin (mu U/ml)",
                min_value=0, max_value=900, step=1,
                key="inp_Insulin",
                help="2-hour serum insulin"
            )
            bmi = st.number_input(
                "\u2696\ufe0f BMI (kg/m\u00b2)",
                min_value=0.0, max_value=80.0, step=0.1, format="%.1f",
                key="inp_BMI",
                help="Body mass index"
            )
            dpf = st.number_input(
                "\U0001f9ec Diabetes Pedigree Function",
                min_value=0.0, max_value=3.0, step=0.001, format="%.3f",
                key="inp_DiabetesPedigreeFunction",
                help="Diabetes likelihood based on family history"
            )
            age = st.number_input(
                "\U0001f4c5 Age (years)",
                min_value=1, max_value=120, step=1,
                key="inp_Age",
                help="Patient age in years"
            )

        st.markdown("<br>", unsafe_allow_html=True)
        b1, b2, _ = st.columns([2, 1, 1])
        with b1:
            submitted = st.form_submit_button(
                "\U0001fa7a  Predict Diabetes Risk",
                use_container_width=True, type="primary"
            )
        with b2:
            reset = st.form_submit_button("\U0001f504  Reset", use_container_width=True)

    # ── Handle reset ──────────────────────────────────────────────────────────
    if reset:
        st.session_state.last_prediction  = None
        st.session_state.last_probability = None
        st.session_state.last_inputs      = None
        st.session_state.show_celebration = False
        # Delete the widget keys so init_session re-seeds them with defaults
        for key in [
            "inp_Pregnancies", "inp_Glucose", "inp_BloodPressure",
            "inp_SkinThickness", "inp_Insulin", "inp_BMI",
            "inp_DiabetesPedigreeFunction", "inp_Age",
        ]:
            st.session_state.pop(key, None)
        st.rerun()

    # ── Handle prediction ─────────────────────────────────────────────────────
    if submitted:
        inputs = {
            "Pregnancies":              pregnancies,
            "Glucose":                  glucose,
            "BloodPressure":            blood_pressure,
            "SkinThickness":            skin_thickness,
            "Insulin":                  insulin,
            "BMI":                      bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age":                      age,
        }

        errors = validate_inputs(inputs)
        if errors:
            for err in errors:
                st.warning(err)
        else:
            with st.spinner("\U0001f50d Running prediction model..."):
                time.sleep(0.6)
                try:
                    pred, prob = make_prediction(model, inputs)
                    st.session_state.last_prediction  = pred
                    st.session_state.last_probability = prob
                    st.session_state.last_inputs      = inputs
                    st.session_state.show_celebration = True
                    st.session_state.prediction_history.append({
                        "Time":        datetime.now().strftime("%H:%M:%S"),
                        "Result":      "Diabetic" if pred == 1 else "Not Diabetic",
                        "Probability": f"{prob:.1%}",
                        "Glucose":     glucose,
                        "BMI":         bmi,
                        "Age":         age,
                    })
                except Exception as e:
                    st.error(f"\U0001f6ab Prediction failed: {e}")

    # ── Results section ───────────────────────────────────────────────────────
    if st.session_state.last_prediction is not None:
        pred   = st.session_state.last_prediction
        prob   = st.session_state.last_probability
        inputs = st.session_state.last_inputs
        risk, risk_color = risk_label(prob)

        st.markdown("<hr style='border:1px solid #e2e8f0; margin:2rem 0 1.5rem 0;'>",
                    unsafe_allow_html=True)
        st.markdown("<div class='section-header'>\U0001f4ca Prediction Results</div>",
                    unsafe_allow_html=True)

        res_col, prob_col = st.columns([1, 1], gap="large")

        with res_col:
            if pred == 1:
                st.markdown(f"""
                <div class="result-card-diabetic">
                    <div style="font-size:3rem;">\u26a0\ufe0f</div>
                    <div class="result-title result-diabetic">DIABETIC</div>
                    <div style="color:#555; margin-top:0.5rem;">
                        The model predicts a <strong>positive</strong> diabetes outcome.
                    </div>
                    <div style="margin-top:1rem; font-size:1.1rem; font-weight:700; color:{risk_color};">
                        {risk}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card-healthy">
                    <div style="font-size:3rem;">\u2705</div>
                    <div class="result-title result-healthy">NOT DIABETIC</div>
                    <div style="color:#555; margin-top:0.5rem;">
                        The model predicts a <strong>negative</strong> diabetes outcome.
                    </div>
                    <div style="margin-top:1rem; font-size:1.1rem; font-weight:700; color:{risk_color};">
                        {risk}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.session_state.show_celebration:
                    st.success("\U0001f389 The model indicates low diabetes risk.")
                    st.session_state.show_celebration = False

        with prob_col:
            st.markdown("**\U0001f4c8 Probability Score**")
            st.metric(
                label="Diabetes Probability",
                value=f"{prob:.1%}",
                delta=risk,
                delta_color="inverse" if pred == 0 else "normal",
            )
            st.progress(min(prob, 1.0))

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Risk Interpretation Guide**")
            st.markdown("""
| Range | Level |
|-------|-------|
| 0% – 30% | \U0001f7e2 Low Risk |
| 30% – 50% | \U0001f7e1 Moderate Risk |
| 50% – 75% | \U0001f7e0 High Risk |
| 75%+ | \U0001f534 Very High Risk |
""")

        # ── Feature importance ────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("\U0001f9e0 Feature Importance (Model Coefficients)", expanded=False):
            try:
                classifier = model.named_steps["classifier"]
                coefs = classifier.coef_[0]
                feat_df = pd.DataFrame({
                    "Feature":     FEATURE_COLUMNS,
                    "Coefficient": coefs,
                    "Abs":         np.abs(coefs),
                }).sort_values("Abs", ascending=False).drop(columns="Abs").reset_index(drop=True)
                feat_df["Direction"] = feat_df["Coefficient"].apply(
                    lambda x: "\U0001f4c8 Increases Risk" if x > 0 else "\U0001f4c9 Decreases Risk"
                )
                st.dataframe(
                    feat_df.style.background_gradient(subset=["Coefficient"], cmap="RdYlGn_r"),
                    use_container_width=True
                )
                st.caption("Positive coefficients increase predicted diabetes probability; negative ones decrease it.")
            except Exception:
                st.info("Feature importance not available for this model type.")

        # ── Download report ───────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        report_text = generate_report(inputs, pred, prob)
        fname = f"diabetes_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        st.download_button(
            label="\U0001f4e5 Download Prediction Report (.txt)",
            data=report_text,
            file_name=fname,
            mime="text/plain",
        )

    # ── Prediction history ────────────────────────────────────────────────────
    if st.session_state.prediction_history:
        st.markdown("<hr style='border:1px solid #e2e8f0; margin:2rem 0 1.5rem 0;'>",
                    unsafe_allow_html=True)
        st.markdown("<div class='section-header'>\U0001f4dc Session Prediction History</div>",
                    unsafe_allow_html=True)
        hist_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(hist_df, use_container_width=True)
        if st.button("\U0001f5d1\ufe0f Clear History"):
            st.session_state.prediction_history = []
            st.rerun()

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
<div class="footer">
    \U0001fa7a <strong>DiabetesAI</strong> &nbsp;|&nbsp;
    Built with Streamlit &amp; scikit-learn &nbsp;|&nbsp;
    Pima Indians Diabetes Dataset
    <br><br>
    \u26a0\ufe0f For educational purposes only. Not a substitute for professional medical advice.
</div>
""", unsafe_allow_html=True)


# ── Entry point ───────────────────────────────────────────────────────────────
main()
