import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# -----------------------
# Page config + CSS
# -----------------------
st.set_page_config(
    page_title="Heart Stroke Risk — Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal custom styling for a professional look
st.markdown(
    """
    <style>
    /* Page background and card */
    .stApp {
        background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
    }
    .card {
        background: #ffffff;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }
    .result-card {
        border-radius: 12px;
        padding: 18px;
        color: white;
    }
    .small-muted {
        color: #6b7280;
        font-size: 13px;
    }
    .kpi {
        background: rgba(99,102,241,0.08);
        border-radius: 10px;
        padding: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------
# Load model, scaler, columns
# -----------------------
MODEL_PATH = Path("KNN_heart.pkl")
SCALER_PATH = Path("scaler.pkl")
COLS_PATH = Path("columns.pkl")

model = None
scaler = None
expected_columns = None
load_errors = []

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    load_errors.append(f"Model load failed: {e}")

try:
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    load_errors.append(f"Scaler load failed: {e}")

try:
    expected_columns = joblib.load(COLS_PATH)
except Exception as e:
    load_errors.append(f"Columns load failed: {e}")

# If any load errors, show them and stop further UI (but allow user to see form)
if load_errors:
    with st.expander("⚠️ Model / resources loading issues (click to expand)"):
        for err in load_errors:
            st.error(err)
    st.warning(
        "Please ensure KNN_heart.pkl, scaler.pkl and columns.pkl are present in the app folder."
    )

# -----------------------
# Sidebar - About & quick inputs
# -----------------------
with st.sidebar:
    st.markdown("## Heart Stroke Prediction")
    st.markdown(
        "This app predicts the **risk of heart disease** from clinical features. "
        "It uses a trained KNN model and a pre-fitted scaler."
    )
    st.markdown("---")
    st.markdown("### Quick tips")
    st.markdown(
        "- Use realistic clinical values.\n"
        "- If your model supports `predict_proba`, the app will show probability."
    )
    st.markdown("---")
    st.markdown("Made with ❤️ — Tips: keep models in `models/` for production")

# -----------------------
# Main header
# -----------------------
st.title("Heart Stroke Risk Predictor")
st.write("Provide the following clinical details. Fields are grouped for clarity.")

# -----------------------
# Input form (grouped)
# -----------------------
with st.form("input_form"):
    container = st.container()
    with container:
        # Use two columns for numeric vs categorical groups
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Basic info")
            age = st.slider("Age (years)", 18, 100, 40, key="age")
            sex = st.selectbox("Sex", ["M", "F"], key="sex")

            st.subheader("Vitals & labs")
            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)", 60, 250, 120, key="resting_bp"
            )
            cholesterol = st.number_input(
                "Cholesterol (mg/dL)", 50, 600, 200, step=1, key="cholesterol"
            )
            fasting_bs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL", [0, 1], index=0, key="fbs"
            )
            max_hr = st.slider("Max Heart Rate", 60, 220, 150, key="max_hr")

        with col2:
            st.subheader("Symptoms & ECG")
            chest_pain = st.selectbox(
                "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"], index=0, key="cp"
            )
            resting_ecg = st.selectbox(
                "Resting ECG", ["Normal", "ST", "LVH"], index=0, key="recg"
            )
            exercise_angina = st.selectbox(
                "Exercise-Induced Angina", ["Y", "N"], index=1, key="exang"
            )
            oldpeak = st.number_input(
                "Oldpeak (ST depression)", 0.0, 10.0, 1.0, step=0.1, key="oldpeak"
            )
            st_slope = st.selectbox(
                "ST Slope", ["Up", "Flat", "Down"], index=0, key="slope"
            )

    submitted = st.form_submit_button("Predict risk")

# -----------------------
# Show quick vitals as metrics (clean)
# -----------------------
colA, colB, colC, colD = st.columns(4)
colA.metric("Age", f"{age} yrs")
colB.metric("Resting BP", f"{resting_bp} mmHg")
colC.metric("Cholesterol", f"{cholesterol} mg/dL")
colD.metric("Max HR", f"{max_hr} bpm")

# -----------------------
# Prediction logic
# -----------------------
def build_input_df():
    # Build raw dict with dummy one-hot columns created similarly to training
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
    }

    # categorical one-hot columns
    raw_input["Sex_" + sex] = 1
    raw_input["ChestPainType_" + chest_pain] = 1
    raw_input["RestingECG_" + resting_ecg] = 1
    raw_input["ExerciseAngina_" + exercise_angina] = 1
    raw_input["ST_Slope_" + st_slope] = 1

    # Create df and fill missing expected columns
    input_df = pd.DataFrame([raw_input])

    if expected_columns is not None:
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[expected_columns]
    else:
        # If expected columns missing, keep current cols (best effort)
        input_df = input_df.reindex(sorted(input_df.columns), axis=1)

    return input_df


if submitted:
    if model is None or scaler is None:
        st.error("Model or scaler not loaded. Check server logs / resource files.")
    else:
        input_df = build_input_df()

        # Scale (catch issues)
        try:
            scaled_input = scaler.transform(input_df)
        except Exception as e:
            st.exception(f"Scaling failed: {e}")
            scaled_input = None

        if scaled_input is not None:
            # Make prediction
            try:
                prediction = model.predict(scaled_input)[0]
            except Exception as e:
                st.exception(f"Prediction failed: {e}")
                prediction = None

            # Try to get probability if available
            proba = None
            try:
                if hasattr(model, "predict_proba"):
                    proba_arr = model.predict_proba(scaled_input)
                    # Assuming positive class (1) is at index 1; safe-guard:
                    if proba_arr.shape[1] == 2:
                        proba = float(proba_arr[0, 1])  # probability of class 1
                    else:
                        # If more than two classes for some reason, take max prob class
                        proba = float(np.max(proba_arr))
            except Exception:
                proba = None

            # Results display
            st.markdown("### Result")
            if prediction == 1:
                # High risk style
                risk_percent = f"{proba*100:.1f}%" if proba is not None else "N/A"
                st.markdown(
                    f"""
                    <div class="card result-card" style="background: linear-gradient(90deg,#ef4444,#9f1239)">
                        <h3 style="margin:0">⚠️ High Risk of Heart Disease</h3>
                        <p style="margin:6px 0 0 0;">Estimated risk probability: <strong>{risk_percent}</strong></p>
                        <p class="small-muted" style="margin-top:8px;">This is a prediction based on the model. Consult a clinician for a proper evaluation.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif prediction == 0:
                risk_percent = f"{(1 - proba)*100:.1f}%" if proba is not None else "N/A"
                st.markdown(
                    f"""
                    <div class="card result-card" style="background: linear-gradient(90deg,#10b981,#059669)">
                        <h3 style="margin:0">✅ Low Risk of Heart Disease</h3>
                        <p style="margin:6px 0 0 0;">Estimated low-risk confidence: <strong>{risk_percent}</strong></p>
                        <p class="small-muted" style="margin-top:8px;">This result does not replace professional medical advice.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info("Prediction could not be made. Check model/scaler logs.")

            # Show the input data used (collapsible)
            with st.expander("See the input features used for prediction"):
                st.table(input_df.T.rename(columns={0: "value"}))
            # Optional: give next steps
            st.markdown(
                """
                **Next steps & suggestions**\n
                - If you are worried about symptoms, seek a medical professional immediately.\n
                - Use this app for quick screening only; it's not a diagnostic tool.\n
                - To improve predictions, consider retraining with more features or a different algorithm.
                """
            )

# -----------------------
# Footer / credits
# -----------------------
st.markdown("---")
st.markdown(
    "Built with Streamlit • Keep your model files (`KNN_heart.pkl`, `scaler.pkl`, `columns.pkl`) next to this script for local testing."
)
