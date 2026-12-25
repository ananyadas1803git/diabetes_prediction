import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .danger-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)
API_URL = "http://localhost:8000"
def _resolve_artifact(*candidates: str) -> Path | None:
    for candidate in candidates:
        path = PROJECT_ROOT / candidate
        if path.exists():
            return path
    return None


def load_model_locally():
    try:
        model_path = _resolve_artifact("models/diabetes_binary_xgboost.joblib", "models/xgboost_model.joblib")
        scaler_path = _resolve_artifact("models/diabetes_binary_scaler.joblib", "models/scaler.joblib")
        selector_path = _resolve_artifact(
            "models/diabetes_binary_feature_selector.joblib", "models/feature_selector.joblib"
        )

        if model_path and scaler_path and selector_path:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            selector = joblib.load(selector_path)
            return model, scaler, selector
    except Exception as e:
        st.error(f"Error loading local model: {e}")
    return None, None, None
def predict_via_api(features: dict):
    try:
        response = requests.post(f"{API_URL}/predict", json=features, timeout=5)
        if response.status_code == 200:
            return response.json(), None
        else:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            return None, f"API error ({response.status_code}): {detail}"
    except requests.RequestException as e:
        return None, f"Could not reach the API: {e}"
def compute_derived_features(payload: dict[str, float | int]) -> dict[str, float | int]:
    bmi = float(payload["BMI"])
    age = float(payload["Age"])
    bmi_category = int(np.digitize([bmi], [18.5, 24.9, 29.9], right=True)[0])
    # BRFSS2015 Age codes: 1-2 (<30), 3-6 (30-49), 7-9 (50-64), 10-13 (65+)
    age_group = int(np.digitize([age], [2, 6, 9], right=True)[0])
    metabolic_risk = int(
        payload["HighBP"] + payload["HighChol"] + payload["HeartDiseaseorAttack"] + payload["Stroke"]
    )
    lifestyle_risk = int(
        payload["Smoker"] + payload["HvyAlcoholConsump"] + payload["DiffWalk"]
    )
    healthy_habits = int(
        payload["PhysActivity"] + payload["Fruits"] + payload["Veggies"]
    )
    return {
        "BMI_category": bmi_category,
        "Age_group": age_group,
        "metabolic_risk": metabolic_risk,
        "lifestyle_risk": lifestyle_risk,
        "healthy_habits": healthy_habits,
        "age_bmi_interaction": float(age * bmi),
    }

def build_feature_vector(payload: dict[str, float | int]) -> np.ndarray:
    raw_features = [
        "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
        "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
    ]
    derived = compute_derived_features(payload)
    feature_vector = [payload[name] for name in raw_features] + [derived[name] for name in [
        "BMI_category", "Age_group", "metabolic_risk", "lifestyle_risk",
        "healthy_habits", "age_bmi_interaction"
    ]]
    return np.array([feature_vector])

def predict_locally(features: dict, model, scaler, selector):
    try:
        features_array = build_feature_vector(features)
        features_scaled = scaler.transform(features_array)
        selected = selector.selected_features
        if selected:
            indices = [
                ['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
                 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
                 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income',
                 'BMI_category', 'Age_group', 'metabolic_risk', 'lifestyle_risk',
                 'healthy_habits', 'age_bmi_interaction'].index(name)
                for name in selected
            ]
            features_scaled = features_scaled[:, indices]
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0, 1]
        return {
            "prediction": int(prediction),
            "probability": float(probability),
            "confidence": "High" if probability >= 0.8 else "Medium" if probability >= 0.6 else "Low"
        }
    except Exception as e:
        return None
def main():
    st.markdown('<h1 class="main-header">🩺 Diabetes Prediction System</h1>', 
                unsafe_allow_html=True)
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Prediction", "About Model", "Feature Information"]
    )
    model, scaler, selector = load_model_locally()
    use_api = st.sidebar.checkbox("Use API (if available)", value=True)
    
    if use_api:
        try:
            health_response = requests.get(f"{API_URL}/health", timeout=2)
            api_available = health_response.status_code == 200 and health_response.json().get("model_loaded", False)
        except requests.RequestException:
            api_available = False
            use_api = False
    else:
        api_available = False
    if not api_available and model is None:
        st.warning("⚠️ Neither API nor local model is available. Please train the model first.")
        return
    if page == "Prediction":
        st.markdown('<h2 class="sub-header">Patient Information</h2>', unsafe_allow_html=True)
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                high_bp = st.selectbox("High Blood Pressure", [0, 1], index=1, help="1 if the patient has high blood pressure")
                high_chol = st.selectbox("High Cholesterol", [0, 1], index=1, help="1 if the patient has high cholesterol")
                chol_check = st.selectbox("Cholesterol Check", [0, 1], index=1, help="1 if the patient has had a cholesterol check")
                bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0, help="Body mass index")
                smoker = st.selectbox("Smoker", [0, 1], index=0, help="1 if the patient smokes")
                stroke = st.selectbox("Stroke History", [0, 1], index=0, help="1 if the patient has had a stroke")
            with col2:
                heart_disease_or_attack = st.selectbox("Heart Disease or Attack", [0, 1], index=0, help="1 if the patient has heart disease or attack history")
                phys_activity = st.selectbox("Physical Activity", [0, 1], index=1, help="1 if the patient is physically active")
                fruits = st.selectbox("Fruits", [0, 1], index=1, help="1 if the patient eats fruits regularly")
                veggies = st.selectbox("Veggies", [0, 1], index=1, help="1 if the patient eats vegetables regularly")
                hvy_alcohol_consump = st.selectbox("Heavy Alcohol Consumption", [0, 1], index=0, help="1 if the patient consumes alcohol heavily")
                any_healthcare = st.selectbox("Has Healthcare", [0, 1], index=1, help="1 if the patient has any healthcare coverage")
            with col3:
                no_doc_bc_cost = st.selectbox("No Doctor Because of Cost", [0, 1], index=0, help="1 if the patient cannot see a doctor because of cost")
                gen_hlth = st.number_input("General Health (1-5)", min_value=1, max_value=5, value=3, help="General health rating")
                ment_hlth = st.number_input("Poor Mental Health Days", min_value=0, max_value=30, value=5, help="Number of days mental health was not good")
                phys_hlth = st.number_input("Poor Physical Health Days", min_value=0, max_value=30, value=2, help="Number of days physical health was not good")
                diff_walk = st.selectbox("Difficulty Walking", [0, 1], index=0, help="1 if the patient has difficulty walking")
                sex = st.selectbox("Sex", [0, 1], index=1, help="0 or 1 gender encoding")
                age = st.number_input("Age Category (1-13)", min_value=1, max_value=13, value=6, help="BRFSS2015 5-year age code: 1=18-24, 2=25-29, ..., 13=80+")
                education = st.number_input("Education Level (1-6)", min_value=1, max_value=6, value=4, help="Education level encoding (1-6)")
                income = st.number_input("Income Level (1-8)", min_value=1, max_value=8, value=4, help="Income level encoding (1-8)")
            submitted = st.form_submit_button("Predict Diabetes Risk", use_container_width=True)
        if submitted:
            st.markdown('<h2 class="sub-header">Prediction Results</h2>', unsafe_allow_html=True)
            features = {
                "HighBP": int(high_bp),
                "HighChol": int(high_chol),
                "CholCheck": int(chol_check),
                "BMI": float(bmi),
                "Smoker": int(smoker),
                "Stroke": int(stroke),
                "HeartDiseaseorAttack": int(heart_disease_or_attack),
                "PhysActivity": int(phys_activity),
                "Fruits": int(fruits),
                "Veggies": int(veggies),
                "HvyAlcoholConsump": int(hvy_alcohol_consump),
                "AnyHealthcare": int(any_healthcare),
                "NoDocbcCost": int(no_doc_bc_cost),
                "GenHlth": int(gen_hlth),
                "MentHlth": int(ment_hlth),
                "PhysHlth": int(phys_hlth),
                "DiffWalk": int(diff_walk),
                "Sex": int(sex),
                "Age": int(age),
                "Education": int(education),
                "Income": int(income),
            }
            if use_api and api_available:
                result, error = predict_via_api(features)
            else:
                result = predict_locally(features, model, scaler, selector)
                error = "Local prediction failed; ensure the model and preprocessing artifacts were created together."
            if result:
                prediction = result["prediction"]
                probability = result["probability"]
                confidence = result["confidence"]
                col1, col2, col3 = st.columns(3)
                with col1:
                    if prediction == 1:
                        st.markdown('<div class="danger-box">', unsafe_allow_html=True)
                        st.metric("Prediction", "Diabetic", delta="High Risk")
                        st.markdown('</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="success-box">', unsafe_allow_html=True)
                        st.metric("Prediction", "Non-Diabetic", delta="Low Risk")
                        st.markdown('</div>', unsafe_allow_html=True)
                with col2:
                    st.metric("Probability", f"{probability:.2%}")
                with col3:
                    st.metric("Confidence", confidence)
                st.markdown('<h2 class="sub-header">Probability Visualization</h2>', 
                            unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(10, 2))
                colors = ['#e74c3c' if probability > 0.5 else '#27ae60']
                ax.barh(['Diabetes Probability'], [probability], color=colors, height=0.5)
                ax.set_xlim(0, 1)
                ax.set_xlabel('Probability')
                ax.set_title('Diabetes Risk Probability')
                ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7)
                ax.text(0.5, 0, 'Threshold', ha='center', va='bottom', fontsize=8)
                st.pyplot(fig)
                st.markdown('<h2 class="sub-header">Risk Assessment</h2>',unsafe_allow_html=True)
                if probability < 0.3:
                    st.markdown('<div class="success-box">✅ Low Risk: Your diabetes risk is low. Continue maintaining a healthy lifestyle.</div>', 
                                unsafe_allow_html=True)
                elif probability < 0.5:
                    st.markdown('<div class="warning-box">⚠️ Moderate Risk: Consider consulting a healthcare provider for a check-up.</div>', 
                                unsafe_allow_html=True)
                elif probability < 0.7:
                    st.markdown('<div class="warning-box">⚠️ Elevated Risk: Please consult a healthcare provider for proper evaluation.</div>', 
                                unsafe_allow_html=True)
                else:
                    st.markdown('<div class="danger-box">🚨 High Risk: Immediate medical consultation is recommended.</div>', 
                                unsafe_allow_html=True)
            else:
                st.error(error)
    elif page == "About Model":
        st.markdown('<h2 class="sub-header">Model Information</h2>', unsafe_allow_html=True)
        st.markdown("""
        ### BRFSS 2015 Diabetes Risk Research Framework

        This application serves a model trained on the **BRFSS 2015 Diabetes Binary Health Indicators** dataset (253,680 survey records, 21 predictors + 6 engineered features, target `Diabetes_binary`):

        - **Leak-free Evaluation**: Duplicate-safe `StratifiedGroupKFold` splits, train-only preprocessing, and validation-only threshold & Platt calibration.
        - **Hyperparameter Optimization**: Hybrid TSO-HBA and Optuna TPE optimization maximizing validation PR-AUC.
        - **Explainability & Rigor**: SHAP explanations, multi-seed statistical testing (DeLong, paired bootstrap, McNemar, Wilcoxon), calibration/DCA, and subgroup audits.
        - **Augmentation Scope**: `TabularDiffusion` implements continuous Gaussian DDPM with post-hoc projection (not canonical mixed-type TabDDPM).

        *Note: BRFSS 2015 is self-reported cross-sectional survey data. Predictions are for research demonstration only, not clinical diagnosis.*

        ### Evaluation Metrics

        - ROC-AUC & PR-AUC (Average Precision)
        - Precision, Recall, F1-Score, Specificity, Balanced Accuracy & MCC
        - Calibration: Brier Score, Log-Loss & Expected Calibration Error (ECE)
        """)
    elif page == "Feature Information":
        st.markdown('<h2 class="sub-header">BRFSS 2015 Feature Descriptions</h2>', unsafe_allow_html=True)
        feature_info = {
            "HighBP": "1 if told you have high blood pressure, else 0",
            "HighChol": "1 if told you have high cholesterol, else 0",
            "CholCheck": "1 if cholesterol checked in the past 5 years, else 0",
            "BMI": "Body mass index (weight in kg / height in m^2)",
            "Smoker": "1 if smoked at least 100 cigarettes in lifetime, else 0",
            "Stroke": "1 if ever told you had a stroke, else 0",
            "HeartDiseaseorAttack": "1 if coronary heart disease (CHD) or myocardial infarction (MI), else 0",
            "PhysActivity": "1 if physical activity in past 30 days (not including job), else 0",
            "Fruits / Veggies": "1 if consumes fruit / vegetables 1 or more times per day, else 0",
            "HvyAlcoholConsump": "Heavy drinking indicator (adult men >=14 drinks/wk, women >=7 drinks/wk)",
            "AnyHealthcare / NoDocbcCost": "Healthcare coverage indicator / could not see doctor due to cost",
            "GenHlth": "Self-rated general health (1=Excellent, 2=Very good, 3=Good, 4=Fair, 5=Poor)",
            "MentHlth / PhysHlth": "Number of days in past 30 days with poor mental / physical health (0-30)",
            "DiffWalk": "1 if serious difficulty walking or climbing stairs, else 0",
            "Sex": "0 = Female, 1 = Male",
            "Age": "13-level BRFSS age category (1 = 18-24, 2 = 25-29, ..., 13 = 80+)",
            "Education": "Education level code (1-6)",
            "Income": "Annual household income code (1-8)",
        }
        for feature, description in feature_info.items():
            with st.expander(feature):
                st.write(description)
if __name__ == "__main__":
    main()
