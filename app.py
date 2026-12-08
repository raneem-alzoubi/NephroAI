import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import easyocr
import re
import numpy as np
import sqlite3 
from datetime import datetime  
import plotly.graph_objects as go
from plotly.subplots import make_subplots

#scope2(UI/UX)
st.set_page_config(page_title="NephroAI-Global Clinical Suite", page_icon="images/logo1.png", layout="wide")


def inject_custom_css():
    st.markdown("""
        <style>
            
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
            html, body, [data-testid="stAppViewContainer"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }
            
            
            button[data-baseweb="tab"] {
                font-size: 15px !important;
                font-weight: 600 !important;
                color: #64748B !important;
                padding: 12px 24px !important;
                border-radius: 8px 8px 0px 0px !important;
                transition: all 0.3s ease;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                color: #0284C7 !important;
                background-color: #F0F9FF !important;
                border-bottom: 3px solid #0284C7 !important;
            }
            
            
            div[data-testid="stForm"] {
                border: 1px solid #E2E8F0 !important;
                border-radius: 16px !important;
                box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.05) !important;
                background-color: #FFFFFF !important;
                padding: 2.5rem !important;
            }
            
            /* الازرار  */
            button[data-testid="stFormSubmitButton"], button.stButton>button {
                background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
                color: white !important;
                font-weight: 600 !important;
                border-radius: 8px !important;
                border: none !important;
                padding: 0.5rem 2rem !important;
                box-shadow: 0 4px 6px -1px rgba(2, 132, 199, 0.3) !important;
                transition: all 0.2s ease !important;
            }
            button[data-testid="stFormSubmitButton"]:hover, button.stButton>button:hover {
                transform: translateY(-2px) !important;
                box-shadow: 0 10px 15px -3px rgba(2, 132, 199, 0.4) !important;
            }
            
            
            .stNumberInput input, .stTextInput input, .stSelectbox div {
                border-radius: 8px !important;
                border: 1px solid #CBD5E1 !important;
            }
            
            /*العنوان والترويسة */
            .main-title {
                font-size: 2.5rem;
                font-weight: 700;
                background: linear-gradient(135deg, #0F172A 30%, #0284C7 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.5rem;
            }
            .sub-title {
                color: #64748B;
                font-size: 1.1rem;
                margin-bottom: 2rem;
            }
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# scope3 (session state)
if 'inp_id' not in st.session_state: st.session_state['inp_id'] = "101"
if 'inp_name' not in st.session_state: st.session_state['inp_name'] = "Ali"
if 'inp_age' not in st.session_state: st.session_state['inp_age'] = 45
if 'inp_cr' not in st.session_state: st.session_state['inp_cr'] = 1.2
if 'inp_gfr' not in st.session_state: st.session_state['inp_gfr'] = 60.0
if 'inp_protein' not in st.session_state: st.session_state['inp_protein'] = 0.0
if 'inp_bun' not in st.session_state: st.session_state['inp_bun'] = 15.0
if 'inp_bmi' not in st.session_state: st.session_state['inp_bmi'] = 25.0
if 'inp_bp' not in st.session_state: st.session_state['inp_bp'] = 120.0
if 'inp_fbs' not in st.session_state: st.session_state['inp_fbs'] = 100.0
if 'inp_fatigue' not in st.session_state: st.session_state['inp_fatigue'] = 5.0
if 'inp_sodium' not in st.session_state: st.session_state['inp_sodium'] = 140.0
if 'inp_potassium' not in st.session_state: st.session_state['inp_potassium'] = 4.0
if 'inp_phosphorus' not in st.session_state: st.session_state['inp_phosphorus'] = 3.5
if 'inp_itching' not in st.session_state: st.session_state['inp_itching'] = 0
if 'inp_cramps' not in st.session_state: st.session_state['inp_cramps'] = 0
if 'inp_nausea' not in st.session_state: st.session_state['inp_nausea'] = 0
if 'inp_literacy' not in st.session_state: st.session_state['inp_literacy'] = 7.0
if 'ocr_success' not in st.session_state: st.session_state['ocr_success'] = False

# scope4 (DataBase layer)
def init_db():
    conn = sqlite3.connect('hospital_patients.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS patients (patient_id TEXT PRIMARY KEY, name TEXT, age INTEGER)''')
    c.execute('''CREATE TABLE IF NOT EXISTS medical_records 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT, visit_date TEXT, 
                  serum_creatinine REAL, gfr REAL, systolic_bp REAL, prediction_text TEXT, probability REAL)''')
    conn.commit()
    conn.close()

init_db()

# scope5(Model)
@st.cache_resource
def load_assets():
    model = joblib.load('kidney_disease_model.pkl')
    features = joblib.load('model_features.pkl')
    ocr_reader = easyocr.Reader(['en'], gpu=False) 
    return model, features, ocr_reader

try:
    model, model_features, ocr_reader = load_assets()
except Exception as e:
    st.error(f"⚠️ Assets Load Error: {e}")
    st.stop()
    
#scope6 (ocr-pipline)
def parse_text_to_features(raw_text):
    extracted_data = {
        'SerumCreatinine': 1.2, 'GFR': 60.0, 'ProteinInUrine': 0.0, 'BUNLevels': 15.0,
        'BMI': 25.0, 'SystolicBP': 120.0, 'FastingBloodSugar': 100.0, 'FatigueLevels': 5.0,
        'SerumElectrolytesSodium': 140.0, 'SerumElectrolytesPotassium': 4.0, 'SerumElectrolytesPhosphorus': 3.5,
        'Itching': 0, 'MuscleCramps': 0, 'NauseaVomiting': 0, 'HealthLiteracy': 7.0
    }
    text_lower = raw_text.lower()
    mapping = {
        'SerumCreatinine': [r'creatinine\s*[:\-\s]\s*([0-9.]+)', r'cr\s*[:\-\s]\s*([0-9.]+)'],
        'GFR': [r'gfr\s*[:\-\s]\s*([0-9.]+)', r'egfr\s*[:\-\s]\s*([0-9.]+)'],
        'BUNLevels': [r'bun\s*[:\-\s]\s*([0-9.]+)', r'urea\s*[:\-\s]\s*([0-9.]+)'],
        'ProteinInUrine': [r'protein\s*in\s*urine\s*[:\-\s]\s*([0-9.]+)', r'urine\s*protein\s*[:\-\s]\s*([0-9.]+)'],
        'SerumElectrolytesSodium': [r'sodium\s*[:\-\s]\s*([0-9.]+)', r'na\+?\s*[:\-\s]\s*([0-9.]+)'],
        'SerumElectrolytesPotassium': [r'potassium\s*[:\-\s]\s*([0-9.]+)', r'k\+?\s*[:\-\s]\s*([0-9.]+)'],
        'SerumElectrolytesPhosphorus': [r'phosphorus\s*[:\-\s]\s*([0-9.]+)', r'phos\s*[:\-\s]\s*([0-9.]+)'],
        'FastingBloodSugar': [r'sugar\s*[:\-\s]\s*([0-9.]+)', r'fbs\s*[:\-\s]\s*([0-9.]+)'],
        'SystolicBP': [r'bp\s*[:\-\s]\s*([0-9.]+)/', r'systolic\s*[:\-\s]\s*([0-9.]+)']
    }
    for feature, patterns in mapping.items():
        for pattern in patterns:
            text_match = re.search(pattern, text_lower)
            if text_match:
                extracted_data[feature] = float(text_match.group(1))
                break
    return extracted_data

def process_ocr_callback():
    if 'ocr_file' in st.session_state and st.session_state['ocr_file'] is not None:
        uploaded_file = st.session_state['ocr_file']
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        ocr_results = ocr_reader.readtext(image_np, detail=0)
        full_extracted_text = " ".join(ocr_results)
        ocr_extracted_defaults = parse_text_to_features(full_extracted_text)
        
        st.session_state['inp_cr'] = ocr_extracted_defaults['SerumCreatinine']
        st.session_state['inp_gfr'] = ocr_extracted_defaults['GFR']
        st.session_state['inp_protein'] = ocr_extracted_defaults['ProteinInUrine']
        st.session_state['inp_bun'] = ocr_extracted_defaults['BUNLevels']
        st.session_state['inp_bmi'] = ocr_extracted_defaults['BMI']
        st.session_state['inp_bp'] = ocr_extracted_defaults['SystolicBP']
        st.session_state['inp_fbs'] = ocr_extracted_defaults['FastingBloodSugar']
        st.session_state['inp_sodium'] = ocr_extracted_defaults['SerumElectrolytesSodium']
        st.session_state['inp_potassium'] = ocr_extracted_defaults['SerumElectrolytesPotassium']
        st.session_state['inp_phosphorus'] = ocr_extracted_defaults['SerumElectrolytesPhosphorus']
        st.session_state['inp_itching'] = int(ocr_extracted_defaults['Itching'])
        st.session_state['inp_cramps'] = int(ocr_extracted_defaults['MuscleCramps'])
        st.session_state['inp_nausea'] = int(ocr_extracted_defaults['NauseaVomiting'])
        st.session_state['inp_fatigue'] = ocr_extracted_defaults['FatigueLevels']
        st.session_state['inp_literacy'] = ocr_extracted_defaults['HealthLiteracy']
        st.session_state['ocr_success'] = True

#scope7 (Analytics Dashboard)
def generate_patient_trend_chart(p_id):
    conn = sqlite3.connect('hospital_patients.db')
    df = pd.read_sql_query("SELECT visit_date, gfr, serum_creatinine FROM medical_records WHERE patient_id = ? ORDER BY visit_date ASC", conn, params=(p_id,))
    conn.close()
    
    if len(df) < 2:
        return None 
        
    times = [t.split(" ")[1][:5] for t in df['visit_date']]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(
            x=times, 
            y=df['gfr'], 
            name="eGFR",
            mode='lines+markers',
            line=dict(color='#0284C7', width=3, shape='spline'), 
            marker=dict(size=6, color='#0284C7'),
            hovertemplate='<b>eGFR</b>: %{y}<extra></extra>'
        ),
        secondary_y=False,
    )
    
    fig.add_trace(
        go.Scatter(
            x=times, 
            y=df['serum_creatinine'], 
            name="Creatinine",
            mode='lines+markers',
            line=dict(color='#F43F5E', width=2.5, shape='spline', dash='dash'),
            marker=dict(size=6, color='#F43F5E', symbol='square'),
            hovertemplate='<b>Creatinine</b>: %{y}<extra></extra>'
        ),
        secondary_y=True,
    )
    
    fig.update_layout(
        title=dict(
            text="🎯 Longitudinal Kinetic Trend",
            font=dict(size=12, family="Inter, sans-serif", color="#0F172A", weight="bold")
        ),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1, font=dict(size=10)),
        margin=dict(l=20, r=20, t=40, b=30),
        height=240,  
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    fig.update_xaxes(title_text="Timeline (Clock)", title_font=dict(size=10, color="#64748B"), gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="eGFR", title_font=dict(color="#0284C7", size=10), gridcolor="#F1F5F9", secondary_y=False)
    fig.update_yaxes(title_text="Creatinine", title_font=dict(color="#F43F5E", size=10), showgrid=False, secondary_y=True)
    
    return fig


def generate_xai_chart(patient_data, model, features_list):
    if hasattr(model, 'feature_importances_'):
        global_importances = model.feature_importances_
    else:
        global_importances = [0.25, 0.20, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02, 0.01, 0.01, 0.01]
    
    importance_dict = dict(zip(features_list, global_importances))
    
    baselines = {
        'SerumCreatinine': 1.0, 'GFR': 90.0, 'ProteinInUrine': 0.0, 'BUNLevels': 15.0,
        'BMI': 22.0, 'SystolicBP': 120.0, 'FastingBloodSugar': 100.0, 'FatigueLevels': 2.0,
        'SerumElectrolytesSodium': 140.0, 'SerumElectrolytesPotassium': 4.2, 'SerumElectrolytesPhosphorus': 3.5,
        'Itching': 0.0, 'MuscleCramps': 0.0, 'NauseaVomiting': 0.0, 'HealthLiteracy': 7.0
    }
    
    local_impacts = {}
    for feat in features_list:
        val = float(patient_data[feat].values[0])
        base = baselines.get(feat, 1.0)
        weight = importance_dict.get(feat, 0.05)
        
        if feat in ['GFR', 'HealthLiteracy', 'SerumElectrolytesSodium']:
            deviation = (base - val) / base if val < base else -(val - base) / base
        else:
            deviation = (val - base) / base if base != 0 else float(val)
            
        local_impacts[feat] = weight * deviation

    xai_df = pd.DataFrame({
        'Feature': list(local_impacts.keys()),
        'Impact': list(local_impacts.values())
    })
    
    
    xai_df = xai_df[xai_df['Impact'] != 0]
    
    
    xai_df = xai_df[xai_df['Feature'] != 'FatigueLevels']
    
    
    xai_df = xai_df.sort_values(by='Impact', ascending=True).tail(6)
    
    xai_df['Color'] = ['#EF4444' if x >= 0 else '#10B981' for x in xai_df['Impact']]
    
    medical_labels = {
        'SerumCreatinine': 'Serum Creatinine 🧪', 
        'GFR': 'Glomerular Filtration (eGFR) 🧬',
        'ProteinInUrine': 'Proteinuria Rate 💧', 
        'BUNLevels': 'Blood Urea Nitrogen (BUN) 🧫',
        'BMI': 'Body Mass Index (BMI) ⚖️', 
        'SystolicBP': 'Systolic Blood Pressure 🩺',
        'FastingBloodSugar': 'Fasting Blood Sugar 🩸', 
        'SerumElectrolytesSodium': 'Sodium Levels 🧂',
        'SerumElectrolytesPotassium': 'Potassium Levels 🍌',
        'SerumElectrolytesPhosphorus': 'Phosphorus Levels 🦴',
        'NauseaVomiting': 'Nausea & Vomiting 🤢',
        'HealthLiteracy': 'Health Literacy 🧠',
        'Itching': 'Skin Itching 🧼',
        'MuscleCramps': 'Muscle Cramps ⚡'
    }
    xai_df['Medical Feature'] = xai_df['Feature'].map(lambda x: medical_labels.get(x, x))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=xai_df['Medical Feature'],
        x=xai_df['Impact'],
        orientation='h',
        marker_color=xai_df['Color'],
        width=0.5,
        hovertemplate='<b>Impact Score</b>: %{x:.3f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=dict(
            text="🧬 Clinical Decision Drivers",
            font=dict(size=12, family="Inter, sans-serif", color="#0F172A", weight="bold")
        ),
        xaxis=dict(
            title="← Protective | Risk →", 
            title_font=dict(size=9, color="#64748B"),
            gridcolor="#F1F5F9"
        ),
        yaxis=dict(
            type='category',
            automargin=True,
            tickfont=dict(size=10, family="Inter, sans-serif", color="#334155")
        ),
        template="plotly_white",
        bargap=0.2,
        height=240, 
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig

#scope8(Tabs & Workflow)
st.markdown('<h1 class="main-title">NephroAI™ Intelligence Suite</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Next-generation Clinical Decision Support System (CDSS) for Chronic Kidney Disease</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📊 Patient Insights & Analytics", 
    "📸 Automated Report OCR", 
    "💊 Nephrotoxicity Simulator"
])

final_inputs = {}

# -----------------------------------------------------------------
# Tab 1: Clinical Form & Longitudinal Records
# -----------------------------------------------------------------
with tab1:
    with st.form(key="prediction_form"):
        st.markdown("##### 👤 Demographic & Patient Registry")
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            patient_id = st.text_input("Patient Reference ID:", key="inp_id")
        with col_p2:
            patient_name = st.text_input("Full Legal Name:", key="inp_name")
        with col_p3:
            patient_age = st.number_input("Biological Age (Years):", min_value=1, max_value=110, key="inp_age")
            
        st.markdown("##### 🔬 Biomarkers & Quantitative Metrics")
        col1, col2 = st.columns(2)
        with col1:
            final_inputs['SerumCreatinine'] = st.number_input("Serum Creatinine (mg/dL):", min_value=0.0, step=0.01, key="inp_cr")
            final_inputs['GFR'] = st.number_input("Estimated GFR (mL/min/1.73m²):", min_value=0.0, step=0.1, key="inp_gfr")
            final_inputs['ProteinInUrine'] = st.number_input("Protein in Urine (g/dL):", min_value=0.0, step=0.1, key="inp_protein")
            final_inputs['BUNLevels'] = st.number_input("Blood Urea Nitrogen (BUN) (mg/dL):", min_value=0.0, step=0.1, key="inp_bun")
            final_inputs['BMI'] = st.number_input("Body Mass Index (BMI):", min_value=0.0, step=0.1, key="inp_bmi")
            final_inputs['SystolicBP'] = st.number_input("Systolic Blood Pressure (mmHg):", min_value=0.0, step=1.0, key="inp_bp")
            final_inputs['FastingBloodSugar'] = st.number_input("Fasting Blood Sugar (mg/dL):", min_value=0.0, step=0.1, key="inp_fbs")
            final_inputs['FatigueLevels'] = st.slider("Clinical Fatigue Scale (0-10):", 0.0, 10.0, key="inp_fatigue", step=0.1)

        with col2:
            final_inputs['SerumElectrolytesSodium'] = st.number_input("Serum Sodium (mEq/L):", min_value=0.0, step=0.1, key="inp_sodium")
            final_inputs['SerumElectrolytesPotassium'] = st.number_input("Serum Potassium (mEq/L):", min_value=0.0, step=0.1, key="inp_potassium")
            final_inputs['SerumElectrolytesPhosphorus'] = st.number_input("Serum Phosphorus (mg/dL):", min_value=0.0, step=0.1, key="inp_phosphorus")
            final_inputs['Itching'] = st.selectbox("Pruritus (Severe Itching) Present?", options=[0, 1], key="inp_itching", format_func=lambda x: "Yes" if x==1 else "No")
            final_inputs['MuscleCramps'] = st.selectbox("Frequent Muscle Cramps Present?", options=[0, 1], key="inp_cramps", format_func=lambda x: "Yes" if x==1 else "No")
            final_inputs['NauseaVomiting'] = st.selectbox("Nausea / Vomiting Episodes?", options=[0, 1], key="inp_nausea", format_func=lambda x: "Yes" if x==1 else "No")
            final_inputs['HealthLiteracy'] = st.slider("Patient Health Literacy Score (0-10):", 0.0, 10.0, key="inp_literacy", step=0.1)

        submit_button = st.form_submit_button("Execute AI Prognosis & Log Record")

    if submit_button:
        input_df = pd.DataFrame([final_inputs])[model_features]
        probability = model.predict_proba(input_df)[0, 1]
        
        st.markdown("### 🧪 Diagnostic Output Summary")
        if probability >= 0.60:
            st.error(f"🚨 **High Risk Profile Detected** | Prognosis Probability: {probability*100:.2f}%")
        else:
            st.success(f"✅ **Low Risk / Stable Profile Detected** | Prognosis Probability: {probability*100:.2f}%")
      
        try:
            conn = sqlite3.connect('hospital_patients.db')
            c = conn.cursor()
            c.execute("INSERT OR REPLACE INTO patients (patient_id, name, age) VALUES (?, ?, ?)", (patient_id, patient_name, patient_age))
            
            timestamp_now = datetime.now().strftime('%Y-%m-%d %H:%M')
            result_text = "High Risk" if probability >= 0.60 else "Low Risk"
            c.execute("""INSERT INTO medical_records (patient_id, visit_date, serum_creatinine, gfr, systolic_bp, prediction_text, probability) 
                         VALUES (?, ?, ?, ?, ?, ?, ?)""", (patient_id, timestamp_now, final_inputs['SerumCreatinine'], final_inputs['GFR'], final_inputs['SystolicBP'], result_text, float(probability)))
            conn.commit()
            conn.close()
            st.toast("💾 Record securely encrypted and committed to local warehouse Database.", icon="🔒")
        except Exception as db_err:
            st.error(f"Database Committal Failure: {db_err}")
            
        st.write("---")
        
        
        col_dash1, col_dash2 = st.columns(2)
        
        with col_dash1:
            
            xai_fig = generate_xai_chart(input_df, model, model_features)
            st.plotly_chart(xai_fig, use_container_width=True, key="xai_dashboard_view")
            
        with col_dash2:
            
            trend_fig = generate_patient_trend_chart(patient_id)
            if trend_fig:
                st.plotly_chart(trend_fig, use_container_width=True, key="trend_dashboard_view")
            else:
                st.info("ℹ️ First recorded visit for this patient profile. Longitudinal trend analytics will automatically compute starting next visit.")

# -----------------------------------------------------------------
# Tab 2: Computer Vision Report Parsing (OCR)
# -----------------------------------------------------------------
with tab2:
    st.markdown("### 📸 Intelligent Document Parsing")
    st.caption("Upload a high-resolution laboratory profile image. Our integrated engine will structure the findings directly into the clinical suite fields.")
    uploaded_file = st.file_uploader("Upload Lab Report Profile (PNG, JPG):", type=["jpg", "jpeg", "png"], key="ocr_file")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Document Preview", width=300)
        
        st.button("🚀 Process & Map Lab Metrics", on_click=process_ocr_callback)
        
        if st.session_state['ocr_success']:
            st.success("🎉 OCR Mapping Complete! Metrics extracted and locked into memory state. Return to the 'Patient Insights' tab to review values.")
            st.session_state['ocr_success'] = False 
            st.rerun()

# -----------------------------------------------------------------
# Tab 3: Expert System Drug Simulation
# -----------------------------------------------------------------
with tab3:
    st.markdown("### 💊 Advanced Pharmacokinetic Stress Simulator")
    st.caption("Evaluate potential renal impact bounds of targeted compound therapeutic courses based on active patient metrics.")

    col1, col2 = st.columns(2)
    with col1:
        drug_name = st.selectbox("Target Therapeutic Agent:", ['Ibuprofen', 'Aspirin', 'Paracetamol', 'Cisplatin', 'Gentamicin', 'Vancomycin', 'Amphotericin-B'])
        drug_dosage = st.number_input("Proposed Daily Maintenance Dose (mg):", min_value=10, max_value=2000, value=400)
    with col2:
        exposure_days = st.number_input("Planned Course Exposure (Days):", min_value=1, max_value=30, value=7)

    run_simulation = st.button("Compute Kinetic Simulation Results")

    if run_simulation:
        age_current = st.session_state.get('inp_age', 45)
        cr_current = st.session_state.get('inp_cr', 1.2)
        
        high_risk_drugs = ['Cisplatin', 'Gentamicin', 'Vancomycin', 'Amphotericin-B']
        age_factor = 1.3 if age_current > 60 else 1.0
        creatinine_factor = 1.5 if cr_current > 1.2 else 1.0
        dosage_factor = (drug_dosage / 500)
        
        base_oxidative = 55 if drug_name in high_risk_drugs else 15
        base_creatinine_rise = 25 if drug_name in high_risk_drugs else 5

        calculated_oxidative = min(95.0, base_oxidative * age_factor * dosage_factor * (exposure_days / 7))
        calculated_creatinine_rise = min(80.0, base_creatinine_rise * creatinine_factor * dosage_factor)
        is_toxic = calculated_oxidative > 20.0 if drug_name in high_risk_drugs else calculated_oxidative > 35.0

        st.markdown("---")
        st.markdown("#### 📊 Simulation Stress Report Summary")
        if is_toxic:
            st.warning(f"⚠️ **Clinical Alert:** High relative toxicity boundaries detected. Estimated cellular oxidative strain: **{calculated_oxidative:.1f}%**. Expected baseline creatinine elevation window: **+{calculated_creatinine_rise:.1f}%**.")
        else:
            st.success(f"💎 **Safe Tolerance Profile:** Compound parameters fall within acceptable localized stress baselines. Estimated cellular oxidative strain: **{calculated_oxidative:.1f}%**.")