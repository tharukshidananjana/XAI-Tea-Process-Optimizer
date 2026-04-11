import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import matplotlib
import plotly.graph_objects as go
import plotly.express as px
import os
from matplotlib.font_manager import FontProperties
from scipy.optimize import minimize
from fpdf import FPDF
import base64
import random


# --- Page Config ---
st.set_page_config(page_title="TeaPro AI Optimizer", layout="wide", initial_sidebar_state="expanded")

# --- Font Fix for Sinhala & Tamil & LaTeX Error Fix ---
# Disabling LaTeX to prevent rendering issues in specific environments
# Path to the font file located inside the project's fonts folder
font_path = "Nirmala.ttf" 

if os.path.exists(font_path):
    # Load the specific font file properties
    f_prop = FontProperties(fname=font_path)
    # Automatically retrieve the internal font name from the file
    font_name = f_prop.get_name()
    
    # Apply the loaded font as the primary sans-serif font for all Matplotlib charts
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [font_name]
else:
    # Fallback to default system sans-serif font if the file is missing
    f_prop = FontProperties(family='sans-serif', size=12)

# --- Matplotlib Rendering Settings ---
# Disable LaTeX to prevent rendering issues in specific server environments
matplotlib.rcParams['text.usetex'] = False
# Use custom math font settings to handle symbols correctly without LaTeX
matplotlib.rcParams['mathtext.fontset'] = 'custom'
matplotlib.rcParams['mathtext.default'] = 'regular'
# Ensure minus signs and special characters are displayed correctly
matplotlib.rcParams['axes.unicode_minus'] = False

# Load font properties for multilingual support
f_prop = FontProperties(family='Nirmala UI', size=12)

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
    .stApp {
        background-color: #f0f7f4 !important;
        color: #1a1a1a !important;
    }
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
    }
    
    div.stButton > button {
        background-color: #2e7d32 !important;
        color: white !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        border: none !important;
        width: 100% !important;
        padding: 10px !important;
        box-shadow: 0px 2px 4px rgba(0,0,0,0.1);
    }
    
    div.stDownloadButton > button {
        background-color: #2e7d32 !important;
        color: white !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        border: none !important;
        width: 100% !important;
        padding: 10px !important;
    }

    div.stButton > button:hover, div.stDownloadButton > button:hover {
        background-color: #1b5e20 !important;
        color: white !important;
    }

    div[data-baseweb="slider"] > div > div {
        background-color: #2e7d32 !important;
    }
    div[role="slider"] {
        background-color: #ffffff !important;
        border: 2px solid #2e7d32 !important;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; width: 100%; }
    .stTabs [data-baseweb="tab"] {
        height: 70px !important; width: 20% !important;
        background-color: #ffffff !important; border-radius: 10px !important;
        border: 2px solid #2e7d32 !important; font-size: 26px !important; 
        font-weight: 800 !important; color: #2e7d32 !important;
        display: flex !important; align-items: center !important; justify-content: center !important;
    }
    .stTabs [data-baseweb="tab"] div p { font-size: 20px !important; font-weight: 800 !important; margin: 0px !important; color: #2e7d32 !important; }
    .stTabs [aria-selected="true"] { background-color: #2e7d32 !important; }
    .stTabs [aria-selected="true"] div p { color: white !important; }
    
    h1, h2, h3, p, span, label, .stMarkdown {
        color: #1a1a1a !important;
    }
    [data-testid="stMetricValue"] {
        color: #2e7d32 !important;
    }

    [data-testid="stFileUploader"] {
        background-color: #262730 !important; 
        border: 2px dashed #2e7d32 !important;
        border-radius: 10px !important;
        padding: 10px !important;
    }
    
    [data-testid="stFileUploader"] section div {
        color: white !important;
    }
    
    [data-testid="stFileUploader"] small {
        color: white !important;
    }

    [data-testid="stFileUploader"] button {
        color: white !important;
        border: 1px solid white !important;
        background-color: transparent !important;
    }

    [data-testid="stFileUploader"] label p {
        color: white !important;
    }

    .emergency-alert {
        padding: 20px;
        background-color: #ff4b4b;
        color: white;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 20px;
        animation: blinker 1.5s linear infinite;
    }
    @keyframes blinker {
        50% { opacity: 0.5; }
    }
    </style>
    """, unsafe_allow_html=True)

# --- Multilingual Dictionary ---
languages = {
    'English': {
        'title': "🍃 TeaPro AI: Intelligent Factory Suite",
        'tab1': "📊 STATUS", 'tab2': "🚀 OPTIMIZE", 'tab3': "💰 SAVINGS", 'tab4': "🔬 RESEARCH", 'tab5': "📷 VISION",
        'temp': "Temperature", 'hum': "Humidity", 'time': "Drying Time",
        'predict_lbl': "CURRENT QUALITY", 'profit_lbl': "ESTIMATED PROFIT",
        'opt_header': "🚀 Quality Control Meter",
        'opt_msg': "Below is your real-time quality standing:",
        'setpoint': "✅ Factory Setpoints: Stable",
        'rec_good': "💡 Status: Excellent quality. Keep it up!",
        'rec_bad': "⚠️ Status: Quality is low. Adjust settings.",
        'footer': "Calculated based on quality score.",
        'gauge_title': "Quality Level",
        'reset_btn': "🔄 Reset to Defaults",
        'exp_title': "🔍 Understanding the Chart",
        'exp_red': "🔴 **Red Bars:** These factors are **increasing** your tea quality.",
        'exp_blue': "🔵 **Blue Bars:** These factors are **decreasing** your tea quality.",
        'exp_summary': "The chart shows how the AI calculated the final quality score based on current sensor data.",
        'ai_advice': "💡 **AI Advice:**",
        'advice_low': "Reducing Temperature and slightly increasing Drying Time can improve quality.",
        'advice_high': "Current settings are ideal for high-quality production.",
        'profit_chart': "Profit Breakdown",
        'chart_desc': "The green area shows current profit, and the red area shows the potential profit gain by improving quality.",
        'legend_profit': "Current Profit",
        'legend_gap': "Potential Gap",
        'res_header': "🔬 Advanced Statistical Insights",
        'feat_title': "Global Feature Influence",
        'corr_title': "Parameter Relationship Map",
        'feat_desc': "This chart quantifies how much each parameter influences the final quality prediction.",
        'corr_desc': "Correlation matrix identifying mathematical relationships between input variables and quality.",
        'axis_feat': "Feature", 'axis_imp': "Importance",
        'opt_engine_title': "🎯 AI Prescriptive Optimizer",
        'opt_engine_desc': "Set your target quality and the AI will find the most efficient factory parameters.",
        'target_lbl': "Set Target Quality (%)",
        'find_btn': "Find Optimal Settings",
        'shap_global': "Global Impact Summary (XAI)",
        'alert_msg': "🚨 CRITICAL: QUALITY BELOW 70%!",
        'action_plan': "Action Plan: Increase Drying Time by 5 mins and check humidity sensors.",
        'report_btn': "📄 Export Management Report",
        'vision_header': "📷 AI Visual Inspection (Beta)",
        'vision_upload': "Upload Tea Leaf Image",
        'vision_analyze': "Analyze Quality via Image",
        'maintenance_warn': "⚠️ SENSOR ALERT: Calibration required! Temp exceeds 200°F.",
        'leaf_type_lbl': "Identified Leaf Type",
        'v_score_lbl': "Visual Quality Score",
        'whatif_title': "💡 Advanced What-If Analysis",
        'whatif_desc': "Simulate changes to see the impact on profit:",
        'whatif_change_t': "Change Temp (°F)",
        'whatif_change_h': "Change Humidity (%)",
        'whatif_change_d': "Change Drying Time (min)",
        'whatif_res': "Projected Profit Impact"
    },
    'සිංහල': {
        'tab1': "📊 තත්ත්වය", 'tab2': "🚀 ප්‍රශස්තකරණය", 'tab3': "💰 ලාභය", 'tab4': "🔬 පර්යේෂණ", 'tab5': "📷 පෙනුම",
        'title': "🍃 TeaPro AI: බුද්ධිමත් කර්මාන්තශාලා පද්ධතිය",
        'temp': "උෂ්ණත්වය", 'hum': "ආර්ද්‍රතාවය", 'time': "වියළන කාලය",
        'predict_lbl': "වත්මන් ගුණාත්මකභාවය", 'profit_lbl': "ඇස්තමේන්තුගත ලාභය",
        'opt_header': "🚀 ගුණාත්මක පාලන මීටරය",
        'opt_msg': "ඔබේ නිෂ්පාදනයේ තත්ත්වය පහතින් බලන්න:",
        'setpoint': "✅ කර්මාන්තශාලා සැකසුම්: ස්ථාවරයි",
        'rec_good': "💡 තත්ත්වය: ඉහළම ගුණාත්මකභාවය! මේ අයුරින්ම පවත්වා ගන්න.",
        'rec_bad': "⚠️ තත්ත්වය: ගුණාත්මකභාවය අඩුයි. සැකසුම් වෙනස් කරන්න.",
        'footer': "ගුණාත්මක අගය මත පදනම්ව ගණනය කරන ලදී.",
        'gauge_title': "ගුණාත්මක මට්ටම",
        'reset_btn': "🔄 මුල් සැකසුම් වලට",
        'exp_title': "🔍 ප්‍රස්ථාරය තේරුම් ගනිමු",
        'exp_red': "🔴 **රතු පාට තීරු:** මෙම සාධක නිසා ඔබේ තේ වල ගුණාත්මකභාවය **වැඩි වී** ඇත.",
        'exp_blue': "🔵 **නිල් පාට තීරු:** මෙම සාධක නිසා ඔබේ තේ වල ගුණාත්මකභාවය **අඩු වී** ඇත.",
        'exp_summary': "දත්ත විශ්ලෑෂණය කර අවසාන ගුණාත්මක අගය ලබා ගැනීමට AI එක තීරණ ගත් ආකාරය ඉහත දැක්වේ.",
        'ai_advice': "💡 **AI උපදෙස්:**",
        'advice_low': "උෂ්ණත්වය මඳක් අඩු කර වියළන කාලය වැඩි කිරීමෙන් ගුණාත්මකභාවය ඉහළ නැංවිය හැක.",
        'advice_high': "වත්මන් සැකසුම් නිෂ්පාදනය සඳහා ඉතාමත් සුදුසුයි.",
        'profit_chart': "ලාභය ගණනය කිරීමේ සාරාංශය",
        'chart_desc': "කොළ පැහැයෙන් දැනට ලැබෙන ලාභයත්, රතු පැහැයෙන් ගුණාත්මකභාවය වැඩි කිරීමෙන් ලබාගත හැකි අමතර ලාභයත් පෙන්වයි.",
        'legend_profit': "වත්මන් ලාභය",
        'legend_gap': "අහිමි වූ ලාභය",
        'res_header': "🔬 උසස් සංඛ්‍යානමය දත්ත",
        'feat_title': "සාධක වල බලපෑම (Importance)",
        'corr_title': "පරාමිතීන් අතර සම්බන්ධතාවය",
        'feat_desc': "මෙම ප්‍රස්ථාරයෙන් එක් එක් සාධකය තේ වල ගුණාත්මකභාවය තීරණය කිරීමට කෙතරම් දායක වේදැයි පෙන්වයි.",
        'corr_desc': "සාධක අතර ඇති ගණිතමය සම්බන්ධතාවය හඳුනා ගැනීම සඳහා වන සහසම්බන්ධතා අනුසාරය (Correlation Matrix).",
        'axis_feat': "සාධකය", 'axis_imp': "වැදගත්කම",
        'opt_engine_title': "🎯 AI ප්‍රශස්තකරණ එන්ජිම",
        'opt_engine_desc': "ඔබට අවශ්‍ය ගුණාත්මක මට්ටම තෝරන්න. ඒ සඳහා අවශ්‍ය හොඳම සැකසුම් AI මගින් සොයා දෙනු ඇත.",
        'target_lbl': "අවශ්‍ය ගුණාත්මක මට්ටම (%)",
        'find_btn': "හොඳම සැකසුම් සොයන්න",
        'shap_global': "සාධක වල පොදු බලපෑම (XAI Summary)",
        'alert_msg': "🚨 අනතුරු ඇඟවීම: ගුණාත්මකභාවය 70% ට වඩා අඩුයි!",
        'action_plan': "ක්‍රියාකාරී සැලසුම: වියළන කාලය විනාඩි 5 කින් වැඩි කර ආර්ද්‍රතාවය පරීක්ෂා කරන්න.",
        'report_btn': "📄 කළමනාකරණ වාර්තාව ලබාගන්න",
        'vision_header': "📷 AI දෘශ්‍ය පරීක්ෂාව (Beta)",
        'vision_upload': "තේ කොළ වල පින්තූරයක් ඇතුළත් කරන්න",
        'vision_analyze': "පින්තූරය මගින් ගුණාත්මකභාවය පරීක්ෂා කරන්න",
        'maintenance_warn': "⚠️ නඩත්තු පණිවිඩය: සංවේදකය (Sensor) ක්‍රමාංකනය අවශ්‍යයි! උෂ්ණත්වය 200°F ඉක්මවා ඇත.",
        'leaf_type_lbl': "හඳුනාගත් පත්‍ර වර්ගය",
        'v_score_lbl': "දෘශ්‍ය ගුණාත්මක ලකුණු",
        'whatif_title': "💡 උසස් 'What-If' විශ්ලේෂණය",
        'whatif_desc': "සාධක වෙනස් කළහොත් ලාභයට වන බලපෑම අනුමාන කරන්න:",
        'whatif_change_t': "උෂ්ණත්වය වෙනස් කිරීම (°F)",
        'whatif_change_h': "ආර්ද්‍රතාවය වෙනස් කිරීම (%)",
        'whatif_change_d': "වියළන කාලය වෙනස් කිරීම (min)",
        'whatif_res': "ලැබිය හැකි ලාභයේ වෙනස"
    },
    'தமிழ்': {
        'tab1': "📊 நிலை", 'tab2': "🚀 உகப்பாக்கம்", 'tab3': "💰 சேமிப்பு", 'tab4': "🔬 ஆராய்ச்சி", 'tab5': "📷 காட்சி",
        'title': "🍃 TeaPro AI: புத்திசாலித்தனமான தொழிற்சாலை தொகுப்பு",
        'temp': "வெப்பநிலை", 'hum': "ஈரப்பதம்", 'time': "உலர்த்தும் நேரம்",
        'predict_lbl': "தற்போதைய தரம்", 'profit_lbl': "மதிப்பிடப்பட்ட லாபம்",
        'opt_header': "🚀 தரக் கட்டுப்பாட்டு மீட்டர்",
        'opt_msg': "உங்கள் தர நிலையை கீழே காண்க:",
        'setpoint': "✅ தொழிற்சாலை அமைப்புகள்: நிலையானது",
        'rec_good': "💡 நிலை: சிறந்த தரம்! இதையே தொடரவும்.",
        'rec_bad': "⚠️ நிலை: தரம் குறைவு. அமைப்புகளை மாற்றவும்.",
        'footer': "தர மதிப்பெண்ணின் அடிப்படையில் கணக்கிடப்பட்டது.",
        'gauge_title': "தர நிலை",
        'reset_btn': "🔄 மீட்டமைக்கவும்",
        'exp_title': "🔍 விளக்கப்படத்தைப் புரிந்துகொள்வது",
        'exp_red': "🔴 **சிவப்பு நிறம்:** இந்த காரணிகள் தேயிலை தரத்தை **அதிகரிக்கின்றன**.",
        'exp_blue': "🔵 **நீல நிறம்:** இந்த காரணிகள் தேயிலை தரத்தை **குறைக்கின்றன**.",
        'exp_summary': "தற்போதைய தரவு இறுதித் தரத்தை எவ்வாறு பாதித்தது என்பதை விளக்கப்படம் காட்டுகிறது.",
        'ai_advice': "💡 **AI ஆலோசனை:**",
        'advice_low': "வெப்பநிலையைக் குறைத்து உலர்த்தும் நேரத்தை அதிகரிப்பது தரத்தை மேம்படுத்தும்.",
        'advice_high': "தற்போதைய அமைப்புகள் தரமான உற்பத்திக்கு ஏற்றவை.",
        'profit_chart': "லாப விவரம்",
        'chart_desc': "பச்சை நிறம் தற்போதைய லாபத்தையும், சிவப்பு நிறம் தரத்தை மேம்படுத்துவதன் மூலம் பெறக்கூடிய கூடுதல் லாபத்தையும் காட்டுகிறது.",
        'legend_profit': "Current Profit",
        'legend_gap': "Potential Gap",
        'res_header': "மேம்பட்ட புள்ளிவிவரங்கள்",
        'feat_title': "முக்கிய காரணிகளின் செல்வாக்கு (Importance)",
        'corr_title': "அளவுருக்களுக்கு இடையிலான தொடர்பு",
        'feat_desc': "ஒவ்வொரு காரணியும் இறுதித் தரக் கணிப்பில் எவ்வளவு தாக்கத்தை ஏற்படுத்துகிறது என்பதை இந்த வரைபடம் காட்டுகிறது.",
        'corr_desc': "மாறிகளுக்கு இடையிலான கணித ரீதியான தொடர்பை அடையாளம் காணும் வரைபடம்.",
        'axis_feat': "காரணி", 'axis_imp': "முக்கியத்துவம்",
        'opt_engine_title': "🎯 AI உகப்பாக்கம் இயந்திரம்",
        'opt_engine_desc': "உங்களுக்குத் தேவையான தர அளவைத் தேர்ந்தெடுக்கவும். அதற்கான சிறந்த அமைப்புகளை AI கண்டறியும்.",
        'target_lbl': "தேவையான தர நிலை (%)",
        'find_btn': "சிறந்த அமைப்புகளைக் கண்டறியவும்",
        'shap_global': "உலகளாவிய தாக்கச் சுருக்கம் (XAI)",
        'alert_msg': "🚨 எச்சரிக்கை: தரம் 70% க்கும் குறைவாக உள்ளது!",
        'action_plan': "செயல் திட்டம்: உலர்த்தும் நேரத்தை 5 நிமிடங்கள் அதிகரிக்கவும்.",
        'report_btn': "📄 அறிக்கையைப் பதிவிறக்கவும்",
        'vision_header': "📷 AI காட்சி ஆய்வு (Beta)",
        'vision_upload': "தேயிலை படத்தைப் பதிவேற்றவும்",
        'vision_analyze': "படத்தின் மூலம் தரத்தை பகுப்பாய்வு செய்யவும்",
        'maintenance_warn': "⚠️ சென்சார் எச்சரிக்கை: அளவுத்திருத்தம் தேவை! வெப்பநிலை 200°F ஐ தாண்டியது.",
        'leaf_type_lbl': "கண்டறியப்பட்ட இலை வகை",
        'v_score_lbl': "காட்சி தர மதிப்பெண்",
        'whatif_title': "💡 What-If ஆய்வு",
        'whatif_desc': "மாற்றங்களைச் செய்து லாபத்தில் ஏற்படும் தாக்கத்தைப் பாருங்கள்:",
        'whatif_change_t': "வெப்பநிலை மாற்றம் (°F)",
        'whatif_change_h': "ஈரப்பத மாற்றம் (%)",
        'whatif_change_d': "உலர்த்தும் நேரம் (min)",
        'whatif_res': "எதிர்பார்க்கப்படும் லாப தாக்கம்"
    }
}

lang_choice = st.sidebar.selectbox("Language / භාෂාව / மொழி", ['English', 'සිංහල', 'தமிழ்'])
c = languages[lang_choice]

# --- Model Loading & Training Logic ---
@st.cache_resource
def get_trained_model():
    n = 10000 
    np.random.seed(42)
    # Generating synthetic data for the model
    T, H, D = np.random.uniform(150, 200, n), np.random.uniform(40, 80, n), np.random.uniform(15, 45, n)
    Q = np.clip(88 - (0.04 * (T - 175)**2) - (0.25 * (H - 60)) + (0.15 * (D - 35)) + np.random.normal(0, 0.5, n), 0, 100)
    df = pd.DataFrame({'Temperature': T, 'Humidity': H, 'Drying_Time': D, 'Quality': Q})
    X = df[['Temperature', 'Humidity', 'Drying_Time']]
    y = df['Quality']
    # Initializing and training the XGBoost Regressor
    model = xgb.XGBRegressor(n_estimators=1000, max_depth=5, learning_rate=0.05).fit(X, y)
    return df, model

data_df, model = get_trained_model()

# --- Sidebar Parameter Controls ---
st.sidebar.markdown(f"### ⚙️ {lang_choice}")
if st.sidebar.button(c['reset_btn']):
    st.session_state['temp'], st.session_state['hum'], st.session_state['time'] = 175, 60, 30
    st.rerun()

s_temp = st.sidebar.slider(f"{c['temp']} (°F)", 150, 200, st.session_state.get('temp', 175), key='temp')
s_hum = st.sidebar.slider(f"{c['hum']} (%)", 40, 80, st.session_state.get('hum', 60), key='hum')
s_time = st.sidebar.slider(f"{c['time']} (min)", 15, 45, st.session_state.get('time', 30), key='time')

# --- Prediction Core Logic ---
input_df = pd.DataFrame([[s_temp, s_hum, s_time]], columns=['Temperature', 'Humidity', 'Drying_Time'])
pred = np.clip(model.predict(input_df)[0], 0, 100)

# --- PDF Export Functionality ---
def create_pdf(p_val, t, h, d, lang):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="TeaPro AI Production Report", ln=True, align='C')
    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Quality Score: {p_val:.2f}%", ln=True)
    pdf.cell(200, 10, txt=f"Temperature: {t} F", ln=True)
    pdf.cell(200, 10, txt=f"Humidity: {h} %", ln=True)
    pdf.cell(200, 10, txt=f"Drying Time: {d} min", ln=True)
    pdf.ln(10)
    pdf.set_font("Arial", 'I', 10)
    pdf.multi_cell(0, 10, txt="This report is AI-generated based on real-time factory sensor data.")
    
    pdf_output = pdf.output(dest='S')
    if isinstance(pdf_output, str):
        return pdf_output.encode('latin-1')
    return bytes(pdf_output)

# --- Main Dashboard UI ---
st.title(c['title'])

# --- Automated Alert System ---
if s_temp >= 200:
    st.warning(c['maintenance_warn'])

if pred < 70:
    st.markdown(f"""<div class="emergency-alert">{c['alert_msg']}<br><span style="font-size: 16px;">{c['action_plan']}</span></div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([c['tab1'], c['tab2'], c['tab3'], c['tab4'], c['tab5']])

# TAB 1: Status (Real-time Monitoring & XAI)
with tab1:
    col_m, col_g = st.columns([1, 2.5])
    with col_m:
        st.metric(c['predict_lbl'], f"{pred:.2f}%")
        st.info("System Online")
        pdf_data = create_pdf(pred, s_temp, s_hum, s_time, lang_choice)
        st.download_button(label=c['report_btn'], data=pdf_data, file_name="TeaPro_Report.pdf", mime="application/pdf")
        
    with col_g:
        st.subheader(f"{lang_choice} Analysis")
        # Generating SHAP values for Explainable AI (XAI)
        explainer = shap.Explainer(model)
        shap_v = explainer(input_df)
        shap_v.feature_names = [c['temp'], c['hum'], c['time']]
        
        plt.close('all') 
        fig, ax = plt.subplots() 
        plt.gcf().set_size_inches(8, 2.5)
        fig.patch.set_facecolor('#f0f7f4')
        ax.set_facecolor('#f0f7f4')
        
        # Displaying waterfall plot for local feature importance
        shap.plots.waterfall(shap_v[0], show=False)
        for label in ax.get_yticklabels(): 
            label.set_fontproperties(f_prop)
        
        plt.xlim(75, 95)
        plt.tight_layout()
        st.pyplot(fig)
        st.write("---")
        st.markdown(f"### {c['exp_title']}")
        st.info(c['exp_summary'])
        st.write(c['exp_red'])
        st.write(c['exp_blue'])

# TAB 2: Optimization (Interactive Gauge & AI Recommendations)
with tab2:
    st.header(c['opt_header'])
    st.write(c['opt_msg'])
    col_opt1, col_opt2 = st.columns([1, 1.2]) 
    with col_opt1:
        # Building the Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = pred,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': c['gauge_title'], 'font': {'size': 24, 'color': '#2e7d32'}},
            number = {'font': {'color': "black", 'size': 50}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "black"},
                'bar': {'color': "#34495E"},
                'bgcolor': "white",
                'borderwidth': 2,
                'steps': [
                    {'range': [0, 50], 'color': '#ff4b4b'},
                    {'range': [50, 80], 'color': '#ffa500'},
                    {'range': [80, 100], 'color': '#2e7d32'}]
            }))
        fig_gauge.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_opt2:
        st.success(c['setpoint'])
        if pred >= 85: st.info(c['rec_good'])
        else: st.warning(c['rec_bad'])
        st.write("---")
        st.write(c['ai_advice'])
        if pred < 85: st.write(c['advice_low'])
        else: st.write(c['advice_high'])

# TAB 3: Profit (Financial Impact & What-If Simulations)
with tab3:
    max_potential = 85000
    profit = (pred / 100) * max_potential
    loss = max_potential - profit
    
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.metric(c['profit_lbl'], f"Rs. {profit:,.2f}", delta=f"{(pred-80):.2f}%")
        st.write("---")
        st.subheader(c['whatif_title'])
        st.write(c['whatif_desc'])
        
        wi_t = st.slider(c['whatif_change_t'], -20, 20, 0, key='wi_t')
        wi_h = st.slider(c['whatif_change_h'], -20, 20, 0, key='wi_h')
        wi_d = st.slider(c['whatif_change_d'], -10, 10, 0, key='wi_d')
        
        # Scenarios for simulated profit impact
        sc_t, sc_h, sc_d = np.clip(s_temp+wi_t, 150, 200), np.clip(s_hum+wi_h, 40, 80), np.clip(s_time+wi_d, 15, 45)
        sc_input = pd.DataFrame([[sc_t, sc_h, sc_d]], columns=['Temperature', 'Humidity', 'Drying_Time'])
        sc_pred = np.clip(model.predict(sc_input)[0], 0, 100)
        sc_profit = (sc_pred / 100) * max_potential
        diff = sc_profit - profit
        
        st.metric(c['whatif_res'], f"Rs. {sc_profit:,.2f}", delta=f"Rs. {diff:,.2f}")
        
    with col2:
        st.subheader(c['profit_chart'])
        fig_pie = go.Figure(data=[go.Pie(
            labels=[c['legend_profit'], c['legend_gap']],
            values=[profit, loss],
            hole=.4,
            marker=dict(colors=['#2e7d32', '#ff4b4b']),
            textinfo='percent+label',
            insidetextorientation='radial'
        )])
        fig_pie.update_layout(height=600, paper_bgcolor='rgba(0,0,0,0)', legend=dict(font=dict(size=18)), margin=dict(t=50, b=50, l=50, r=50))
        st.plotly_chart(fig_pie, use_container_width=True)

# TAB 4: RESEARCH (Parameter Optimization & Global Feature Analytics)
with tab4:
    st.header(c['res_header'])
    st.subheader(c['opt_engine_title'])
    opt_col1, opt_col2 = st.columns([1, 2])
    with opt_col1:
        target_q = st.number_input(c['target_lbl'], 80.0, 100.0, 95.0)
        if st.button(c['find_btn']):
            # Objective function to minimize the distance to target quality
            def objective(x):
                t_df = pd.DataFrame([x], columns=['Temperature', 'Humidity', 'Drying_Time'])
                return abs(model.predict(t_df)[0] - target_q)
            res = minimize(objective, x0=[175, 60, 30], bounds=[(150, 200), (40, 80), (15, 45)], method='L-BFGS-B')
            st.session_state['opt_res'] = res.x
    with opt_col2:
        if 'opt_res' in st.session_state:
            o_t, o_h, o_d = st.session_state['opt_res']
            st.success(f"**AI Recommended Parameters for {target_q}% Quality:**")
            st.write(f"{c['temp']}: {o_t:.1f} °F | {c['hum']}: {o_h:.1f} % | {c['time']}: {o_d:.1f} min")

    res_c1, res_c2 = st.columns(2)
    with res_c1:
        st.subheader(c['feat_title'])
        imp_df = pd.DataFrame({
            'Feature_Name': [c['temp'], c['hum'], c['time']], 
            'Importance_Value': model.feature_importances_
        })
        
        # Horizontal Bar Chart for Feature Importance
        fig_imp = px.bar(
            imp_df, 
            x='Importance_Value', 
            y='Feature_Name', 
            orientation='h', 
            color_discrete_sequence=['#2E8B57']
        )
        
        fig_imp.update_layout(
            font=dict(color="black"),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(240, 248, 255, 0.6)',
            xaxis=dict(
                title=c['axis_imp'],
                showgrid=True, 
                gridcolor='LightGrey',
                tickfont=dict(color="black", size=12)
            ),
            yaxis=dict(
                title=c['axis_feat'],
                tickfont=dict(color="black", size=12),
                autorange="reversed"
            ),
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_imp, use_container_width=True)
    
    with res_c2:
        st.subheader(c['corr_title'])
        # Preparing Correlation Matrix
        corr = data_df.rename(columns={
            'Temperature': c['temp'], 
            'Humidity': c['hum'], 
            'Drying_Time': c['time'], 
            'Quality': c['predict_lbl']
        }).corr()

        # Generating Heatmap for correlations
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            zmin=-1, zmax=1,
            colorscale='GnBu', 
            text=np.round(corr.values, 2), 
            texttemplate="%{text}",
            showscale=True,
            colorbar=dict(tickfont=dict(color="black"))
        ))

        fig_corr.update_layout(
            margin=dict(t=30, b=30, l=30, r=30),
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(tickfont=dict(color="black", size=12, family="Arial Black")),
            yaxis=dict(tickfont=dict(color="black", size=12, family="Arial Black")),
            font=dict(color="black")
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.caption(c['corr_desc'])

# TAB 5: VISION (Computer Vision Simulation)
with tab5:
    st.header(c['vision_header'])
    uploaded_file = st.file_uploader(c['vision_upload'], type=['jpg', 'png', 'jpeg'])
    if uploaded_file:
        st.image(uploaded_file, use_container_width=True)
        if st.button(c['vision_analyze']):
            # Generating a simulated visual quality score
            v_score = np.random.uniform(75, 98)
            
            # Dictionary for professional grade names in multiple languages
            l_types = {
                'English': ["Bud (Top Quality)", "Grade 1 Leaf", "Grade 2 Leaf"], 
                'සිංහල': ["මොට්ටුව (ඉහළම ප්‍රමිතිය)", "පළමු ශ්‍රේණියේ දළු", "දෙවන ශ්‍රේණියේ දළු"], 
                'தமிழ்': ["மொட்டு (உயர்தரம்)", "தரம் 1 இலை", "தரம் 2 இலை"]
            }
            
            v_c1, v_c2 = st.columns(2)
            v_c1.metric(c['v_score_lbl'], f"{v_score:.2f}%")
             
            # Displaying the correct grade name based on user's language choice
            selected_type = random.choice(l_types[lang_choice])
            v_c2.success(f"**{c['leaf_type_lbl']}: {selected_type}**")
    else:
        st.info("Upload image to start.")