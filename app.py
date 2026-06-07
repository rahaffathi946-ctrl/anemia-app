import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title="نظام تشخيص الأنيميا", page_icon="🩸", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700;900&display=swap');

*, *::before, *::after { font-family: 'Cairo', sans-serif !important; box-sizing: border-box; }
html, body, [class*="css"], .main, .stApp { direction: rtl !important; background-color: #f0f0f0 !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 1rem 3rem !important; max-width: 580px !important; margin: auto !important; }

.app-header { text-align: center; padding: 2rem 1rem 1.5rem; margin-bottom: 1rem; }
.app-header .icon-wrap {
    width: 64px; height: 64px; background: #fff0f0; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 1rem; font-size: 2rem; box-shadow: 0 4px 15px rgba(192,57,43,0.15);
}
.app-header h1 { color: #1a1a1a; font-size: 1.4rem; font-weight: 900; margin: 0 0 0.5rem; line-height: 1.4; }
.app-header p { color: #888; font-size: 0.85rem; margin: 0; line-height: 1.6; }

.card { background: white; border-radius: 16px; padding: 1.25rem 1.5rem 1rem; margin-bottom: 0.85rem; box-shadow: 0 2px 8px rgba(0,0,0,0.06); direction: rtl; }

.field-label {
    display: flex; align-items: center; justify-content: center;
    gap: 6px; margin-bottom: 6px; direction: rtl; text-align: center;
}
.field-name { color: #999; font-size: 0.82rem; font-weight: 500; }
.field-name-ar { color: #333; font-size: 0.88rem; font-weight: 700; }
.unit-badge { background: #f0f0f0; color: #888; font-size: 0.68rem; padding: 2px 7px; border-radius: 20px; font-weight: 500; }
.normal-range { color: #bbb; font-size: 0.72rem; text-align: center; margin-top: 3px; margin-bottom: 0.85rem; direction: rtl; }

.stNumberInput, .stSelectbox { direction: rtl !important; }
.stNumberInput input {
    text-align: right !important; direction: rtl !important;
    border-radius: 10px !important; border: 1.5px solid #e8e8e8 !important;
    background: #fafafa !important; color: #333 !important;
    font-family: 'Cairo', sans-serif !important; font-size: 0.95rem !important;
    padding: 0.6rem 0.85rem !important; transition: border-color 0.2s !important;
}
.stNumberInput input:focus { border-color: #C0392B !important; background: white !important; box-shadow: 0 0 0 3px rgba(192,57,43,0.08) !important; }
.stNumberInput input::placeholder { color: #ccc !important; font-size: 0.85rem !important; }
.stSelectbox > div > div { border-radius: 10px !important; border: 1.5px solid #e8e8e8 !important; background: #fafafa !important; direction: rtl !important; text-align: right !important; }

.stFormSubmitButton { display: flex; justify-content: center; margin-top: 0.75rem; }
.stFormSubmitButton > button {
    background: white !important;
    color: #C0392B !important;
    border: 2px solid #C0392B !important;
    border-radius: 10px !important;
    width: auto !important;
    padding: 0.6rem 2.5rem !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    font-family: 'Cairo', sans-serif !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    margin: 0 auto !important;
    display: block !important;
}
.stFormSubmitButton > button:hover {
    background: #C0392B !important;
    color: white !important;
}

.disclaimer { text-align: center; color: #ccc; font-size: 0.75rem; margin-top: 0.75rem; line-height: 1.5; direction: rtl; }
.stAlert { direction: rtl !important; text-align: right !important; border-radius: 12px !important; }

.result-anemic { background: linear-gradient(135deg, #fff8f8, #fff0f0); border: 2px solid #E74C3C; border-radius: 16px; padding: 1.75rem 1.5rem; text-align: center; margin-top: 1rem; direction: rtl; }
.result-normal { background: linear-gradient(135deg, #f8fff9, #f0faf4); border: 2px solid #27AE60; border-radius: 16px; padding: 1.75rem 1.5rem; text-align: center; margin-top: 1rem; direction: rtl; }
.result-icon { font-size: 2.5rem; margin-bottom: 0.5rem; }
.result-title { font-size: 1.5rem; font-weight: 900; margin-bottom: 0.3rem; }
.result-conf { font-size: 0.88rem; margin-bottom: 0.75rem; opacity: 0.65; }
.conf-bar-bg { background: #eee; border-radius: 20px; height: 8px; margin: 0.5rem auto 1.25rem; max-width: 280px; overflow: hidden; }
.conf-bar-red { height: 8px; border-radius: 20px; background: linear-gradient(90deg, #E74C3C, #C0392B); }
.conf-bar-green { height: 8px; border-radius: 20px; background: linear-gradient(90deg, #27AE60, #1E8449); }
.tips-box { background: rgba(255,255,255,0.75); border-radius: 12px; padding: 1rem 1.25rem; text-align: right; margin-top: 0.5rem; direction: rtl; }
.tips-box strong { font-size: 0.88rem; color: #555; }
.tips-box ul { margin: 0.5rem 0 0; padding-right: 1.2rem; }
.tips-box li { font-size: 0.85rem; margin-bottom: 0.35rem; color: #555; line-height: 1.5; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_and_train_model():
    if not os.path.exists('anemia.csv'):
        raise FileNotFoundError("ملف البيانات 'anemia.csv' غير موجود.")
    df = pd.read_csv('anemia.csv')
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    X = df.drop(columns=['Result'])
    y = df['Result']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    smote = SMOTE(random_state=42)
    X_train_r, y_train_r = smote.fit_resample(X_train, y_train)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train_r)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y_train_r)
    return model, scaler

try:
    model, scaler = load_and_train_model()
except Exception as e:
    st.error(f"⚠️ خطأ: تأكد من وجود ملف anemia.csv في نفس المجلد. ({e})")
    st.stop()

# Header
st.markdown("""
<div class="app-header">
    <div class="icon-wrap">🩸</div>
    <h1>نظام التنبؤ بفقر الدم</h1>
    <p>أدخل نتائج تحليل الدم الكاملة للحصول على تقييم فوري<br>مبني على خوارزميات التعلم الآلي</p>
</div>
""", unsafe_allow_html=True)

with st.form("anemia_form"):

    # Card 1
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="field-label"><span class="field-name">Gender</span><span class="field-name-ar">الجنس</span></div>', unsafe_allow_html=True)
    gender = st.selectbox(
        "gender_select",
        options=[("اختر الجنس...", -1), ("ذكر", 1), ("أنثى", 0)],
        format_func=lambda x: x[0],
        label_visibility="collapsed"
    )[1]
    st.markdown('</div>', unsafe_allow_html=True)

    # Card 2
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.markdown('<div class="field-label"><span class="unit-badge">g/dL</span><span class="field-name">Hemoglobin</span><span class="field-name-ar">الهيموجلوبين</span></div>', unsafe_allow_html=True)
    hemoglobin = st.number_input("hgb", min_value=0.0, max_value=25.0, value=None, step=0.1, placeholder="مثال: 13.5", label_visibility="collapsed")
    st.markdown('<div class="normal-range">الطبيعي: ذكر 13.5–17.5 · أنثى 12.0–15.5</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown('<div class="field-label"><span class="unit-badge">fL</span><span class="field-name-ar">MCV</span></div>', unsafe_allow_html=True)
        mcv = st.number_input("mcv", min_value=0.0, max_value=150.0, value=None, step=0.1, placeholder="مثال: 85", label_visibility="collapsed")
        st.markdown('<div class="normal-range">طبيعي: 80–100</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="field-label"><span class="unit-badge">pg</span><span class="field-name-ar">MCH</span></div>', unsafe_allow_html=True)
        mch = st.number_input("mch", min_value=0.0, max_value=50.0, value=None, step=0.1, placeholder="مثال: 28", label_visibility="collapsed")
        st.markdown('<div class="normal-range">طبيعي: 27–33</div>', unsafe_allow_html=True)

    st.markdown('<div class="field-label"><span class="unit-badge">g/dL</span><span class="field-name">MCHC</span><span class="field-name-ar">تركيز الهيموجلوبين</span></div>', unsafe_allow_html=True)
    mchc = st.number_input("mchc", min_value=0.0, max_value=50.0, value=None, step=0.1, placeholder="مثال: 33", label_visibility="collapsed")
    st.markdown('<div class="normal-range">طبيعي: 32–36</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    submitted = st.form_submit_button("🧬  تحليل النتائج")
    st.markdown('<div class="disclaimer">⚠️ هذه الأداة للأغراض التعليمية والبحثية فقط ولا تغني عن تشخيص الطبيب المتخصص</div>', unsafe_allow_html=True)

# النتيجة
result_placeholder = st.empty()

if submitted:
    if gender == -1 or hemoglobin is None or mcv is None or mch is None or mchc is None:
        st.warning("⚠️ يرجى ملء جميع الحقول قبل المتابعة")
    else:
        user_data = np.array([[gender, hemoglobin, mch, mchc, mcv]])
        user_data_scaled = scaler.transform(user_data)
        prediction = model.predict(user_data_scaled)[0]
        proba = model.predict_proba(user_data_scaled)[0]

        if prediction == 1:
            conf = int(proba[1] * 100)
            result_placeholder.markdown(f"""
            <div class="result-anemic">
                <div class="result-icon">🔴</div>
                <div class="result-title" style="color:#C0392B">مصاب بفقر الدم</div>
                <div class="result-conf">نسبة الثقة: {conf}%</div>
                <div class="conf-bar-bg"><div class="conf-bar-red" style="width:{conf}%"></div></div>
                <div class="tips-box">
                    <strong>📋 توصيات طبية:</strong>
                    <ul>
                        <li>راجع طبيباً مختصاً لعمل تحليل مخزون الحديد (Ferritin)</li>
                        <li>تناول الأطعمة الغنية بالحديد: لحوم حمراء وسبانخ</li>
                        <li>تناول فيتامين C لتحسين امتصاص الحديد</li>
                        <li>تجنب شرب الشاي والقهوة بعد الوجبات مباشرة</li>
                    </ul>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            conf = int(proba[0] * 100)
            result_placeholder.markdown(f"""
            <div class="result-normal">
                <div class="result-icon">🟢</div>
                <div class="result-title" style="color:#1E8449">غير مصاب بفقر الدم</div>
                <div class="result-conf">نسبة الثقة: {conf}%</div>
                <div class="conf-bar-bg"><div class="conf-bar-green" style="width:{conf}%"></div></div>
                <div class="tips-box">
                    <strong>✅ توصيات عامة:</strong>
                    <ul>
                        <li>قيم الدم ضمن المعدلات الطبيعية</li>
                        <li>استمر في الحفاظ على تغذية متوازنة وصحية</li>
                        <li>أجرِ فحوصات دورية كل 6 أشهر</li>
                    </ul>
                </div>
            </div>""", unsafe_allow_html=True)

        # تمرير تلقائي للنتيجة
        st.markdown("""
        <script>
            window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'});
        </script>
        """, unsafe_allow_html=True)
