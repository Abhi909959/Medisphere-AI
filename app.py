
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib

from PIL import Image
from datetime import datetime
from pathlib import Path
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="MediSphere AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #081321 0%, #101d30 55%, #0b1727 100%);
    color: #e8f0f8;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header, footer {
    visibility: hidden;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #263b50;
    border-radius: 20px;
    background: linear-gradient(120deg, #14283d, #102b38);
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 34px;
    font-weight: 800;
    color: #f2f8ff;
    margin: 0;
}

.hero p {
    color: #a9c1d4;
    margin-top: 8px;
    font-size: 14px;
}

.eyebrow {
    color: #38d6bd;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 9px;
}

.metric-card {
    background: #142438;
    border: 1px solid #294158;
    border-radius: 15px;
    padding: 19px;
    min-height: 112px;
}

.metric-label {
    color: #9bb1c5;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #f4f8fc;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

.panel {
    background: #142438;
    border: 1px solid #294158;
    border-radius: 18px;
    padding: 22px;
    min-height: 350px;
}

.panel-title {
    color: #f2f7fc;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 5px;
}

.panel-subtitle {
    color: #94abc0;
    font-size: 12px;
    margin-bottom: 20px;
}

.pending {
    background: #1a2d41;
    border: 1px dashed #456078;
    border-radius: 14px;
    padding: 30px 18px;
    text-align: center;
    margin-top: 18px;
}

.pending-icon {
    font-size: 42px;
    margin-bottom: 10px;
}

.pending h3 {
    color: #eaf2fa;
    font-size: 20px;
}

.pending p {
    color: #9bb1c5;
    font-size: 13px;
    line-height: 1.7;
}

.result-box {
    background: #1a2d41;
    border-radius: 14px;
    padding: 22px;
    margin-top: 15px;
    border: 1px solid #34516a;
}

.result-benign {
    border-left: 5px solid #35c99a;
}

.result-malignant {
    border-left: 5px solid #ff6b78;
}

.result-name {
    font-size: 27px;
    font-weight: 800;
    margin: 8px 0;
}

.result-note {
    color: #a9bdce;
    font-size: 13px;
}

.info-line {
    color: #a9bdce;
    font-size: 13px;
    padding: 5px 0;
}

div.stButton > button {
    background: linear-gradient(90deg, #12a995, #27c6b0);
    color: #061b23;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    min-height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    background: #54e0c8;
    color: #061b23;
    border: none;
}

.stFileUploader {
    background: #1a2d41;
    border: 1px dashed #3b6077;
    border-radius: 12px;
    padding: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #294158;
    border-radius: 12px;
    overflow: hidden;
}

.disclaimer {
    border: 1px solid #6a5530;
    background: #30291d;
    color: #e8d4a5;
    padding: 15px 18px;
    border-radius: 12px;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 25px;
}

.footer {
    text-align: center;
    color: #71899f;
    font-size: 12px;
    padding: 25px 0 5px;
}

.stProgress > div > div > div > div {
    background: #2bc8ae;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "uploaded_hashes" not in st.session_state:
    st.session_state.uploaded_hashes = set()

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model_path = Path("models/skin_cancer_model.keras")

    if not model_path.exists():
        raise FileNotFoundError(
            "Model file not found: models/skin_cancer_model.keras"
        )

    return tf.keras.models.load_model(
        str(model_path),
        compile=False
    )


try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">INTELLIGENT HEALTHCARE PLATFORM</div>
    <h1>🩺 MediSphere AI</h1>
    <p>
        AI-powered skin lesion image analysis
        &nbsp; • &nbsp; Deep Learning
        &nbsp; • &nbsp; MobileNetV2
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- METRICS ----------------

total_uploads = len(st.session_state.uploaded_hashes)
total_analyses = len(st.session_state.analysis_history)

m1, m2, m3, m4 = st.columns(4)

metrics = [
    (m1, "MODEL ARCHITECTURE", "MobileNetV2"),
    (m2, "TEST ACCURACY", "83.53%"),
    (m3, "TOTAL UNIQUE UPLOADS", str(total_uploads)),
    (m4, "ANALYSES COMPLETED", str(total_analyses))
]

for col, label, value in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


st.write("")


# ---------------- MAIN UPLOAD AREA ----------------

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">📤 Upload Skin Image</div>
        <div class="panel-subtitle">
            Upload a skin lesion image for AI classification
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    current_hash = None

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(image_bytes).hexdigest()

        if current_hash not in st.session_state.uploaded_hashes:
            st.session_state.uploaded_hashes.add(current_hash)

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption=f"Uploaded Image: {uploaded_file.name}",
            use_container_width=True
        )

        st.caption("Image preview • RGB format")

        analyze_button = st.button(
            "🔬 Analyze Image",
            use_container_width=True
        )

    else:
        st.markdown("""
        <div class="pending">
            <div class="pending-icon">🖼️</div>
            <h3>Ready for Analysis</h3>
            <p>
                Upload a skin image to begin the AI classification process.
            </p>
            <p>
                ◈ Image preprocessing<br>
                ◈ MobileNetV2 feature extraction<br>
                ◈ Binary classification<br>
                ◈ Result visualization
            </p>
        </div>
        """, unsafe_allow_html=True)

        analyze_button = False


# ---------------- PREDICTION ----------------

if uploaded_file is not None and analyze_button:

    try:
        with st.spinner("AI model is analyzing your image..."):

            image = Image.open(uploaded_file).convert("RGB")
            image = image.resize((160, 160))

            image_array = np.array(image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            image_array = preprocess_input(image_array)

            prediction = float(
                model.predict(image_array, verbose=0)[0][0]
            )

            malignant_score = prediction * 100
            benign_score = (1 - prediction) * 100

            if prediction >= 0.50:
                result = "Malignant"
            else:
                result = "Benign"

            result_data = {
                "hash": current_hash,
                "filename": uploaded_file.name,
                "result": result,
                "benign": benign_score,
                "malignant": malignant_score
            }

            st.session_state.prediction_result = result_data

            st.session_state.analysis_history.insert(0, {
                "Image": uploaded_file.name,
                "Result": result,
                "Benign Score": f"{benign_score:.2f}%",
                "Malignant Score": f"{malignant_score:.2f}%",
                "Date & Time": datetime.now().strftime("%d-%m-%Y %I:%M %p")
            })

    except Exception as e:
        st.error(f"Prediction error: {e}")


# ---------------- RESULT PANEL ----------------

with right:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">🔬 AI Analysis Result</div>
        <div class="panel-subtitle">
            Model-generated classification and confidence scores
        </div>
    """, unsafe_allow_html=True)

    result_data = st.session_state.prediction_result

    if (
        uploaded_file is not None
        and result_data is not None
        and result_data["hash"] == current_hash
    ):

        result = result_data["result"]
        benign = result_data["benign"]
        malignant = result_data["malignant"]

        if result == "Benign":
            result_class = "result-benign"
            result_icon = "🟢"
            result_description = "The model classified this image as Benign."
        else:
            result_class = "result-malignant"
            result_icon = "🔴"
            result_description = "The model classified this image as Malignant."

        st.markdown(f"""
        <div class="result-box {result_class}">
            <div style="font-size:35px;">{result_icon}</div>
            <div class="result-name">{result}</div>
            <div class="result-note">{result_description}</div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("**Benign score**")
        st.progress(benign / 100)
        st.caption(f"{benign:.2f}%")

        st.markdown("**Malignant score**")
        st.progress(malignant / 100)
        st.caption(f"{malignant:.2f}%")

        st.divider()

        st.markdown('<div class="info-line">◈ Model: MobileNetV2</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="info-line">◈ Input size: 160 × 160</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="info-line">◈ Classification threshold: 0.50</div>',
                    unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="pending">
            <div class="pending-icon">🔬</div>
            <h3>Analysis Pending</h3>
            <p>
                Your prediction will appear here after uploading
                an image and clicking the Analyze Image button.
            </p>
            <p>
                ◈ Model: MobileNetV2<br>
                ◈ Input size: 160 × 160<br>
                ◈ Output: Benign / Malignant<br>
                ◈ Classification threshold: 0.50
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------- ANALYSIS HISTORY ----------------

st.write("")
st.divider()

st.markdown("## 📋 Previous Analysis History")
st.caption("Your analysis activity during the current Streamlit session.")

if st.session_state.analysis_history:

    history_df = pd.DataFrame(st.session_state.analysis_history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("🗑️ Clear Analysis History"):
        st.session_state.analysis_history = []
        st.session_state.uploaded_hashes = set()
        st.session_state.prediction_result = None
        st.rerun()

else:
    st.info(
        "No previous analysis available. Upload and analyze an image "
        "to create your first record."
    )


# ---------------- DISCLAIMER ----------------

st.markdown("""
<div class="disclaimer">
    <b>⚠️ Medical Disclaimer</b><br>
    MediSphere AI is an academic AI research project.
    Its predictions are experimental and are not a medical diagnosis.
    Model outputs should not be used to make medical decisions.
    Please consult a qualified healthcare professional for medical advice.
</div>
""", unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    MediSphere AI • Intelligent Healthcare Platform<br>
    Deep Learning | Computer Vision | MobileNetV2
</div>
""", unsafe_allow_html=True)
