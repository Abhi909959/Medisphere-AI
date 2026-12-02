
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MediSphere AI | Alzheimer Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR / "models" / "alzheimer" /
    "alzheimer_model_v3.keras"
)

IMG_SIZE = 160

CLASSES = [
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented"
]

CLASS_INFO = {
    "Mild_Demented": {
        "title": "Mild Demented",
        "description": "Dataset category representing mild dementia.",
        "color": "#e9a23b"
    },
    "Moderate_Demented": {
        "title": "Moderate Demented",
        "description": "Dataset category representing moderate dementia.",
        "color": "#e46b72"
    },
    "Non_Demented": {
        "title": "Non-Demented",
        "description": "Dataset category labelled as non-demented.",
        "color": "#36c99a"
    },
    "Very_Mild_Demented": {
        "title": "Very Mild Demented",
        "description": "Dataset category representing very mild dementia.",
        "color": "#5b9cf5"
    }
}

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #081321, #101d30, #0b1727);
    color: #eaf2fa;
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
    background: linear-gradient(120deg, #142b42, #123b43);
    border: 1px solid #294b61;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 24px;
}

.eyebrow {
    color: #43d8bd;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    color: #f5f9ff;
    font-size: 34px;
    font-weight: 800;
    margin: 10px 0;
}

.hero p {
    color: #a9bfd2;
    font-size: 14px;
}

.panel {
    background: #142438;
    border: 1px solid #294158;
    padding: 22px;
    border-radius: 17px;
    margin-bottom: 18px;
}

.panel-title {
    font-size: 19px;
    font-weight: 800;
    color: #f3f8fd;
}

.panel-subtitle {
    color: #95abc0;
    font-size: 12px;
    margin-top: 5px;
}

.metric-card {
    background: #142438;
    border: 1px solid #294158;
    border-radius: 15px;
    padding: 20px;
}

.metric-label {
    color: #9bb1c5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: #f5f9ff;
    font-size: 24px;
    font-weight: 800;
    margin-top: 10px;
}

.result-card {
    background: #193347;
    border: 1px solid #2e6470;
    border-radius: 16px;
    padding: 23px;
    margin: 15px 0;
}

.result-label {
    color: #a7c6d3;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    color: #48ddbd;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.disclaimer {
    background: #30291d;
    border: 1px solid #725a30;
    color: #e8d4a5;
    border-radius: 12px;
    padding: 17px;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 25px;
}

div.stButton > button {
    background: linear-gradient(90deg, #12a995, #27c6b0);
    color: #061b23;
    font-weight: 800;
    border: none;
    border-radius: 10px;
    min-height: 45px;
}

div.stButton > button:hover {
    background: #54e0c8;
    color: #061b23;
}

.stFileUploader {
    background: #1a2d41;
    border: 1px dashed #3b6077;
    border-radius: 12px;
    padding: 12px;
}

.footer {
    text-align: center;
    color: #71899f;
    font-size: 12px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. SESSION STATE
# ==========================================

if "alz_history" not in st.session_state:
    st.session_state.alz_history = []

if "alz_result" not in st.session_state:
    st.session_state.alz_result = None

# ==========================================
# 4. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">MEDISPHERE AI | NEUROLOGY MODULE</div>
    <h1>🧠 Alzheimer's MRI Analysis</h1>
    <p>
        Deep Learning • Computer Vision • MobileNetV2
        <br>
        Experimental four-class brain MRI image classification
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 MediSphere AI")

    st.markdown("### Navigation")

    st.info("Alzheimer's MRI Detection")

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("Architecture: MobileNetV2")
    st.write("Input size: 160 × 160")
    st.write("Classes: 4")
    st.write("Model version: V3")

    st.markdown("---")

    st.caption("Academic Research Project")

# ==========================================
# 7. METRICS
# ==========================================

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL ARCHITECTURE</div>
        <div class="metric-value">MobileNetV2</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">V3 TEST ACCURACY</div>
        <div class="metric-value">59.77%</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">ANALYSES THIS SESSION</div>
        <div class="metric-value">{len(st.session_state.alz_history)}</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ==========================================
# 8. MRI UPLOAD
# ==========================================

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">📤 Upload Brain MRI</div>
        <div class="panel-subtitle">
            Select a JPG, JPEG or PNG image
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose MRI image",
        type=["jpg", "jpeg", "png"],
        key="alzheimer_upload"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Brain MRI",
                use_container_width=True
            )

            st.caption(f"Filename: {uploaded_file.name}")

        except Exception as error:
            st.error(f"Image error: {error}")
            image = None

    else:
        image = None

        st.info(
            "Upload a brain MRI image to start the analysis."
        )

    analyze_button = st.button(
        "🔍 Analyze MRI Image",
        use_container_width=True,
        disabled=image is None
    )

# ==========================================
# 9. MODEL PREDICTION
# ==========================================

if analyze_button and image is not None:

    try:

        with st.spinner("Loading model and analyzing MRI..."):

            model = load_model()

            processed_image = image.resize(
                (IMG_SIZE, IMG_SIZE)
            )

            image_array = np.array(
                processed_image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            image_array = (
                tf.keras.applications.mobilenet_v2
                .preprocess_input(image_array)
            )

            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(predictions))

            predicted_class = CLASSES[predicted_index]

            scores = {
                name: float(score)
                for name, score in zip(CLASSES, predictions)
            }

            result = {
                "filename": uploaded_file.name,
                "predicted_class": predicted_class,
                "scores": scores,
                "date": datetime.now().strftime(
                    "%d-%m-%Y %I:%M %p"
                )
            }

            st.session_state.alz_result = result

            st.session_state.alz_history.insert(
                0,
                {
                    "Image": uploaded_file.name,
                    "Predicted Category": predicted_class,
                    "Date & Time": result["date"]
                }
            )

    except Exception as error:
        st.error(f"Prediction error: {error}")

# ==========================================
# 10. PREDICTION RESULT
# ==========================================

with right:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">📊 AI Analysis Results</div>
        <div class="panel-subtitle">
            Four-class model output scores
        </div>
    </div>
    """, unsafe_allow_html=True)

    result = st.session_state.alz_result

    if result is not None:

        predicted_class = result["predicted_class"]

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">MODEL PREDICTED CATEGORY</div>
            <div class="result-value">
                {CLASS_INFO[predicted_class]["title"]}
            </div>
            <p style="color:#b5cbd9;font-size:13px;">
                {CLASS_INFO[predicted_class]["description"]}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Class Prediction Scores")

        score_data = []

        for class_name in CLASSES:

            score = result["scores"][class_name]

            score_data.append({
                "Class": CLASS_INFO[class_name]["title"],
                "Model score (%)": round(score * 100, 2)
            })

            st.write(
                f"**{CLASS_INFO[class_name]['title']}** — "
                f"{score * 100:.2f}%"
            )

            st.progress(
                float(np.clip(score, 0, 1))
            )

        chart_df = pd.DataFrame(score_data)

        st.markdown("### Score Comparison")

        st.bar_chart(
            chart_df.set_index("Class"),
            y="Model score (%)"
        )

        st.caption(
            "These are model output scores, not calibrated "
            "medical probabilities."
        )

    else:

        st.info(
            "Upload an MRI image and click Analyze MRI Image. "
            "Your model prediction will appear here."
        )

# ==========================================
# 11. CLASS EXPLANATION
# ==========================================

st.divider()

st.markdown("## 🧠 Understanding the Four Categories")

st.caption(
    "These are the four labels used by the training dataset. "
    "They are not independent clinical diagnoses."
)

class_columns = st.columns(4)

for column, class_name in zip(class_columns, CLASSES):

    info = CLASS_INFO[class_name]

    with column:

        st.markdown(
            f"""
            <div class="panel" style="min-height:190px;">
                <div style="color:{info['color']};
                    font-size:14px;font-weight:800;">
                    {info['title']}
                </div>
                <p style="color:#a9bfd0;font-size:12px;
                    line-height:1.7;margin-top:12px;">
                    {info['description']}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ==========================================
# 12. ANALYSIS HISTORY
# ==========================================

st.divider()

st.markdown("## 📋 Analysis History")

if st.session_state.alz_history:

    history_df = pd.DataFrame(
        st.session_state.alz_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Analysis History"):

        st.session_state.alz_history = []
        st.session_state.alz_result = None

        st.rerun()

else:

    st.info("No MRI analyses performed in this session.")

# ==========================================
# 13. DISCLAIMER
# ==========================================

st.markdown("""
<div class="disclaimer">
    <b>⚠️ Medical Disclaimer</b><br>
    MediSphere AI is an academic research project.
    Its predictions are experimental model outputs and
    must not be interpreted as a medical diagnosis.
    MRI images must be evaluated by qualified medical
    professionals. Do not use this application to make
    treatment or healthcare decisions.
</div>
""", unsafe_allow_html=True)

# ==========================================
# 14. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    MediSphere AI | Intelligent Healthcare Platform<br>
    Alzheimer's MRI Classification | MobileNetV2 | Deep Learning
</div>
""", unsafe_allow_html=True)
