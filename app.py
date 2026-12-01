
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="MediSphere AI | Skin Analysis",
    page_icon="🩺",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #f1f5f9;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #142b46, #123c50);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #24516a;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 36px;
    margin-bottom: 5px;
}

.hero p {
    color: #b9d5e4;
    font-size: 16px;
}

.panel {
    background: #142033;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #263b55;
    margin-bottom: 18px;
}

.result {
    background: #123b37;
    border: 1px solid #247a69;
    padding: 22px;
    border-radius: 16px;
    text-align: center;
}

.warning {
    background: #382c19;
    border: 1px solid #80612b;
    color: #ffe2a8;
    padding: 15px;
    border-radius: 12px;
}

.small {
    color: #9fb2c8;
    font-size: 13px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_skin_model():
    return tf.keras.models.load_model(
        "models/skin_cancer_model.keras",
        compile=False
    )


# ---------------- PREDICTION ----------------

def predict_image(img, model):

    img = img.resize((160, 160))
    img_array = np.array(img).astype("float32")

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array, verbose=0)[0][0]

    malignant_score = float(prediction) * 100
    benign_score = (1 - float(prediction)) * 100

    if prediction >= 0.5:
        result = "Malignant"
    else:
        result = "Benign"

    return result, benign_score, malignant_score


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🩺 MediSphere AI</h1>
    <p>Intelligent Healthcare | AI-Powered Skin Image Analysis</p>
    <p>Deep Learning • MobileNetV2 • Binary Image Classification</p>
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL INFORMATION ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Architecture", "MobileNetV2")

with col2:
    st.metric("Test Accuracy", "84.12%")

with col3:
    st.metric("Classification Classes", "2")


st.markdown("---")

# ---------------- MAIN LAYOUT ----------------

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown("### 📤 Upload Skin Image")

    st.markdown(
        '<div class="small">Supported formats: JPG, JPEG, PNG</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a skin image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        img = Image.open(uploaded_file).convert("RGB")

        st.image(
            img,
            caption="Uploaded Skin Image",
            use_container_width=True
        )

with right:

    st.markdown("### 🔬 AI Analysis")

    if uploaded_file is None:

        st.markdown("""
        <div class="panel">
            <h3>Ready for Analysis</h3>
            <p class="small">
            Upload a skin image to start the AI classification process.
            </p>
            <br>
            <p>🔹 Image preprocessing</p>
            <p>🔹 MobileNetV2 feature extraction</p>
            <p>🔹 Binary classification</p>
            <p>🔹 Result visualization</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(
            '<div class="panel"><b>Image uploaded successfully.</b>'
            '<p class="small">Ready to run the trained model.</p></div>',
            unsafe_allow_html=True
        )

        if st.button(
            "🔍 Analyze Image",
            use_container_width=True,
            type="primary"
        ):

            try:

                with st.spinner("AI model is analyzing the image..."):

                    model = load_skin_model()

                    result, benign, malignant = predict_image(
                        img,
                        model
                    )

                st.session_state["prediction_result"] = (
                    result, benign, malignant
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ---------------- DISPLAY RESULTS ----------------

if "prediction_result" in st.session_state:

    result, benign, malignant = st.session_state["prediction_result"]

    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    if result == "Benign":

        st.markdown("""
        <div class="result">
            <h2>🟢 Benign</h2>
            <p>Model classified this image as Benign.</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result">
            <h2>🔴 Malignant</h2>
            <p>Model classified this image as Malignant.</p>
        </div>
        """, unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.metric("Benign Model Score", f"{benign:.2f}%")
        st.progress(int(round(benign)))

    with b:
        st.metric("Malignant Model Score", f"{malignant:.2f}%")
        st.progress(int(round(malignant)))

    st.markdown("""
    <div class="warning">
        ⚠️ <b>Medical Disclaimer:</b>
        This is an academic research prototype, not a medical
        diagnostic system. Results are not clinically validated.
        Consult a qualified dermatologist for medical assessment.
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#8da2b8; padding:15px;">
    <b>MediSphere AI</b><br>
    AI-Powered Healthcare Research Project<br>
    <span class="small">
    Skin Image Classification using Deep Learning
    </span>
</div>
""", unsafe_allow_html=True)
