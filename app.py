import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -------------------------------------------------
# Page Configuration (MUST BE FIRST)
# -------------------------------------------------
st.set_page_config(
    page_title="Lumbar Spine Disease Detection",
    layout="centered",
    page_icon="🦴"
)

# Custom CSS for beautiful colorful styling
st.markdown("""
<style>
    .main {
        background: linear-gradient(rgba(15, 12, 41, 0.85), rgba(15, 12, 41, 0.85)), 
                    url("https://images.unsplash.com/photo-1559757175-0eb30cd8c063?q=80&w=1920&auto=format&fit=crop");
        background-size: cover;
        background-attachment: fixed;
        color: white;
    }
    .stApp {
        background: transparent;
    }
    .stButton>button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        padding: 12px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
        background: linear-gradient(45deg, #4ECDC4, #FF6B6B);
    }
    .stTextInput>div>div>input {
        border-radius: 10px;
        border: 2px solid #FFD93D;
        padding: 10px;
        background-color: rgba(255, 255, 255, 0.9);
        color: #333;
    }
    .stNumberInput>div>div>input {
        border-radius: 10px;
        border: 2px solid #FFD93D;
        padding: 10px;
        background-color: rgba(255, 255, 255, 0.9);
        color: #333;
    }
    .stSelectbox>div>div>select {
        border-radius: 10px;
        border: 2px solid #FFD93D;
        padding: 10px;
        background-color: rgba(255, 255, 255, 0.9);
        color: #333;
    }
    .stFileUploader>div>div>div>button {
        background: linear-gradient(45deg, #A8E6CF, #FFD3A5);
        color: #333;
        border-radius: 10px;
        border: 2px solid #FFD93D;
    }
    .stImage {
        border-radius: 15px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.3);
        border: 3px solid #FFD93D;
    }
    h1, h2, h3 {
        color: #FFD93D;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    .stMarkdown p {
        color: #E8F5E8;
        font-size: 18px;
    }
    .stSuccess {
        background-color: rgba(76, 175, 80, 0.8);
        color: white;
        border-radius: 10px;
        padding: 10px;
    }
    .stError {
        background-color: rgba(244, 67, 54, 0.8);
        color: white;
        border-radius: 10px;
        padding: 10px;
    }
    .css-1d391kg {  /* Sidebar */
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    .css-1lcbmhc {  /* Main content */
        background: transparent;
    }
</style>
""", unsafe_allow_html=True)

st.title("🦴 Lumbar Spine Disease Detection System")
st.markdown(
    "<p style='font-size:18px; color:#666;'>Enter patient details and upload a lumbar spine X-ray image for analysis.</p>",
    unsafe_allow_html=True
)

# -------------------------------------------------
# Load Trained CNN Model
# -------------------------------------------------
@st.cache_resource
def load_cnn_model():
    model = load_model("final_lumbar_spine_cnn_model.h5")
    return model

model = load_cnn_model()

# Class names
CLASS_NAMES = ["Normal", "Scoliosis", "Spondylolisthesis"]

# -------------------------------------------------
# Image Preprocessing
# -------------------------------------------------
IMG_SIZE = 224

def preprocess_image(image):
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -------------------------------------------------
# Patient Information
# -------------------------------------------------
st.subheader("👤 Patient Information")

col1, col2 = st.columns(2)

with col1:
    patient_name = st.text_input("Patient Name")
    age = st.number_input("Age", min_value=1, max_value=120, step=1)

with col2:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])

# -------------------------------------------------
# Upload X-ray Image
# -------------------------------------------------
st.subheader("📤 Upload Lumbar Spine X-ray")

uploaded_file = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------------------------
# Analyze Button
# -------------------------------------------------
if st.button("🔍 Analyze"):

    if uploaded_file is None or patient_name.strip() == "":
        st.error("Please enter patient details and upload an X-ray image.")
    else:
        # Read image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        st.image(image, caption="Uploaded X-ray Image", width=650)

        # Preprocess
        processed_img = preprocess_image(image)

        # Prediction
        preds = model.predict(processed_img)
        pred_class = np.argmax(preds)
        disease = CLASS_NAMES[pred_class]

        # -------------------------------------------------
        # Diagnostic Report
        # -------------------------------------------------
        st.subheader("📄 Diagnostic Report")

        st.markdown(f"""
        **Patient Name:** {patient_name}  
        **Age:** {age}  
        **Gender:** {gender}  

        **Predicted Lumbar Spine Condition:**  
        🩺 **{disease}**
        """)

        # -------------------------------------------------
        # Precautions (ONLY 2, SIMPLE)
        # -------------------------------------------------
        st.subheader("⚠️ Precautions")

        precautions = {
            "Normal": [
                "Maintain correct posture while sitting and standing",
                "Avoid sitting continuously for long hours"
            ],

            "Scoliosis": [
                "Maintain correct posture during daily activities",
                "Avoid carrying heavy or uneven loads"
            ],

            "Spondylolisthesis": [
                "Avoid heavy lifting and sudden bending movements",
                "Maintain proper posture while sitting and walking"
            ]
        }

        for p in precautions[disease]:
            st.write(f"• {p}")

        st.success("✅ Analysis completed successfully")

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("---")
st.caption(
    "Hybrid Deep Learning Model | ResNet50 + XGBoost | Academic Project | Not for Clinical Diagnosis"
)
