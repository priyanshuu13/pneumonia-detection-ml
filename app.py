
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import time

# -----------------------------------------------------------
# 🎯 Page Configuration
# -----------------------------------------------------------
st.set_page_config(
    page_title="Pneumonia Detection using DenseNet121",
    page_icon="🩺",
    layout="centered",
)

# -----------------------------------------------------------
# 🧠 Load Trained Model
# -----------------------------------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("pneumonia_densenet121_final.keras")
    return model

model = load_model()

# -----------------------------------------------------------
# 🏥 UI Header
# -----------------------------------------------------------
st.markdown(
    """
    <div style='text-align: center;'>
        <h1 style='color: #1E88E5;'>Pneumonia Detection using DenseNet121</h1>
        <h4 style='color: gray;'>Upload a chest X-ray image to check for Pneumonia</h4>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------
# 📤 File Uploader
# -----------------------------------------------------------
uploaded = st.file_uploader("📎 Upload Chest X-ray Image", type=["jpg", "jpeg", "png"])

# -----------------------------------------------------------
# 🔍 Prediction Section
# -----------------------------------------------------------
if uploaded is not None:
    # Display uploaded image
    st.image(uploaded, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = image.load_img(uploaded, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Loading spinner
    with st.spinner("🔍 Analyzing X-ray... Please wait..."):
        time.sleep(1.5)  # short delay for smooth UX
        pred = model.predict(img_array, verbose=0)[0][0]
        confidence = pred * 100 if pred > 0.5 else (1 - pred) * 100

    # Display results
    st.markdown("---")
    st.subheader("🩸 Prediction Results")

    if pred > 0.5:
        st.error("*Result:* Pneumonia Detected 🧬")
        st.progress(int(confidence))
        st.write(f"*Confidence:* {confidence:.2f}%")
    else:
        st.success("*Result:* Normal Lungs ✅")
        st.progress(int(confidence))
        st.write(f"*Confidence:* {confidence:.2f}%")


else:
    st.info("👆 Upload a chest X-ray image above to get started.")

# -----------------------------------------------------------
# 💡 Footer
# -----------------------------------------------------------
st.markdown(
    """
    <hr>
    <div style='text-align: center; color: gray;'>
        Developed by <b>Priyanshu Maan</b> | SRM Institute of Science and Technology
    </div>
    """,
    unsafe_allow_html=True,
)
