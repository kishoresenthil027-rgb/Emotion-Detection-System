
import streamlit as st
import numpy as np
from PIL import Image
from deepface import DeepFace

st.set_page_config(page_title="Emotion Detection System")

st.title("😊 Emotion Detection System")
st.subheader("AI-Based Facial Expression Recognition")

uploaded_file = st.file_uploader(
    "Upload your face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=400)

    if st.button("Detect Emotion"):
        with st.spinner("Detecting facial expression..."):
            try:
                result = DeepFace.analyze(
                    np.array(image),
                    actions=["emotion"],
                    enforce_detection=True
                )

                if isinstance(result, list):
                    result = result[0]

                emotion = result["dominant_emotion"]

                st.success(f"Detected Expression: {emotion.title()}")
                st.subheader("Emotion Confidence Scores")
                st.bar_chart(result["emotion"])

            except Exception:
                st.error("Face not detected. Try another image.")

