import streamlit as st
import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from faceid import preprocess

# --- Custom layer ---
import tensorflow as tf
from tensorflow.keras.layers import Layer

class L1Dist(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, input_embedding, validation_embedding):
        input_embedding = tf.convert_to_tensor(input_embedding, dtype=tf.float32)
        validation_embedding = tf.convert_to_tensor(validation_embedding, dtype=tf.float32)
        return tf.math.abs(input_embedding - validation_embedding)

# --- Load model ---
@st.cache_resource
def load_siamese_model():
    model = load_model('siamesemodel.h5',
                       custom_objects={'L1Dist': L1Dist,
                                       'BinaryCrossentropy': tf.losses.BinaryCrossentropy})
    return model

model = load_siamese_model()

# --- App UI ---
st.title("Face Verification App")

# Upload input image
uploaded_file = st.file_uploader("Upload your image", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    input_image_path = os.path.join("application_data/input_image", "input_image.jpg")
    with open(input_image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.image(input_image_path, caption="Input Image", use_column_width=True)

    # Verification button
    if st.button("Verify"):
        # Load input image
        input_img = preprocess(input_image_path)

        results = []
        verification_images = os.listdir("application_data/verification_images")
        for img_name in verification_images:
            val_path = os.path.join("application_data/verification_images", img_name)
            val_img = preprocess(val_path)
            # Predict
            result = model.predict([np.expand_dims(input_img, axis=0),
                                    np.expand_dims(val_img, axis=0)])
            results.append(result)

        # Thresholds
        detection_threshold = 0.9
        verification_threshold = 0.7

        detection = np.sum(np.array(results) > detection_threshold)
        verification = detection / len(verification_images)
        verified = verification > verification_threshold

        if verified:
            st.success(f"✅ Verified! Match confidence: {verification*100:.2f}%")
        else:
            st.error(f"❌ Not Verified! Match confidence: {verification*100:.2f}%")

        # Show comparison images
        st.write("Verification images:")
        for img_name in verification_images:
            st.image(os.path.join("application_data/verification_images", img_name), width=150)
