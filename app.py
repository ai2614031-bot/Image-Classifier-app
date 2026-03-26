import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load model
model = tf.keras.models.load_model("my_model.keras")

classes = ['airplane','car','cat','dog','flower','fruit','motorbike','person']

st.title("🌿 Natural Image Classifier")

uploaded_file = st.file_uploader("Upload an image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((128,128))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_name = classes[np.argmax(prediction)]

    st.success(f"Prediction: {class_name}")
