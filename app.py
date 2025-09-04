import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# --- Configuration ---
st.set_page_config(
    page_title="Potato Leaf Disease Detection",
    page_icon="🥔",
    layout="centered",
    initial_sidebar_state="auto",
)

# --- Helper Functions ---
@st.cache_resource
def load_model():
    """
    Loads the trained model from the 'models' directory.
    It will look for the latest model, whether it's a .keras file or a directory.
    """
    MODELS_DIR = "./models"
    try:
        # Get all items in the models directory
        if not os.path.exists(MODELS_DIR) or not os.listdir(MODELS_DIR):
            st.error(f"The '{MODELS_DIR}' directory is empty or does not exist. Please run train_model.py first.")
            return None

        model_items = os.listdir(MODELS_DIR)
        
        # Find the latest model version number (works for '1' and '1.keras')
        latest_version = -1
        latest_model_name = ""
        for item in model_items:
            try:
                # Extract the base number from the name (e.g., '1' from '1.keras')
                version_str = os.path.splitext(item)[0] # Removes extension
                if version_str.isdigit():
                    version = int(version_str)
                    if version > latest_version:
                        latest_version = version
                        latest_model_name = item
            except (ValueError, IndexError):
                # Skip items that don't conform to the expected naming convention
                continue

        if not latest_model_name:
            st.error(f"Could not find a valid model file (like '1.keras') or directory in '{MODELS_DIR}'.")
            return None

        # Construct the full path and load the model
        model_path = os.path.join(MODELS_DIR, latest_model_name)
        st.info(f"Loading model: {model_path}")
        model = tf.keras.models.load_model(model_path)
        return model

    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        return None


# Class names should match the folder names used during training
CLASS_NAMES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

# --- Main Application ---
model = load_model()

st.title("Potato Leaf Disease Detection 🥔")
st.write("Upload an image of a potato leaf to classify if it has Early Blight, Late Blight, or is Healthy.")

# File uploader widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    
    with st.spinner('Classifying...'):
        # --- Prediction Logic ---
        # 1. Preprocess the image to match model's input expectations
        image_resized = image.resize((256, 256))
        img_array = np.array(image_resized)
        
        # 2. Add a batch dimension
        img_batch = np.expand_dims(img_array, 0)

        # 3. Make prediction
        predictions = model.predict(img_batch)
        predicted_class_index = np.argmax(predictions[0])
        predicted_class_name = CLASS_NAMES[predicted_class_index]
        confidence = np.max(predictions[0])

    # 4. Display the result
    st.success(f"**Prediction:** {predicted_class_name.replace('___', ' ')}")
    st.info(f"**Confidence:** {confidence:.2%}")

# --- Sidebar Information ---
st.sidebar.header("About")
st.sidebar.info(
    "This web app uses a Convolutional Neural Network (CNN) "
    "to classify potato leaf diseases. "
    "The model was trained on the PlantVillage dataset using TensorFlow & Keras."
)
st.sidebar.info("Upload an image and the model will predict the leaf's condition.")


