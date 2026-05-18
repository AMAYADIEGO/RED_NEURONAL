import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.title("🍎 Clasificador de Frutas Inteligente")

MODEL_PATH = 'models/modelo_frutas_360.h5'
TRAIN_DIR = 'data/Training'

# Diccionario para traducir la fruta base al español
DICCIONARIO_TRADUCCION = {
    "Apple": "Manzana",
    "Banana": "Plátano",
    "Cherry": "Cereza",
    "Grape": "Uva",
    "Peach": "Durazno",
    "Pear": "Pera",
    "Pepper": "Pimiento",
    "Plum": "Ciruela",
    "Potato": "Papa",
    "Tomato": "Tomate",
    "Strawberry": "Fresa",
    "Orange": "Naranja",
    "Lemon": "Limón",
    "Mango": "Mango",
    "Kiwi": "Kiwi",
    "Pineapple": "Piña",
    "Watermelon": "Sandía"
}

def traducir_nombre(nombre_ingles):
    # Buscamos si la palabra de la fruta está en nuestro diccionario
    for palabra_en, palabra_es in DICCIONARIO_TRADUCCION.items():
        if palabra_en.lower() in nombre_ingles.lower():
            # Devolvemos únicamente el nombre de la fruta en español sin la variedad técnica de la carpeta
            return palabra_es
    # Si es una fruta rara fuera del diccionario, limpia el texto base
    return nombre_ingles.split()[0] if " " in nombre_ingles else nombre_ingles

if not os.path.exists(MODEL_PATH):
    st.warning("⚠️ Primero debes ejecutar 'src/train.py' en tu terminal.")
else:
    model = tf.keras.models.load_model(MODEL_PATH)
    
    if os.path.exists(TRAIN_DIR):
        clases_frutas = sorted(os.listdir(TRAIN_DIR))
    else:
        clases_frutas = []

    uploaded_file = st.file_uploader("Sube una foto de una fruta...", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Imagen cargada", width=250)
        
        # Preprocesar para la red
        img_resized = img.resize((100, 100))
        img_array = tf.keras.utils.img_to_array(img_resized)
        img_array = tf.expand_dims(img_array, 0) 
        
        st.write("Analizando la fruta...")
        predictions = model.predict(img_array)
        clase_id = np.argmax(predictions[0])
        
        if clases_frutas:
            nombre_original = clases_frutas[clase_id]
            nombre_espanol = traducir_nombre(nombre_original)
            st.success(f"🎉 ¡Detectado! Fruta: **{nombre_espanol}**")
        else:
            st.success("🎉 ¡Fruta procesada con éxito!")