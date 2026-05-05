
import streamlit as st
import joblib
import numpy as np

# Título de la aplicación
st.title('Predicción de Especies de Flores Iris')
st.write('Introduce las características de la flor para predecir su especie.')

# Cargar el modelo y el label encoder
@st.cache_resource
def load_model():
    model = joblib.load('mlp_model.joblib')
    return model

@st.cache_resource
def load_label_encoder():
    label_encoder = joblib.load('label_encoder.joblib')
    return label_encoder

model = load_model()
label_encoder = load_label_encoder()

# Crear campos de entrada para las características de la flor
sepal_length = st.number_input('Largo del Sépalo (cm)', min_value=0.0, max_value=10.0, value=5.1, step=0.1)
sepal_width = st.number_input('Ancho del Sépalo (cm)', min_value=0.0, max_value=10.0, value=3.5, step=0.1)
petal_length = st.number_input('Largo del Pétalo (cm)', min_value=0.0, max_value=10.0, value=1.4, step=0.1)
petal_width = st.number_input('Ancho del Pétalo (cm)', min_value=0.0, max_value=10.0, value=0.2, step=0.1)

# Botón para hacer la predicción
if st.button('Predecir Especie'):
    # Crear un array numpy con las características de entrada
    flower_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Realizar la predicción
    prediction = model.predict(flower_features)

    # Decodificar la predicción (si el modelo devuelve etiquetas numéricas)
    # Si el modelo ya devuelve strings, esta parte puede ser omitida o adaptada.
    try:
        # Asumiendo que el modelo puede devolver una etiqueta numérica que necesita ser decodificada
        if isinstance(prediction[0], (int, np.integer)):
            decoded_prediction = label_encoder.inverse_transform(prediction)
            st.success(f'La especie de la flor predicha es: {decoded_prediction[0]}')
        else: # El modelo ya devolvió un string
            st.success(f'La especie de la flor predicha es: {prediction[0]}')
    except Exception as e:
        st.error(f'Error al decodificar la predicción: {e}')
        st.success(f'Predicción directa del modelo: {prediction[0]}')
