import streamlit as st
import pandas as pd

import sys
import os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from src.predict import DiabetesPredictor  # Asegúrate que la ruta sea correcta

st.set_page_config(page_title="Nutri-Life – Diagnóstico de Diabetes", layout="centered")

st.title("🩺 Diagnóstico de Diabetes – Nutri-Life")
st.write("Complete el formulario para obtener una predicción basada en su información de salud.")

# -----------------------------------------------------------
# FORMULARIO
# -----------------------------------------------------------
with st.form("formulario_diabetes"):

    st.header("Información Personal")

    # --------------------------
    # Opciones en español → valores en inglés
    # --------------------------
    genero_opciones = {
        "Hombre": "Male",
        "Mujer": "Female",
        "Otro": "Other"
    }

    education_opciones = {
        "Primaria": "Primary",          # (El modelo NO usa esta — no pasa nada)
        "Secundaria": "Highschool",
        "Universitario": "Graduate",
        "Postgrado": "Postgraduate",
        "Sin educación formal": "No formal"
    }

    income_opciones = {
        "Bajo": "Low",
        "Medio": "Middle",
        "Alto": "High"
    }

    family_history_opc = {
        "Sí": "Yes",
        "No": "No"
    }

    genero = st.selectbox("Género", list(genero_opciones.keys()))
    education_level = st.selectbox("Nivel de educación", list(education_opciones.keys()))
    income_level = st.selectbox("Nivel de ingresos", list(income_opciones.keys()))

    st.header("Indicadores de Salud")

    hba1c = st.slider("HbA1c (%)", 3.5, 15.0, 5.5)
    diabetes_riskscore = st.slider("Puntaje de riesgo de diabetes (0–100)", 0, 100, 20)
    family_history = st.selectbox("Antecedentes familiares de diabetes", list(family_history_opc.keys()))

    submit = st.form_submit_button("🔍 Predecir")

# -----------------------------------------------------------
# PROCESAR PREDICCIÓN
# -----------------------------------------------------------
if submit:

    # -------------------------------------------------------
    # 🔥 JSON corregido para coincidir con el modelo
    # -------------------------------------------------------
    datos_usuario = {
        "gender": genero_opciones[genero],
        "education_level": education_opciones[education_level],
        "income_level": income_opciones[income_level],
        "hba1c": hba1c,
        "diabetes_risk_score": diabetes_riskscore,  # ← nombre correcto
        "family_history_diabetes": 1 if family_history_opc[family_history] == "Yes" else 0
    }

    # Cargar modelo predictor
    predictor = DiabetesPredictor()

    # Realizar predicción
    resultado, prob = predictor.predecir(datos_usuario)

    st.subheader("Resultado del Modelo")
    st.write(f"**Diagnóstico:** {resultado}")
    st.write(f"**Probabilidad estimada:** {prob:.2%}")
