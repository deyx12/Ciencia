import joblib
import pandas as pd

class DiabetesPredictor:

    def __init__(self):
        self.modelo = joblib.load("models/modelo_diabetes.joblib")

        # Columnas EXACTAMENTE como aparecen en feature_names_in_
        self.columnas_modelo = [
            "family_history_diabetes",
            "hba1c",
            "diabetes_risk_score",
            "Female",
            "Male",
            "Other",
            "Graduate",
            "Highschool",
            "No formal",
            "Postgraduate",
            "High",
            "Low",
            "Middle"
        ]

    def _preprocesar(self, df):

        # Renombrar entradas del usuario para coincidir con el modelo
        df = df.rename(columns={
            "family_historydiabetes": "family_history_diabetes",
            "diabetes_riskscore": "diabetes_risk_score"
        })

        # -------------------------------
        # DUMMIES: gender
        # -------------------------------
        gender = pd.get_dummies(df["gender"])
        gender = gender.reindex(columns=["Female", "Male", "Other"], fill_value=0)

        # -------------------------------
        # DUMMIES: education_level
        # -------------------------------
        edu = pd.get_dummies(df["education_level"])
        edu = edu.reindex(
            columns=["Graduate", "Highschool", "No formal", "Postgraduate"],
            fill_value=0
        )

        # -------------------------------
        # DUMMIES: income_level
        # -------------------------------
        df["income_level"] = df["income_level"].replace({
            "Lower-Middle": "Middle",
            "Upper-Middle": "Middle"
        })

        income = pd.get_dummies(df["income_level"])
        income = income.reindex(columns=["High", "Low", "Middle"], fill_value=0)

        # -------------------------------
        # Variables numéricas
        # -------------------------------
        numeros = df[["family_history_diabetes", "hba1c", "diabetes_risk_score"]]

        # -------------------------------
        # CONCATENAR TODO
        # -------------------------------
        df_final = pd.concat([numeros, gender, edu, income], axis=1)

        # Asegurar EXACTAMENTE el orden
        df_final = df_final.reindex(columns=self.columnas_modelo, fill_value=0)

        return df_final


    def predecir(self, datos_usuario):

        df = pd.DataFrame([datos_usuario])
        df_pre = self._preprocesar(df)

        prob = self.modelo.predict_proba(df_pre)[0][1]
        pred = self.modelo.predict(df_pre)[0]

        resultado = "No tiene diabetes" if pred == 0 else "Tiene diabetes"
        return resultado, prob
