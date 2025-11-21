import pandas as pd

class Preprocesador:
    """Simplifica los pasos de limpieza y transformación."""

    def preparar_datos(self, datos):
        
        print("Realiza procesamiento de los datos")

        # Copia del DataFrame
        df = datos.copy()

        # ---------------------------------------------------------
        # ELIMINACIÓN DE COLUMNAS (las que diste en tu primer código)
        # ---------------------------------------------------------
        df = df.drop([
            "age","ethnicity","employment_status","smoking_status",
            "alcohol_consumption_per_week","physical_activity_minutes_per_week",
            "diet_score","sleep_hours_per_day","screen_time_hours_per_day",
            "hypertension_history","cardiovascular_history","bmi",
            "waist_to_hip_ratio","systolic_bp","diastolic_bp","heart_rate",
            "cholesterol_total","hdl_cholesterol","ldl_cholesterol",
            "triglycerides","glucose_fasting","glucose_postprandial",
            "insulin_level","diabetes_stage"
        ], axis=1, errors='ignore')

        # ---------------------------------------------------------
        # DUMMY: gender
        # ---------------------------------------------------------
        gender = pd.get_dummies(df['gender'])
        gender['Male'] = gender.get('Male', 0).astype(int)
        gender['Female'] = gender.get('Female', 0).astype(int)
        gender['Other'] = gender.get('Other', 0).astype(int)

        df = pd.concat([df, gender], axis=1)

        # ---------------------------------------------------------
        # DUMMY: education_level
        # ---------------------------------------------------------
        education_level = pd.get_dummies(df['education_level'])
        # usan get(...) por si falta alguna categoría en el dataset
        education_level['Highschool'] = education_level.get('Highschool', 0).astype(int)
        education_level['Graduate'] = education_level.get('Graduate', 0).astype(int)
        education_level['Postgraduate'] = education_level.get('Postgraduate', 0).astype(int)
        education_level['No formal'] = education_level.get('No formal', 0).astype(int)

        df = pd.concat([df, education_level], axis=1)

        # ---------------------------------------------------------
        # Reemplazo de categorías en income_level
        # ---------------------------------------------------------
        df['income_level'] = df['income_level'].replace({
            'Lower-Middle': 'Middle',
            'Upper-Middle': 'Middle'
        })

        # ---------------------------------------------------------
        # DUMMY: income_level
        # ---------------------------------------------------------
        income_level = pd.get_dummies(df['income_level'])
        income_level['Low'] = income_level.get('Low', 0).astype(int)
        income_level['Middle'] = income_level.get('Middle', 0).astype(int)
        income_level['High'] = income_level.get('High', 0).astype(int)

        df = pd.concat([df, income_level], axis=1)

        # ---------------------------------------------------------
        # Eliminar las columnas alfanuméricas originales porque
        # para regresión logística solo necesitamos variables numéricas
        # ---------------------------------------------------------
        df = df.drop(['gender', 'income_level', 'education_level'], axis=1, errors='ignore')

        # ---------------------------------------------------------
        # Preparar X e y para regresión logística
        # ---------------------------------------------------------
        y = df['diagnosed_diabetes']
        X = df.drop('diagnosed_diabetes', axis=1)

        return X, y
