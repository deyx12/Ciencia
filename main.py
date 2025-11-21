from src.data_loader import DataLoader
from src.train_model import DiabetesModel

def main():
    print("Entrenando modelo de Diabetes...\n")

    loader = DataLoader("data/raw/diabetes_dataset.csv")
    df = loader.cargar_datos()

    modelo = DiabetesModel()
    metricas_modelo = modelo.entrenar(df)

    print("\n✅ Entrenamiento completado con éxito.")
    print(f"Métricas del modelo: ", metricas_modelo)
    print("Modelo guardado en la carpeta 'models/'")

if __name__ == "__main__":
    main()
