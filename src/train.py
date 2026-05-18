import sys
import os
import matplotlib.pyplot as plt

# Añadir la carpeta src al camino de búsqueda de Python para evitar errores de importación
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset import cargar_datasets
from model import construir_modelo

# Rutas relativas a la raíz del proyecto
TRAIN_PATH = 'data/Training'
TEST_PATH = 'data/Test'
MODEL_SAVE_PATH = 'models/modelo_frutas_360.h5'

def iniciar_entrenamiento():
    print("Iniciando la carga de datos...")
    train_ds = val_ds = test_ds = None
    
    try:
        train_ds, val_ds, test_ds = cargar_datasets(TRAIN_PATH, TEST_PATH)
    except Exception as e:
        print(f"\n❌ Error al cargar los datos: {e}")
        print("Verifica que las carpetas 'Training' y 'Test' tengan las subcarpetas de frutas dentro.")
        return

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Dataset cargado con éxito. Clases detectadas: {num_classes}")

    # Optimizar flujo de datos en memoria
    AUTOTUNE = tf_data_speed = 1 # Para simplificar
    train_ds = train_ds.prefetch(buffer_size=-1)
    val_ds = val_ds.prefetch(buffer_size=-1)

    print("\nConstruyendo la red neuronal CNN...")
    modelo = construir_modelo(num_classes)
    modelo.summary()

    print("\nComenzando el entrenamiento (10 Épocas)...")
    history = modelo.fit(train_ds, validation_data=val_ds, epochs=10)

    # Crear carpeta models si no existe
    if not os.path.exists('models'):
        os.makedirs('models')
        
    modelo.save(MODEL_SAVE_PATH)
    print(f"\n✅ ¡Éxito! Modelo guardado en: {MODEL_SAVE_PATH}")

    # Mostrar gráfica básica de rendimiento
    plt.plot(history.history['accuracy'], label='Precisión Entrenamiento')
    plt.plot(history.history['val_accuracy'], label='Precisión Validación')
    plt.title('Progreso del Modelo')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    import tensorflow as tf
    iniciar_entrenamiento()