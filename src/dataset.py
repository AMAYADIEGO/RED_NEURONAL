import tensorflow as tf
from tensorflow import keras

def cargar_datasets(train_dir, test_dir, img_size=(100, 100), batch_size=32):
    # Carga datos para entrenar
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="training", seed=123,
        image_size=img_size, batch_size=batch_size, label_mode='categorical'
    )
    
    # Carga datos para validar durante el entrenamiento
    val_ds = keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="validation", seed=123,
        image_size=img_size, batch_size=batch_size, label_mode='categorical'
    )
    
    # Carga datos de prueba finales
    test_ds = keras.utils.image_dataset_from_directory(
        test_dir, image_size=img_size, batch_size=batch_size,
        label_mode='categorical', shuffle=False
    )
    
    return train_ds, val_ds, test_ds