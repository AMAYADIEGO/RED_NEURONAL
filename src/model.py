from tensorflow import keras
from tensorflow.keras import layers

def construir_modelo(num_classes, input_shape=(100, 100, 3)):
    model = keras.Sequential([
        # Normaliza las imágenes de [0, 255] a [0, 1]
        layers.Rescaling(1./255, input_shape=input_shape),
        
        # Bloques de extracción de características
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Clasificador
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model