import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from pathlib import Path
import json

class ObjectClassifier:
    def __init__(self, num_classes=4, model_path='models'):
        """
        Inicializa el clasificador de objetos.
        
        Args:
            num_classes: Número de clases a clasificar
            model_path: Ruta donde se guardará el modelo entrenado
        """
        self.num_classes = num_classes
        self.model_path = model_path
        self.model = None
        self.history = None
        
        # Crear directorio para modelos si no existe
        Path(model_path).mkdir(parents=True, exist_ok=True)
        
    def build_model(self):
        """Construye el modelo usando MobileNetV2 preentrenado."""
        print("[INFO] Construyendo modelo con MobileNetV2...")
        
        # Usar MobileNetV2 preentrenado (sin clasificador final)
        base_model = MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Congelar los pesos del modelo base
        base_model.trainable = False
        
        # Construir el modelo personalizado
        model = keras.Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compilar el modelo
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("[INFO] Modelo construido exitosamente")
        return model
    
    def prepare_data(self, data_dir, train_split=0.8, batch_size=32):
        """
        Prepara los datos de entrenamiento y validación.
        
        Args:
            data_dir: Directorio con las imágenes organizadas por clase
            train_split: Proporción de datos para entrenamiento
            batch_size: Tamaño del lote
            
        Returns:
            train_generator, validation_generator
        """
        print("[INFO] Preparando datos...")
        
        # Generador de datos con augmentación
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=1-train_split
        )
        
        # Cargar imágenes de entrenamiento
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        # Cargar imágenes de validación
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        print(f"[INFO] Clases encontradas: {train_generator.class_indices}")
        print(f"[INFO] Muestras de entrenamiento: {train_generator.samples}")
        print(f"[INFO] Muestras de validación: {validation_generator.samples}")
        
        return train_generator, validation_generator
    
    def train(self, train_generator, validation_generator, epochs=20):
        """
        Entrena el modelo.
        
        Args:
            train_generator: Generador de datos de entrenamiento
            validation_generator: Generador de datos de validación
            epochs: Número de épocas
        """
        if self.model is None:
            self.build_model()
        
        print("[INFO] Iniciando entrenamiento...")
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            )
        ]
        
        self.history = self.model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=epochs,
            callbacks=callbacks
        )
        
        print("[INFO] Entrenamiento completado")
        return self.history
    
    def save_model(self, filename='object_classifier_model.h5', class_names=None):
        """Guarda el modelo entrenado."""
        if self.model is None:
            raise ValueError("No hay modelo para guardar. Debe entrenar primero.")
        
        save_path = os.path.join(self.model_path, filename)
        self.model.save(save_path)
        print(f"[INFO] Modelo guardado en: {save_path}")
        
        # Guardar información del modelo
        info = {
            'num_classes': self.num_classes,
            'model_file': filename,
            'class_names': class_names if class_names else [f"Clase {i}" for i in range(self.num_classes)]
        }
        info_path = os.path.join(self.model_path, 'model_info.json')
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"[INFO] Información del modelo guardada en: {info_path}")
        print(f"[INFO] Clases guardadas: {info['class_names']}")
    
    def load_model(self, filename='object_classifier_model.h5'):
        """Carga un modelo previamente entrenado."""
        load_path = os.path.join(self.model_path, filename)
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Modelo no encontrado en: {load_path}")
        
        self.model = keras.models.load_model(load_path)
        print(f"[INFO] Modelo cargado desde: {load_path}")
        return self.model


if __name__ == '__main__':
    # Ejemplo de uso
    print("Sistema de Clasificación de Objetos")
    print("=" * 40)
