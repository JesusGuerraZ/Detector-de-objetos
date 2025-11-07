import os
import cv2
import numpy as np
from pathlib import Path
from classifier import ObjectClassifier
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import json

class Predictor:
    def __init__(self, model_path='models', model_file='object_classifier_model.h5'):
        """Inicializa el predictor."""
        self.model_path = model_path
        self.classifier = ObjectClassifier(model_path=model_path)
        self.classifier.load_model(model_file)
        self.model = self.classifier.model
        
        # Cargar información del modelo
        info_path = os.path.join(model_path, 'model_info.json')
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                self.info = json.load(f)
        
        self.class_names = None
    
    def set_class_names(self, class_names):
        """Establece los nombres de las clases."""
        self.class_names = class_names
    
    def predict_image(self, image_path, confidence_threshold=0.5):
        """
        Realiza una predicción en una imagen.
        
        Args:
            image_path: Ruta de la imagen
            confidence_threshold: Umbral de confianza mínimo
            
        Returns:
            Diccionario con predicción y confianza
        """
        # Cargar y procesar imagen
        image = load_img(image_path, target_size=(224, 224))
        image_array = img_to_array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        
        # Realizar predicción
        predictions = self.model.predict(image_array, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        result = {
            'class_index': int(predicted_class),
            'confidence': float(confidence),
            'all_predictions': {i: float(p) for i, p in enumerate(predictions[0])}
        }
        
        if self.class_names:
            result['class_name'] = self.class_names[predicted_class]
        
        return result
    
    def predict_batch(self, image_paths, confidence_threshold=0.5):
        """
        Realiza predicciones en un lote de imágenes.
        
        Args:
            image_paths: Lista de rutas de imágenes
            confidence_threshold: Umbral de confianza mínimo
            
        Returns:
            Lista de predicciones
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_image(image_path, confidence_threshold)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"[ERROR] Error al procesar {image_path}: {e}")
        
        return results


if __name__ == '__main__':
    print("Predictor de Objetos")
    print("=" * 40)
