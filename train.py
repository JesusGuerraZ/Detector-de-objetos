"""
Script de entrenamiento del modelo de clasificación de objetos.
Organiza los datos en carpetas por clase y entrena el modelo.
"""

import os
import shutil
from pathlib import Path
from classifier import ObjectClassifier
import argparse

def create_sample_data_structure(base_dir='data'):
    """
    Crea la estructura de directorios para las clases de objetos.
    
    Estructura esperada:
    data/
        - gato/
        - perro/
        - pajaro/
        - gato/ (ejemplos de entrenamiento)
    """
    classes = ['gato', 'perro', 'pajaro', 'auto']
    
    base_path = Path(base_dir)
    base_path.mkdir(exist_ok=True)
    
    for class_name in classes:
        class_dir = base_path / class_name
        class_dir.mkdir(exist_ok=True)
        print(f"[INFO] Directorio creado: {class_dir}")
    
    print("\n[INFO] Estructura de directorios creada")
    print(f"[INFO] Por favor, coloca las imágenes de entrenamiento en los siguientes directorios:")
    for class_name in classes:
        print(f"      - {base_path / class_name}")
    print("\n[INFO] Cada directorio debe contener imágenes PNG o JPG de la clase correspondiente")


def train_model(data_dir='data', epochs=20):
    """
    Entrena el modelo de clasificación.
    
    Args:
        data_dir: Directorio con las imágenes organizadas por clase
        epochs: Número de épocas de entrenamiento
    """
    # Validar que exista el directorio de datos
    if not os.path.exists(data_dir):
        print(f"[ERROR] Directorio {data_dir} no existe")
        print("[INFO] Creando estructura de directorios...")
        create_sample_data_structure(data_dir)
        return
    
    # Obtener nombres de clases
    class_names = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    
    # Contar imágenes
    image_count = sum(
        len(os.listdir(os.path.join(data_dir, class_name)))
        for class_name in class_names
    )
    
    if image_count == 0:
        print("[ERROR] No se encontraron imágenes en el directorio de datos")
        print("[INFO] Por favor, coloca las imágenes en los directorios de clase")
        return
    
    num_classes = len(class_names)
    
    print(f"[INFO] Número de clases: {num_classes}")
    print(f"[INFO] Clases encontradas: {', '.join(class_names)}")
    print(f"[INFO] Número total de imágenes: {image_count}")
    
    classifier = ObjectClassifier(num_classes=num_classes)
    classifier.build_model()
    
    train_gen, val_gen = classifier.prepare_data(data_dir, batch_size=32)
    classifier.train(train_gen, val_gen, epochs=epochs)
    classifier.save_model(class_names=class_names)
    
    print("[INFO] ¡Entrenamiento completado exitosamente!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Entrena modelo de clasificación de objetos')
    parser.add_argument('--data-dir', default='data', help='Directorio con imágenes de entrenamiento')
    parser.add_argument('--epochs', type=int, default=20, help='Número de épocas')
    parser.add_argument('--setup-only', action='store_true', help='Solo crea la estructura de directorios')
    
    args = parser.parse_args()
    
    if args.setup_only:
        create_sample_data_structure(args.data_dir)
    else:
        train_model(args.data_dir, args.epochs)
