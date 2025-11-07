#!/usr/bin/env python3
"""
🎨 DETECTOR DE CUBOS RUBIK
Interfaz simplificada para detectar cubos rubik en imágenes.

Uso:
    python gui.py
    
Abre http://localhost:7860 en tu navegador.

Con Docker:
    docker-compose run --rm -p 7860:7860 object-classifier python gui.py
"""

import os
import gradio as gr
from predictor import Predictor
from PIL import Image
import json

# Variables globales
predictor = None
class_names = []
model_loaded = False

def load_model():
    """Carga el modelo entrenado."""
    global predictor, class_names, model_loaded
    
    model_path = 'models'
    model_file = 'object_classifier_model.h5'
    info_file = os.path.join(model_path, 'model_info.json')
    
    try:
        predictor = Predictor(model_path=model_path, model_file=model_file)
        
        if os.path.exists(info_file):
            with open(info_file, 'r') as f:
                info = json.load(f)
                class_names = info.get('class_names', [])
                predictor.set_class_names(class_names)
        
        model_loaded = True
        print("✓ Modelo cargado exitosamente")
        return True
    except Exception as e:
        print(f"✗ Error cargando modelo: {e}")
        return False

def classify_image(image):
    """Detecta cubos rubik, balones y vasos."""
    
    if not model_loaded:
        return "❌ Error: Modelo no cargado. Entrena primero: python train.py", "—", "❌"
    
    if image is None:
        return "⏳ Esperando imagen...", "—", "⏳"
    
    try:
        # Guardar imagen temporal
        temp_path = '/tmp/temp_image.jpg'
        image.save(temp_path)
        
        # Realizar predicción
        result = predictor.predict_image(temp_path, confidence_threshold=0.0)
        
        class_idx = result['class_index']
        confidence = result['confidence']
        class_name = class_names[class_idx] if class_idx < len(class_names) else f"Clase {class_idx}"
        
        # Determinar emoji y mensaje basado en clase
        if "cubo rubik" in class_name.lower():
            emoji = "🎲"
            resultado = "🎲 DETECTADO: CUBO RUBIK"
        elif "balon" in class_name.lower():
            emoji = "⚽"
            resultado = "⚽ DETECTADO: BALÓN"
        elif "vaso" in class_name.lower():
            emoji = "🥤"
            resultado = "🥤 DETECTADO: VASO"
        else:
            emoji = "❓"
            resultado = f"❓ NO ES NINGUNO DE LOS OBJETOS\nDetectado: {class_name}"
        
        confianza = f"{confidence*100:.1f}%"
        
        # Limpiar archivo temporal
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return resultado, confianza, emoji
        
    except Exception as e:
        return f"❌ Error: {str(e)}", "—", "❌"

def create_interface():
    """Crea la interfaz simplificada."""
    
    with gr.Blocks(title="Detector de 3 Objetos", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎨 Detector de Objetos")
        gr.Markdown("### Detecta cubos rubik, balones y vasos")
        
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(
                    label="📸 Tu imagen",
                    type="pil",
                    sources=["upload", "webcam"],
                    image_mode="RGB"
                )
                detect_btn = gr.Button("🔍 Detectar", size="lg", variant="primary")
            
            with gr.Column():
                emoji_output = gr.Textbox(
                    label="",
                    value="❓",
                    interactive=False,
                    scale=1,
                    lines=1
                )
                resultado_output = gr.Textbox(
                    label="🎯 Resultado",
                    value="Sube una imagen...",
                    interactive=False,
                    lines=2
                )
                confianza_output = gr.Textbox(
                    label="📊 Confianza",
                    value="—",
                    interactive=False
                )
        
        gr.Markdown("---")
        gr.Markdown("""
        ### 🔧 Detalles técnicos
        - **Modelo:** Deep Learning con Transfer Learning (MobileNetV2)
        - **Clases:** Cubos Rubik • Balones • Vasos
        - **Velocidad:** ~100ms por imagen
        
        **Clases detectadas:**
        - 🎲 Cubo Rubik
        - ⚽ Balón (fútbol, volley, etc)
        - 🥤 Vaso (bebidas, vasos, tazas)
        """)
        
        # Procesar solo al hacer clic en el botón
        detect_btn.click(
            fn=classify_image,
            inputs=image_input,
            outputs=[resultado_output, confianza_output, emoji_output]
        )
    
    return demo

def main():
    print("\n" + "="*60)
    print("🎨 DETECTOR DE CUBOS RUBIK")
    print("="*60)
    
    if not load_model():
        print("\n⚠️ ADVERTENCIA: No se pudo cargar el modelo")
        print("Por favor, entrena primero:")
        print("  docker-compose run --rm object-classifier python train.py --epochs 20")
    else:
        print(f"✓ Clases disponibles: {class_names}")
    
    print("\nIniciando servidor Gradio...")
    print("📱 Abre tu navegador en: http://localhost:7860")
    print("="*60 + "\n")
    
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

if __name__ == "__main__":
    main()
