#!/usr/bin/env python3
"""
Script para descargar imágenes de Bing (similar a Google Images) 
organizadas por clase en la carpeta data/

Uso:
    python download_images.py --class "cubo rubik" --limit 50
    python download_images.py --class "cubo rubik" "dado" "bola" --limit 30
"""

import os
import argparse
import shutil
from pathlib import Path
from bing_image_downloader import downloader
import shutil

def download_class_images(class_name, limit=50, output_dir="data"):
    """
    Descarga imágenes de una clase desde Bing Images.
    
    Args:
        class_name: Nombre de la clase (ej: "cubo rubik")
        limit: Número de imágenes a descargar
        output_dir: Directorio base (data/)
    """
    class_dir = os.path.join(output_dir, class_name)
    
    print(f"\n{'='*60}")
    print(f"Descargando {limit} imágenes: '{class_name}'")
    print(f"Destino: {class_dir}")
    print(f"{'='*60}")
    
    try:
        downloader.download(
            query=class_name,
            limit=limit,
            output_dir="dataset",
            adult_filter_off=True,
            force_replace=False,
            timeout=60,
            verbose=True
        )
        
        # Mover de dataset/ a data/class_name/
        src = os.path.join("dataset", class_name)
        Path(class_dir).mkdir(parents=True, exist_ok=True)
        
        if os.path.exists(src):
            for img_file in os.listdir(src):
                src_file = os.path.join(src, img_file)
                dst_file = os.path.join(class_dir, img_file)
                if os.path.isfile(src_file):
                    try:
                        # Intentar mover (rápido si está en el mismo dispositivo)
                        shutil.move(src_file, dst_file)
                    except (OSError, shutil.Error):
                        # Fallback: copiar y eliminar (funciona entre dispositivos)
                        try:
                            shutil.copy2(src_file, dst_file)
                            os.remove(src_file)
                        except Exception as e:
                            print(f"⚠ No se pudo mover {img_file}: {e}")
            
            # Limpiar directorio dataset si está vacío
            try:
                if os.path.exists(src) and not os.listdir(src):
                    os.rmdir(src)
            except:
                pass
                
            print(f"✓ Imágenes descargadas en: {class_dir}")
        else:
            print(f"⚠ No se encontraron imágenes para: {class_name}")
            
    except Exception as e:
        print(f"✗ Error descargando {class_name}: {e}")

def main():
    parser = argparse.ArgumentParser(
        description="Descargar imágenes de Bing para entrenar el clasificador",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Descargar 50 imágenes de cubo rubik
  python download_images.py --class "cubo rubik" --limit 50
  
  # Descargar múltiples clases
  python download_images.py --class "cubo rubik" "dado" "moneda" --limit 30
  
  # Usar en Docker
  docker-compose run --rm object-classifier python download_images.py --class "cubo rubik" --limit 50
        """
    )
    
    parser.add_argument(
        "--class",
        dest="classes",
        nargs='+',
        required=True,
        help="Nombre(s) de la(s) clase(s) a descargar (ej: 'cubo rubik' 'dado')"
    )
    
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Número de imágenes por clase (default: 50)"
    )
    
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Directorio destino (default: data)"
    )
    
    args = parser.parse_args()
    
    # Crear directorio data si no existe
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n📥 Descargador de Imágenes")
    print(f"Clases a descargar: {', '.join(args.classes)}")
    print(f"Imágenes por clase: {args.limit}")
    
    # Descargar cada clase
    for class_name in args.classes:
        download_class_images(class_name, limit=args.limit, output_dir=args.output_dir)
    
    print(f"\n✓ Descarga completada!")
    print(f"Estructura esperada:")
    print(f"  data/")
    for class_name in args.classes:
        print(f"    {class_name}/")
        print(f"      imagen1.jpg")
        print(f"      imagen2.jpg")
        print(f"      ...")

if __name__ == "__main__":
    main()
