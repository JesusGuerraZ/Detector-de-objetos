# Object Classifier

Detecta **cubos rubik**, **balones** y **vasos** usando Deep Learning y Transfer Learning con MobileNetV2.

## Quick Start

```bash
docker-compose build
docker-compose run --rm -p 7860:7860 object-classifier python gui.py
```

Abre: **http://localhost:7860** y sube una imagen para detectar!
