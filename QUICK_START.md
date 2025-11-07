# Guía de Inicio Rápido

## 🚀 En 5 Minutos

### Opción 1: Demo Inmediata (Sin tus datos)

#### En tu máquina:
```bash
cd object-classifier
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python demo.py
```

#### En Docker:
```bash
cd object-classifier
docker-compose build
docker-compose run --rm object-classifier python demo.py
```

**Resultado:** El modelo entrenará con datos sintéticos y mostrará predicciones.

---

### Opción 2: Con tus propias imágenes

#### Paso 1: Preparar carpetas
```bash
python train.py --setup-only
```

Estructura creada:
```
data/
├── gato/
├── perro/
├── pajaro/
└── auto/
```

#### Paso 2: Agregar imágenes
Copia tus imágenes en las carpetas correspondientes. Ejemplo:
- 50+ imágenes de gatos en `data/gato/`
- 50+ imágenes de perros en `data/perro/`
- etc.

#### Paso 3: Entrenar
```bash
python train.py --epochs 20
```

#### Paso 4: Predecir
```bash
python predict.py data/gato/mi_foto.jpg
```

---

## 📦 Usar en Docker

### Comandos principales:

```bash
# Construir
docker-compose build

# Demostración
docker-compose run --rm object-classifier python demo.py

# Entrenar
docker-compose run --rm object-classifier python train.py --epochs 20

# Predecir
docker-compose run --rm object-classifier python predict.py data/gato/foto.jpg

# Terminal interactiva
docker-compose run --rm object-classifier bash
```

---

## 📊 Estructura de Datos

Tus imágenes deben estar organizadas así:

```
data/
├── clase1/
│   ├── imagen001.jpg
│   ├── imagen002.jpg
│   └── ...
├── clase2/
│   ├── imagen001.jpg
│   ├── imagen002.jpg
│   └── ...
└── clase3/
    ├── imagen001.jpg
    └── ...
```

**Requisitos:**
- Mínimo 20 imágenes por clase (recomendado 50+)
- Formatos: JPG, PNG, BMP, GIF
- Tamaño: cualquiera (se redimensionan a 224x224)

---

## ✅ Verificar que funciona

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar demo
python demo.py

# Debería ver:
# - Generación de dataset sintético
# - Entrenamiento del modelo
# - Predicciones en imágenes de ejemplo
```

---

## 🆘 Problemas Comunes

| Problema | Solución |
|----------|----------|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| "No imágenes encontradas" | Verifica la estructura de `data/` |
| Muy lento | Usa GPU o reduce `--epochs` |
| No guarda modelo | Verifica permisos de escritura en `models/` |

---

## 📚 Próximos Pasos

1. **Explorar ejemplos avanzados:**
   ```bash
   python examples.py
   ```

2. **Leer documentación completa:**
   ```bash
   cat README.md
   ```

3. **Entrenar con tus datos:**
   - Coloca imágenes en `data/`
   - Ejecuta `python train.py --epochs 30`

4. **Hacer predicciones:**
   ```bash
   python predict.py ruta/a/imagen.jpg
   ```

---

## 💡 Tips

- **Transfer Learning:** El modelo usa MobileNetV2 preentrenado, muy eficiente
- **Data Augmentation:** Las imágenes se transforman automáticamente (rotaciones, zoom, etc.)
- **Early Stopping:** Detiene el entrenamiento cuando no mejora para evitar overfitting
- **GPU:** TensorFlow usará GPU automáticamente si está disponible

---

## 📞 Soporte

Si tienes problemas:

1. Revisa los logs en la terminal
2. Verifica la estructura de carpetas
3. Asegúrate de tener Python 3.10+
4. Intenta con la demostración primero

¡Listo para empezar! 🎉
