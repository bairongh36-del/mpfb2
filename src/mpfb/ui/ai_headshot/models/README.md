# Modelos locales para AI Headshot CPU (MICA ONNX + FLAME)

Coloca en esta carpeta los siguientes archivos de modelo para habilitar el motor **MICA Alta Precisión (ONNX CPU)**:

1. **`mica.onnx`**
   - Encoder facial de MICA exportado a ONNX para ejecución en CPU (`CPUExecutionProvider`).
   - Entrada esperada: tensor `float32` en formato `NCHW` de forma `(1, 3, 112, 112)`, RGB normalizado en `[-1, 1]`.
   - Salida esperada: vector `shape_code` de 300 coeficientes de identidad FLAME.

2. **`flame_model.npz`**
   - Archivo NumPy comprimido con los arreglos de la topología FLAME:
     - `v_template`: `(5023, 3)` (`float32`), vértices de la plantilla neutral.
     - `shapedirs`: `(5023, 3, 300+)` (`float32`), direcciones de forma (PCA) de identidad.
     - `faces` (o `f`): `(9976, 3)` (`int32`), índices de triángulos de la malla FLAME.

## Generación automática de modelos (fuera de Blender)

Puedes generar `mica.onnx` (cuantizado INT8 para CPU) y `flame_model.npz` desde terminal usando el script incluido en el repositorio:

```bash
pip install -r tools/prepare_mica/requirements.txt
python tools/prepare_mica/build_models.py --flame-pkl <ruta_a_generic_model.pkl>
```

Una vez copiados ambos archivos en esta carpeta, abre el panel **AI Headshot CPU** en Blender y pulsa **Verificar Modelos** para validar las dimensiones de entrada/salida.

> **Nota:** Esta carpeta no incluye pesos de modelo preinstalados (los archivos `*.onnx` y `*.npz` están excluidos de Git). Sin estos archivos, puedes seguir usando el motor de respaldo **MediaPipe Rápido** dentro del panel **AI Headshot CPU**.
