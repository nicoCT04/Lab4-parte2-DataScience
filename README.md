# Laboratorio 4 - Parte 2: Modelos con datos geoespaciales

Detección de zonas con alta presencia de cianobacteria en los lagos **Atitlán**
y **Amatitlán** mediante modelos de Machine Learning sobre índices espectrales
de Sentinel-2.

Repositorio: https://github.com/nicoCT04/Lab4-parte2-DataScience

## Datos

Se utilizan los rásters obtenidos en la **Parte I** del laboratorio (22 imágenes
Sentinel-2, 11 por lago, con las mismas fechas). Cada `.tif` contiene las bandas
`B03, B04, B05, B08, SCL`. Por su tamaño (~440 MB) **no se versionan**.

El módulo `programa/dataset.py` los busca en:
1. `data/` dentro de este repo, o
2. `../Lab4-DataScience/data` (repo de la Parte I al lado).

Coloca los `.tif` de la Parte I en `data/` o clona el repo de la Parte I junto
a este.

## Estructura

```
programa/dataset.py   # raster -> tabla, limpieza, target, predictores
programa/models.py    # división 70/30, modelos y ajuste de hiperparámetros
programa/evaluation.py # evaluación, validación, SHAP y mapas predictivos
lab4_parte2.ipynb     # notebook entregable (Ejercicios 1-10)
outputs/              # figuras y tablas generadas
requirements.txt
```

## Uso

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python programa/dataset.py          # prueba rápida del pipeline
jupyter lab lab4_parte2.ipynb       # notebook con el análisis
```

## Contenido

1. **Preparación del dataset** — construcción tabular a nivel de píxel, limpieza
   (NoData, nubes, no-agua), conteos, tipos y % de faltantes, EDA.
2. **Variable respuesta** — target binario de alta presencia de cianobacteria a
   partir de clorofila-a, con umbral justificado en bibliografía.
3. **Predictores** — selección de variables evitando fuga (leakage) de las
   variables usadas para construir la respuesta.
4. **Modelos** — Regresión Logística, Random Forest y Gradient Boosting con
   división común 70/30 y ajuste de hiperparámetros.
5. **Evaluación** — métricas completas, matrices de confusión y selección por F2.
6. **Validación espacial y temporal** — bloques UTM de 1 km con GroupKFold y
   prueba sobre las tres fechas más recientes de cada lago.
7. **Generalización entre lagos** — entrenamiento y evaluación cruzada.
8. **Explicabilidad** — importancia por permutación y SHAP.
9. **Mapas predictivos** — probabilidades, comparación con la Parte I y errores.
10. **Conclusiones** — utilidad, limitaciones y datos adicionales necesarios.
