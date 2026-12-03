# Extensión de las recetas históricas de SCR, DPT y DPT-AFT

Esta extensión agrega las cinco celdas faltantes con semillas 30–34. La tabla de resumen incluye también los resultados archivados de E1, E5 y E8. Cada resultado nuevo escribe en `runs_historical_extension/`.

| Celda | Inicialización | Aumentación fuerte | Receta | GPU histórica de la familia |
|---|---|---|---|---|
| E2 | SCR | Sí | Estándar | H200 |
| E3 | SCR | No | Extendida | H200 |
| E4 | SCR | Sí | Extendida | H200 |
| E6 | Encoder DPT archivado | Sí | Estándar | L40S |
| E7 | Encoder DPT archivado | No | Extendida | L40S |

La receta estándar limita el entrenamiento a 50 épocas y usa `val_accuracy` para la parada temprana. La extendida limita el entrenamiento a 200 y usa `val_balanced_accuracy` para la parada temprana. Ambas usan paciencia 20 y seleccionan el mejor checkpoint por balanced accuracy de validación. Las dos recetas comparten CABiGRU 1, cabeza deep, entradas en unidades originales, Adam a 1e-4 al comienzo, reducción de la tasa según pérdida de validación, focal loss gamma 3 y lotes de 128. Esta comparación estima diferencias entre recetas históricas, que incluyen el criterio de parada además del máximo de épocas.

E6 y E7 reutilizan los checkpoints de `runs_attn/pretrain/diff_attn_x1_es/seedNN/`. La receta registra el hash SHA-256 del encoder y la GPU. Las predicciones nuevas deben coincidir con el orden de etiquetas y participantes de test del SCR archivado para aparecer como completas. `summary.csv` muestra media ± desviación estándar a partir de cinco semillas completas.

Desde la raíz del repositorio:

```bash
python a2_cabigru1_export/historical_extension/launch.py dry-run dpt
python a2_cabigru1_export/historical_extension/launch.py dry-run scr
python a2_cabigru1_export/historical_extension/launch.py status
```

El lanzador acepta `submit dpt` para L40S y `submit scr --partition NOMBRE` para H200. Si se acepta documentar el cambio de hardware, `submit scr 0 L40S --partition l40s` envía E2–E4 a L40S. `submission_dpt.json` y `submission_scr.json` registran el ID de Slurm, hardware y comandos del envío.
