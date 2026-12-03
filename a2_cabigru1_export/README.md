# Pipeline A2: CABiGRU 1 o CABiGRU 2, preentrenado con difusión x1 y fine-tuning con aumentación fuerte

Esta carpeta tiene todo lo necesario para repetir la receta A2 en otro cluster con Slurm:
el preentrenamiento del autoencoder, el fine-tuning del clasificador, la evaluación
y el resumen de las 5 semillas (30, 31, 32, 33 y 34). Se puede correr con dos modelos:

| modelo | qué es | corpus por defecto | experimento original | test BA original |
|---|---|---|---|---|
| `cabigru1` | CABiGRU original | `diff_gru_x1` | A2 | 0,8967 ± 0,0067 |
| `cabigru2` | CABiGRU 2 = F1+F5 con decoder renovado | `nbh_full_x1` | I2-S | 0,9172 ± 0,0036 |

CABiGRU 2 cambia tres cosas respecto de CABiGRU 1:
- front-end F1: dos bloques Conv1D con kernel 5, 64 y 128 filtros, BatchNorm y GELU;
- regularización F5: un solo Dropout 0,2 después de la primera BiGRU, sin L2;
- decoder del autoencoder: Conv1D con kernel 5 + BatchNorm.

No incluye el entrenamiento de los modelos de difusión. Los dos corpus sintéticos ya generados
están copiados en `data/`.

## Contenido

| ruta | qué es |
|---|---|
| `config.env` | rutas, entorno de conda, parámetros de Slurm, modelo y corpus. **Es el único archivo que hay que editar.** |
| `submit.sh` | envía los dos jobs de Slurm (semillas y análisis). |
| `slurm/a2.sbatch` | job de array: una tarea por semilla con preentrenamiento, fine-tuning y evaluación. |
| `slurm/analyze.sbatch` | job sin GPU que junta las semillas (media ± desv. est., IC 95 % bootstrap por sujetos). |
| `slurm/env.sh` | lo usan los dos jobs: lee `config.env`, activa conda y prepara las librerías CUDA. |
| `code/deo/` | paquete de Python del repositorio deo-classifier (modelos, datos, métricas). |
| `code/scripts/pretrain.py` | preentrenamiento del autoencoder de CABiGRU 1. |
| `code/scripts/pretrain_variant.py` | preentrenamiento de CABiGRU 2: reemplaza el modelo y llama a `pretrain.py` sin modificarlo. |
| `code/scripts/screen_models.py` | definición de los codificadores y decoders de las variantes de CABiGRU (F1_F5, conv5bn). |
| `code/scripts/finetune_aug.py` | fine-tuning con aumentación; llama a `finetune.py` sin modificarlo. Sirve para los dos modelos. |
| `code/scripts/finetune_variant.py` | solo lo importa `finetune_aug.py` si se entrena desde cero con `--variant` (no se usa en A2). |
| `code/scripts/finetune.py`, `evaluate.py`, `analyze.py` | fine-tuning base, evaluación y resumen. |
| `environment/deo-tf.yml` | entorno de conda (Python 3.10, TensorFlow 2.20.0, Keras 3.12.1). |
| `data/deo_dedup/` | dataset deduplicado: `X.npy` (157.279 ventanas × 500 muestras × 9 ejes, 2,8 GB), `meta.csv`, `split.json` (55 sujetos de train, 10 de val, 29 de test), `norm_train.json`. |
| `data/corpus_diff_gru_x1/` | corpus de A2: 13.096 ventanas sintéticas (6.548 de beber, 6.548 de comer) de un generador PaD-TS BiGRU por clase entrenado con segmentos de 24 muestras. |
| `data/corpus_nbh_full_x1/` | corpus de I2-S: 13.096 ventanas sintéticas (6.399 de beber, 6.697 de comer) de un generador PaD-TS BiGRU por clase ("full") entrenado con ventanas de 500 muestras. |
| `reference_results/a2_cabigru1/` | resultados originales de A2 por semilla. |
| `reference_results/i2s_cabigru2/` | resultados originales de I2-S por semilla. |
| `SHA256SUMS` | sumas SHA-256 de todos los archivos, para verificar la copia. |

## Pasos en el cluster nuevo

1. Copiar la carpeta completa a un sistema de archivos que vean los nodos de cómputo, por ejemplo:
   `rsync -a a2_cabigru1_export/ usuario@cluster:/ruta/a2_cabigru1_export/`
2. Verificar la copia: `cd a2_cabigru1_export && sha256sum -c SHA256SUMS`
3. Crear el entorno de conda: `conda env create -f environment/deo-tf.yml`
4. Editar `config.env`: `CONDA_SH`, `SLURM_PARTITION_GPU`, `SLURM_PARTITION_CPU` y, si el
   cluster los pide, `SLURM_ACCOUNT`, `SLURM_QOS`, `MODULES` o `SLURM_EXTRA_ARGS`.
5. Prueba rápida (1 semilla, 1 época en cada etapa, unos minutos), por ejemplo:
   `bash submit.sh --smoke --model cabigru2`.
   Revisar `runs_smoke/logs/`. En la primera línea debe aparecer el python del entorno `deo-tf`,
   y `nvidia-smi -L` debe listar una GPU. Si la prueba termina bien, borrar `runs_smoke/`.
6. Ver los comandos sin enviarlos: `bash submit.sh --dry-run --model cabigru2`
7. Enviar el experimento completo, una de estas tres opciones:
   - `bash submit.sh` → CABiGRU 1 con `diff_gru_x1` (repite A2);
   - `bash submit.sh --model cabigru2` → CABiGRU 2 con `nbh_full_x1` (repite I2-S);
   - `bash submit.sh --model cabigru2 --corpus diff_gru_x1` → CABiGRU 2 con el corpus de A2
     (no se corrió en el cluster original; no hay resultado de referencia).

Se pueden enviar varias opciones: cada una escribe en carpetas distintas dentro de `runs/`,
con los mismos nombres que en el cluster original:

| opción | preentrenamiento (`runs/pretrain/`) | fine-tuning (`runs/finetune/deo_dedup/`) |
|---|---|---|
| cabigru1, diff_gru_x1 | `diff_gru_x1_es` | `diff_gru_x1_es_ep200bal_aug_strong` |
| cabigru2, nbh_full_x1 | `diff_gru_nbh_full_x1_es_F1_F5_dec5bn` | `diff_gru_nbh_full_x1_es_F1_F5_dec5bn_ep200bal_aug_strong` |
| cabigru2, diff_gru_x1 | `diff_gru_x1_es_F1_F5_dec5bn` | `diff_gru_x1_es_F1_F5_dec5bn_ep200bal_aug_strong` |

La evaluación queda en `runs/inference/<carpeta de fine-tuning>/seedNN/`. El job de análisis
escribe `runs/analysis/summary.md` y `runs/analysis/bootstrap_ci.md` con todas las opciones
que ya terminaron (una fila por opción).

Si una tarea se corta por el límite de tiempo, se puede volver a enviar la misma opción:
las etapas que ya escribieron `done.json` se saltan. Ojo: una etapa cortada a la mitad no
continúa desde su última época, empieza de nuevo.

## La receta

**Preentrenamiento** (variante B, igual para los dos modelos): autoencoder entrenado a reconstruir
el corpus sintético x1. Entrada normalizada con media y desviación estándar del corpus, salida
sigmoide, lote 256, lr 1e-4, hasta 1.000 épocas. Se detiene cuando el MSE de reconstrucción de
5.000 ventanas reales de validación no mejora en 20 épocas (se excluyen las ventanas con
|acc| > 156,96, es decir 16 g). Se guarda la mejor época.
CABiGRU 1 usa `pretrain.py`; CABiGRU 2 usa `pretrain_variant.py --variant F1_F5 --decoder conv5bn`.

**Fine-tuning A2** (`finetune_aug.py`, igual para los dos modelos): el codificador preentrenado
más una cabeza "deep" (GELU, 200 neuronas), entrenados con las ventanas reales de train sin
normalizar. Pérdida focal (gamma 3) con pesos inversos a la frecuencia de cada clase, lr 1e-4,
lote 128, hasta 200 épocas. Se detiene cuando la balanced accuracy de validación no mejora en
20 épocas y se guarda la mejor época. Aumentación fuerte, solo en las ventanas de train: a cada
ventana se le aplica cada una de estas tres transformaciones con probabilidad 0,5:
- ruido gaussiano con desviación 0,10 × la desviación estándar de cada eje en train;
- un factor de escala ~ N(1; 0,2) por sensor (acelerómetro, giroscopio, magnetómetro);
- una rotación 3-D aleatoria de hasta 30 grados, la misma para los tres sensores.

**Evaluación** (`evaluate.py`): balanced accuracy, F1, sensibilidad y especificidad por clase
en validación y test, con el modelo de la mejor época.

## Resultados esperados

| opción | train | val | test |
|---|---|---|---|
| cabigru1, diff_gru_x1 (A2) | 0,9450 ± 0,0051 | 0,9222 ± 0,0051 | 0,8967 ± 0,0067 |
| cabigru2, nbh_full_x1 (I2-S) | 0,9620 ± 0,0039 | 0,9330 ± 0,0019 | 0,9172 ± 0,0036 |
| cabigru2, diff_gru_x1 | sin referencia | sin referencia | sin referencia |

Los valores por semilla están en `reference_results/`. El entrenamiento en GPU no es
determinista, así que en otro cluster cada semilla dará un número algo distinto. Lo que se
espera es que la media de las 5 semillas quede cerca del valor original.

Recursos medidos en el cluster original, por semilla: el preentrenamiento tardó 23–76 min
(CABiGRU 1) y 7–80 min (CABiGRU 2) en una H200; el fine-tuning tardó 28–38 min (CABiGRU 1) y
29–48 min (CABiGRU 2) en una L40S. La memoria usada fue menor de 15 GB.
`config.env` pide 48 GB y 24 horas por semilla.
