# Tarea: CABiGRU 1 preentrenado con el generador PaD-TS de atención (P-attn y A2-attn)

## Contexto

Ya tienes la carpeta `a2_cabigru1_export/` con el pipeline A2 (código en `code/`, datos en `data/deo_dedup/`,
configuración del cluster en `config.env`, scripts de Slurm en `slurm/`). Este experimento está en la subcarpeta
`a2_cabigru1_export/attn_gen/` y usa de la carpeta padre `config.env`, `slurm/env.sh`, `code/` y `data/deo_dedup/`.

En P y A2, el encoder de **CABiGRU 1** se preentrena como autoencoder sobre un corpus de ventanas sintéticas de BEBER y
COMER. Esas ventanas las generaron modelos de difusión PaD-TS con bloques **BiGRU**. Este experimento repite P y A2
cambiando una sola cosa: el generador usa bloques de **atención** (`--arch attn`, la arquitectura original de PaD-TS).
Todo lo demás es idéntico:

- los segmentos de entrenamiento del generador;
- los hiperparámetros del generador;
- el número de muestras y la semilla de muestreo;
- el tamaño del corpus (x1 = 13.096 ventanas);
- el preentrenamiento;
- las dos recetas de ajuste fino;
- las semillas (30–34).

**Lo que ya está hecho en el cluster original:** los dos generadores de atención están entrenados (100.000 pasos,
unas 9,1 h por clase en una L40S) y muestreados. El corpus x1 ya está construido. Por eso, por defecto solo falta:

| Etapa | Tareas | Qué hace |
|---|---|---|
| 1 preentrenamiento | 5 | Autoencoder CABiGRU 1 sobre `attn_gen/data/corpus_diff_attn_x1/`, una tarea por semilla |
| 2 ajuste fino | 10 | P-attn (receta original, sin aumentación) y A2-attn (aumentación fuerte), 5 semillas cada uno, con evaluación |

La etapa 2 empieza cuando la 1 termina sin errores.

## Contenido de `attn_gen/`

| Ruta | Contenido |
|---|---|
| `attn.sh` | Envía las etapas a Slurm. |
| `attn.sbatch` | Ejecuta una línea de la lista de tareas, en el entorno deo-tf o en el de PyTorch. |
| `data/corpus_diff_attn_x1/` | Corpus x1 del generador de atención: 13.096 ventanas (6.548 de beber, 6.548 de comer). |
| `data/generators/attn_{drink,eat}_w24/` | Generadores entrenados: `model_100000.pt`, `config.json` (incluye el escalado min-max), `loss.csv`, `train_done.json` y `samples_shard0.json` (registro del muestreo original). |
| `data/generator_data/{drink,eat}_w24.npy` | Datos de entrenamiento de los generadores: segmentos de 24 muestras con paso 12, de los 55 sujetos de train. |
| `code/pad_ts/` | Código de PaD-TS (`train_deo.py`, `sample_deo.py`, ...). |
| `code/build_corpus.py` | Arma el corpus a partir de los segmentos generados. |
| `environment/deo-padts.yml` | Entorno de PyTorch para los generadores (Python 3.9, torch 2.2.2). Solo hace falta con `--start checkpoints` o `--start scratch`. |
| `SHA256SUMS` | Sumas SHA-256 de los archivos de `attn_gen/`. |

## Pasos

1. **Verifica la copia:** ejecuta `sha256sum -c SHA256SUMS` dentro de `attn_gen/`. Si algún archivo falla, detente y
   avísame.
2. **Configuración:** usa el mismo `config.env` que ya funcionó para A2-x1. No hace falta cambiar nada.
3. **Prueba rápida:** desde `a2_cabigru1_export/`, ejecuta `bash attn_gen/attn.sh --smoke`. Corre la semilla 30 con
   1 época por etapa y escribe en `runs_smoke_attn/`. En los logs (`runs_smoke_attn/logs/`), la línea `[env]` debe
   mostrar el python de `deo-tf` y `nvidia-smi -L` debe listar una GPU. Si todo termina bien, borra
   `runs_smoke_attn/`.
4. **Revisa los comandos:** ejecuta `bash attn_gen/attn.sh --dry-run` y mira las listas en `runs_attn/attn_tasks/`.
5. **Envía:** ejecuta `bash attn_gen/attn.sh`. Las salidas quedan en `a2_cabigru1_export/runs_attn/`.

Las tareas que ya escribieron `done.json` se saltan. Por eso, si algo se corta, basta con volver a enviar.

**Otros puntos de partida** (solo si se pide; no hacen falta para el resultado):

- `--start checkpoints`: vuelve a muestrear los segmentos con los generadores entrenados, rearma el corpus y sigue
  con las etapas 1 y 2. El muestreo tarda unos 70 min por clase en una L40S.
- `--start scratch`: además, entrena los dos generadores desde cero (100.000 pasos, unas 9 h por clase en una L40S).
- Para estas dos opciones hay que crear el entorno de PyTorch con
  `conda env create -f attn_gen/environment/deo-padts.yml`. Si tiene otro nombre, indícalo con
  `ENV_TORCH=<nombre> bash attn_gen/attn.sh ...`.
- El muestreo en GPU no es determinista, así que el corpus nuevo no será idéntico al incluido.

## Qué no se debe cambiar

- **Preentrenamiento:** `pretrain.py` con `--norm corpus --output sigmoid`, lr 1e-4, batch 256, como máximo 1.000
  épocas. Parada por el MSE de reconstrucción de ventanas reales de validación, con paciencia 20 y sin las ventanas
  con aceleración mayor que 16 g.
- **P-attn:** `finetune.py` sin aumentación, entrada cruda (`--norm none`), lr 1e-4, batch 128, cabeza "deep", como
  máximo 50 épocas, parada por accuracy de validación con paciencia 20.
- **A2-attn:** `finetune_aug.py` con ruido 0,10 × la std de cada eje, escalado N(1; 0,2) por sensor y rotación 3D de
  hasta 30°. Cada transformación tiene probabilidad 0,5 por ventana. Entrada cruda, lr 1e-4, batch 128, como máximo
  200 épocas, parada por BA de validación con paciencia 20.
- **Selección del modelo:** en las dos recetas se guarda la época con el mejor BA de validación.
- **Semillas:** 30–34. La semilla del ajuste fino es la misma que la del autoencoder.
- **Test:** no se usa durante el entrenamiento.

## Recursos y tiempo

Cada tarea usa 1 GPU, menos de 15 GB de RAM y 8 CPU.

| Etapa | Tiempo medido con el corpus BiGRU equivalente | Total |
|---|---|---|
| Preentrenamiento | 23–76 min por semilla (H200) | unas 4 h de GPU |
| Ajuste fino P | 10–20 min (H200) | ~1,5 h de GPU |
| Ajuste fino A2 | 28–38 min (L40S) | ~3 h de GPU |

## Comprobaciones al terminar

1. **Primera tarea de cada tipo:** en su `done.json`, comprueba que `n_params` = 546874 y que `n_windows` =
   {train 92053, val 16774, test 48452}. En A2-attn, comprueba además que `augmentation` = {transforms
   [noise, scale, rot], prob 0.5, noise_sigma 0.1, scale_sigma 0.2, rot_max_deg 30.0}.
2. **Preentrenamientos:** los 5 deben tener `autoencoder.keras` y `done.json`. Anota la época elegida y el MSE de
   train y de validación real.
3. **Ajustes finos:** las 10 carpetas de `runs_attn/finetune/deo_dedup/*/seed*` deben tener `done.json`,
   `metrics_{train,val,test}.json`, `predictions_{val,test}.npz` y `history.csv`.

## Qué tienes que entregar

**1. Tabla por corrida:** condición (P-attn o A2-attn), semilla, `epochs_run`, `best_epoch`, BA de train, BA de val,
BA de test y la sensibilidad de BEBER, COMER y OTRO en test.

**2. Tabla de medias:** la media ± la desviación estándar de las 5 semillas, junto con estas referencias del cluster
original (BA de test, semillas 30–34):

| Condición | Generador | 30 | 31 | 32 | 33 | 34 | Media |
|---|---|---|---|---|---|---|---|
| S (desde cero, receta P) | — | 0,8691 | 0,8541 | 0,8685 | 0,8761 | 0,8556 | 0,8647 |
| P-gru | BiGRU | 0,8910 | 0,8722 | 0,9008 | 0,8909 | 0,8653 | 0,8840 |
| A2-gru | BiGRU | 0,8987 | 0,8907 | 0,9057 | 0,8991 | 0,8894 | 0,8967 |

**3. Comparaciones pareadas por semilla**, con la diferencia media, en cuántas semillas mejora y el p de la prueba t
pareada:
- P-attn − P-gru;
- A2-attn − A2-gru;
- A2-attn − P-attn;
- P-attn − S.

**4. Archivos de vuelta:** copia de vuelta `runs_attn/finetune/`, `runs_attn/inference/` y los `done.json` y
`history.csv` de `runs_attn/pretrain/`. Puedes omitir `best_model.keras` y `autoencoder.keras` si el espacio es un
problema. Con los `predictions_test.npz` calcularé los intervalos de confianza por bootstrap de sujetos.

**5. Anomalías:** informa cualquier tarea que falle, todo ajuste fino que pare antes de la época 20 y todo BA de test
menor que 0,85.
