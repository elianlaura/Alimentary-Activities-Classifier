# Tarea: barrido del tamaño del corpus sintético para A2 de CABiGRU 1

## Contexto

Ya tienes la carpeta `a2_cabigru1_export/` con el pipeline A2. Contiene el código (`code/`), los datos (`data/`),
la configuración del cluster (`config.env`), los scripts de Slurm (`slurm/`) y el `README.md` que explica la receta.

A2 es el clasificador **CABiGRU 1** (arquitectura original, 546.874 parámetros), entrenado en dos fases:

1. **Preentrenamiento.** El encoder se preentrena como autoencoder sobre un corpus de ventanas sintéticas de BEBER y
   COMER, generadas por dos modelos de difusión PaD-TS BiGRU (uno por clase).
2. **Ajuste fino.** El ajuste fino se hace sobre las ventanas reales de deo_dedup con aumentación fuerte.

Hasta ahora A2 se corrió solo con el corpus **x1** (13.096 ventanas sintéticas). Su BA de test fue
0,8967 ± 0,0067 (semillas 30–34).

**Objetivo:** medir cómo cambia el BA con el tamaño del corpus sintético. Son dos partes.

| Parte | Corpus | Qué hay que correr | Tareas |
|---|---|---|---|
| 1 | x2, x5, x10, x20, x40 (de 26.192 a 523.840 ventanas) | Solo ajuste fino A2 + evaluación. Los autoencoders ya están preentrenados en `sweep/data/autoencoders/`. | 25 |
| 2 | x0.25, x0.5, x0.75 (3.274, 6.548 y 9.822 ventanas) | Preentrenamiento de los autoencoders (15 tareas). Después, ajuste fino con dos recetas: P (original, sin aumentación) y A2 (30 tareas). | 45 |

Las dos partes son independientes y pueden correr a la vez. Los corpus de la parte 2 ya están construidos en
`sweep/data/corpus_diff_gru_x0p25/`, `x0p5/` y `x0p75/`. Son las primeras ventanas del corpus x1: x0.25 está contenido
en x0.5, x0.5 en x0.75 y x0.75 en x1. No hay que generar datos sintéticos.

## Archivos del barrido: subcarpeta `sweep/`

Todo lo del barrido está en la subcarpeta `a2_cabigru1_export/sweep/`. De la carpeta padre usa `config.env`,
`slurm/env.sh`, `code/` y `data/deo_dedup/`. No hace falta modificar nada de la carpeta padre.

| Ruta (dentro de `sweep/`) | Contenido |
|---|---|
| `sweep.sh` | Envía las dos partes a Slurm. Usa `config.env` y `slurm/env.sh` de la carpeta padre, igual que `submit.sh`. |
| `sweep.sbatch` | Ejecuta una línea de la lista de tareas que escribe `sweep.sh`. |
| `data/autoencoders/diff_gru_{x2,x5,x10,x20,x40}_es/seed{30..34}/autoencoder.keras` | 25 autoencoders preentrenados (4 MB cada uno). |
| `data/corpus_diff_gru_{x0p25,x0p5,x0p75}/` | Los 3 corpus chicos (`corpus.npy`, `labels.npy`, `manifest.json`). |
| `SHA256SUMS` | Sumas SHA-256 de los archivos de `sweep/`. |
| `PROMPT_A2_corpus_sweep.md` | Este archivo. |

Las salidas quedan en `a2_cabigru1_export/runs_sweep/`, separadas de las de A2-x1 (`runs/`).

## Pasos

1. **Verifica la copia:** ejecuta `sha256sum -c SHA256SUMS` en `a2_cabigru1_export/` y otra vez dentro de `sweep/`.
   Si algún archivo falla, detente y avísame.
2. **Configuración:** usa el mismo `config.env` que ya funcionó para A2-x1. `SLURM_MAX_PARALLEL` limita cuántas tareas
   de cada array corren a la vez. Si las partes 1 y 2 corren juntas, las GPU usadas pueden llegar al doble de ese valor.
3. **Prueba rápida:** desde `a2_cabigru1_export/`, ejecuta `bash sweep/sweep.sh --smoke`. Corre una tarea de cada tipo con 1 época (A2-x2, preentrenamiento
   x0.25 y P/A2-x0.25), con la semilla 30, y escribe en `runs_smoke_sweep/`. Revisa los logs en `runs_smoke_sweep/logs/`.
   La línea `[env]` debe mostrar el python del entorno `deo-tf` y `nvidia-smi -L` debe listar una GPU. Si todo termina
   bien, borra `runs_smoke_sweep/`.
4. **Revisa los comandos:** ejecuta `bash sweep/sweep.sh --dry-run` y mira las listas en `runs_sweep/sweep_tasks/`.
5. **Envía:** ejecuta `bash sweep/sweep.sh`. También puedes enviar una parte sola con `--part 1` o `--part 2`.

Las tareas que ya escribieron `done.json` se saltan. Por eso, si algo se corta, basta con volver a enviar la parte.

## Qué no se debe cambiar

Las recetas son exactamente las del experimento original. No modifiques las opciones que escriben las listas de
tareas.

- **A2:** `finetune_aug.py` con aumentación fuerte. El ruido es 0,10 × la std de cada eje en train, el escalado
  N(1; 0,2) por sensor y la rotación 3D de hasta 30°; cada transformación tiene probabilidad 0,5 por ventana. Entrada
  cruda (`--norm none`), lr 1e-4, batch 128, como máximo 200 épocas, parada por BA de validación con paciencia 20.
- **P:** `finetune.py` sin aumentación, entrada cruda, lr 1e-4, batch 128, como máximo 50 épocas, parada por
  accuracy de validación con paciencia 20.
- **Selección del modelo:** en las dos recetas se guarda la época con el mejor BA de validación.
- **Preentrenamiento:** `pretrain.py` con `--norm corpus --output sigmoid`, lr 1e-4, batch 256, como máximo 1.000
  épocas, parada por el MSE de reconstrucción de ventanas reales de validación (paciencia 20, sin las ventanas con
  aceleración mayor que 16 g). Es la misma receta que produjo los autoencoders de x1 a x40.
- **Semillas:** 30, 31, 32, 33 y 34. La semilla del ajuste fino es la misma que la del autoencoder.
- **Test:** no se usa para nada durante el entrenamiento.

## Recursos y tiempo

Todas las tareas usan 1 GPU, menos de 15 GB de RAM y 8 CPU.

| Tarea | Tiempo por tarea medido en el cluster original | Total |
|---|---|---|
| Ajuste fino A2 | 28–38 min (L40S) | 40 tareas, unas 23 h de GPU |
| Ajuste fino P | 10–20 min (H200) | 15 tareas, unas 4 h de GPU |
| Preentrenamiento (corpus chicos) | probablemente menos de 1 h; con x1 tardó 23–76 min (H200) | 15 tareas, unas 10 h de GPU |

## Comprobaciones al terminar

1. **Primera tarea de cada tipo:** en su `done.json`, comprueba que `n_params` = 546874 y que `n_windows` =
   {train 92053, val 16774, test 48452}. En A2, comprueba además que `augmentation` = {transforms [noise, scale, rot],
   prob 0.5, noise_sigma 0.1, scale_sigma 0.2, rot_max_deg 30.0}.
2. **Preentrenamientos:** cada uno debe tener `autoencoder.keras` y `done.json`.
3. **Ajustes finos:** las 55 carpetas de `runs_sweep/finetune/deo_dedup/*/seed*` (25 de la parte 1 y 30 de la parte 2)
   deben tener `done.json`, `metrics_{train,val,test}.json`, `predictions_{val,test}.npz` y `history.csv`.

## Qué tienes que entregar

**1. Tabla por corrida:** receta (P o A2), corpus, semilla, `epochs_run`, `best_epoch`, BA de train, BA de val,
BA de test y la sensibilidad de BEBER, COMER y OTRO en test.

**2. Tabla por corpus y receta:** la media ± la desviación estándar de las 5 semillas, con las mismas columnas.
Agrega estas referencias del cluster original (BA de test, semillas 30–34):

| Receta | Corpus | 30 | 31 | 32 | 33 | 34 | Media |
|---|---|---|---|---|---|---|---|
| A2 | x1 | 0,8987 | 0,8907 | 0,9057 | 0,8991 | 0,8894 | 0,8967 |
| P | x1 | 0,8910 | 0,8722 | 0,9008 | 0,8909 | 0,8653 | 0,8840 |
| P | x2 | 0,8959 | 0,8673 | 0,8911 | 0,8711 | 0,8594 | 0,8770 |
| P | x5 | 0,8877 | 0,8799 | 0,8954 | 0,8727 | 0,8745 | 0,8820 |
| P | x10 | 0,8962 | 0,8830 | 0,8914 | 0,8779 | 0,8681 | 0,8833 |
| P | x20 | 0,8881 | 0,8801 | 0,8951 | 0,8811 | 0,8762 | 0,8841 |
| P | x40 | 0,8846 | 0,8752 | 0,8910 | 0,8754 | 0,8768 | 0,8806 |
| S (desde cero, receta P) | — | 0,8691 | 0,8541 | 0,8685 | 0,8761 | 0,8556 | 0,8647 |

**3. Comparaciones pareadas por semilla**, con la diferencia media, en cuántas semillas mejora y el p de la prueba t
pareada:

   a. A2-C − A2-x1, para cada corpus C.

   b. P-C − P-x1, para x0.25, x0.5 y x0.75.

   c. A2-C − P-C (efecto de la aumentación con el mismo corpus), para todos los corpus.

**4. Archivos de vuelta:** copia de vuelta `runs_sweep/finetune/`, `runs_sweep/inference/` y los `done.json` y
`history.csv` de `runs_sweep/pretrain/`. Puedes omitir `best_model.keras` y `autoencoder.keras` si el espacio es un problema. Con los
`predictions_test.npz` calcularé los intervalos de confianza por bootstrap de sujetos, junto con las corridas del
cluster original.

**5. Anomalías:** informa cualquier tarea que falle, todo ajuste fino que pare antes de la época 20 y todo BA de test
menor que 0,85.
