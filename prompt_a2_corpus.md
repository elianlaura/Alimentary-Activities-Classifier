# Tarea: A2 de CABiGRU 1 con corpus sintéticos x2, x5, x10, x20 y x40

## Contexto

Ya tienes el código del experimento A2: el repositorio `deo-classifier` (scripts `scripts/finetune.py`,
`scripts/evaluate.py`, `deo/models.py`) y el envoltorio `finetune_aug.py`.

A2 es el clasificador **CABiGRU 1** (arquitectura original, 546.874 parámetros), entrenado en dos fases:

1. **Preentrenamiento.** El encoder se preentrena como autoencoder sobre un corpus de ventanas sintéticas de BEBER y
   COMER. Esas ventanas las generaron dos modelos de difusión PaD-TS con bloques BiGRU, uno por clase.
2. **Ajuste fino.** El ajuste fino se hace sobre las ventanas reales de deo_dedup con aumentación fuerte.

Hasta ahora A2 solo se corrió con el corpus **x1** (13.096 ventanas sintéticas). Su resultado fue un BA de test de
0,8967 ± 0,0067 (5 semillas).

**Objetivo:** repetir exactamente el ajuste fino de A2 con los autoencoders ya preentrenados sobre los corpus
**x2, x5, x10, x20 y x40**. Son 5 corpus × 5 semillas (30–34) = **25 corridas**.

No hay que generar datos sintéticos ni preentrenar. Solo hay que hacer el ajuste fino y la evaluación.

## Archivos de entrada (copiados desde el otro cluster)

Comprueba los 29 archivos con `sha256sum -c a2_corpus_sweep_SHA256SUMS.txt` antes de empezar. Si algún hash no
coincide, detente y avísame.

| Contenido | Ruta relativa | Tamaño |
|---|---|---|
| Dataset | `deo_data/deo_dedup/X.npy`, `meta.csv`, `split.json`, `norm_train.json` | 2,7 GB |
| Autoencoders | `deo_runs_replica_dedup_perclass/pretrain/diff_gru_{x2,x5,x10,x20,x40}_es/seed{30..34}/autoencoder.keras` | 4 MB cada uno, 25 archivos |

Para que la carga de los modelos no falle:

- El cargador del dataset solo lee `X.npy` y `meta.csv`. El ajuste fino usa además `split.json` y `norm_train.json`.
  Los otros archivos de la carpeta del dataset no son necesarios.
- Los autoencoders se guardaron con **Keras 3.12.1 y TensorFlow 2.20.0**. Con un Keras anterior, la carga falla con
  `ModuleNotFoundError: keras.src.models.functional`. Comprueba las versiones antes de lanzar.

## Comando por corrida

La única diferencia con A2-x1 es la ruta del autoencoder. Para el corpus `C` (x2, x5, x10, x20 o x40) y la semilla
`S` (30–34):

```bash
python -u finetune_aug.py \
  --aug noise,scale,rot --noise-sigma 0.1 --scale-sigma 0.2 --rot-max-deg 30 \
  --data-dir <DATA>/deo_dedup \
  --pretrained <PRE>/diff_gru_${C}_es/seed${S}/autoencoder.keras \
  --head deep --activation gelu --n-dense 200 --batch-size 128 --norm none --lr 1e-4 \
  --epochs 200 --early-stop-monitor val_balanced_accuracy --patience 20 \
  --seed ${S} \
  --out-dir <OUT>/finetune/deo_dedup/diff_gru_${C}_es_ep200bal_aug_strong/seed${S} \
&& python -u <REPO>/scripts/evaluate.py \
  --model <OUT>/finetune/deo_dedup/diff_gru_${C}_es_ep200bal_aug_strong/seed${S}/best_model.keras \
  --data-dir <DATA>/deo_dedup --norm none --reference-ba 0.9055 \
  --out-dir <OUT>/inference/diff_gru_${C}_es_ep200bal_aug_strong/seed${S}
```

Si `finetune_aug.py` no está en el mismo repositorio que `deo-classifier`, define
`DEO_REPO=<ruta a deo-classifier>`. El envoltorio lee esa variable.

## Qué no se debe cambiar

Todo esto tiene que quedar igual que en A2-x1. Si cambia algo, la comparación deja de ser válida.

- **Entrada cruda:** `--norm none`, sin normalizar. La rotación solo es válida en unidades crudas. Con
  `--norm train`, `finetune_aug.py` se niega a correr.
- **Aumentación:** ruido 0,10 × la std de cada eje en train, escalado N(1; 0,2) por sensor y rotación 3D de hasta 30°.
  Cada transformación tiene probabilidad 0,5 por ventana. Se aplica solo a train; val y test no se tocan.
- **Optimización:** Adam con lr 1e-4, batch 128, cabeza "deep".
- **Pérdida:** focal con gamma 3 y alfa igual a la frecuencia inversa de cada clase (esto ya lo hace `finetune.py`).
- **Reducción del lr:** ReduceLROnPlateau sobre `val_loss` (factor 0,5, paciencia 15).
- **Parada y selección:** como máximo 200 épocas; parada por BA de validación con paciencia 20; se guarda la época
  con el mejor BA de validación.
- **Partición:** se usa `split.json` (55 sujetos de train, 10 de val, 29 de test). No se puede usar test para nada
  durante el entrenamiento.
- **Semillas:** 30, 31, 32, 33 y 34. La semilla del ajuste fino tiene que ser la misma que la del autoencoder.

## Recursos y tiempo

- Cada corrida usa 1 GPU, unos 10 GB de RAM (pide 32 GB) y 8 CPU.
- En una L40S tardó entre 28 y 38 minutos (unas 83 épocas). Las 25 corridas suman unas 15 horas de GPU.
- Las corridas son independientes y se pueden ejecutar en paralelo.

## Comprobaciones

1. **Antes de lanzar las 25:** ejecuta una sola corrida (x2, semilla 30) y comprueba tres cosas en su `done.json`:
   - `n_params` = 546874;
   - `n_windows` = {train 92053, val 16774, test 48452};
   - `augmentation` = {transforms [noise, scale, rot], prob 0.5, noise_sigma 0.1, scale_sigma 0.2, rot_max_deg 30.0}.
2. **Al final:** las 25 carpetas deben tener `done.json`, `metrics_{train,val,test}.json`, `predictions_{val,test}.npz`,
   `history.csv` y `best_model.keras`.

## Qué tienes que entregar

**1. Tabla por corrida:** corpus, semilla, `epochs_run`, `best_epoch`, BA de train, BA de val, BA de test y la
sensibilidad de BEBER, COMER y OTRO en test.

**2. Tabla por corpus:** la media ± la desviación estándar de las 5 semillas, con las mismas columnas, incluyendo x1
como referencia. Los valores de x1 (A2-x1, BA de test por semilla, semillas 30–34) son:
0,8987 · 0,8907 · 0,9057 · 0,8991 · 0,8894 (media 0,8967).

**3. Comparaciones pareadas por semilla**, con la diferencia media, en cuántas semillas mejora y el p de la prueba t
pareada:

   a. A2-C − A2-x1, para cada corpus C.

   b. A2-C − P-C, es decir, el efecto de la aumentación con el mismo corpus. Estos son los valores de P (mismo
      autoencoder, receta original de 50 épocas, sin aumentación; BA de test por semilla, 30–34):

| Corpus | P, semilla 30 | 31 | 32 | 33 | 34 |
|---|---|---|---|---|---|
| x2 | 0,8959 | 0,8673 | 0,8911 | 0,8711 | 0,8594 |
| x5 | 0,8877 | 0,8799 | 0,8954 | 0,8727 | 0,8745 |
| x10 | 0,8962 | 0,8830 | 0,8914 | 0,8779 | 0,8681 |
| x20 | 0,8881 | 0,8801 | 0,8951 | 0,8811 | 0,8762 |
| x40 | 0,8846 | 0,8752 | 0,8910 | 0,8754 | 0,8768 |

**4. Archivos de vuelta:** copia de vuelta las 25 carpetas `seed*` (sin `best_model.keras` si el espacio es un
problema). Con los `predictions_test.npz` calcularé los intervalos de confianza por bootstrap de sujetos, junto con
las corridas de x1.

**5. Anomalías:** informa cualquier corrida que falle, que pare antes de la época 30 o cuyo BA de test quede por debajo
de 0,85.
