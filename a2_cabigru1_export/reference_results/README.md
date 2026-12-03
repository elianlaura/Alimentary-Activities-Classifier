# Resultados originales de A2 (cluster abaporu)

Cada carpeta seedNN tiene los archivos del experimento original:
- pretrain_done.json y pretrain_history.csv: preentrenamiento del autoencoder (GPU H200).
- done.json, history.csv, metrics_{train,val,test}.json: fine-tuning A2 (job 30695, GPU L40S).

Balanced accuracy por semilla:

| semilla | train | val | test | época elegida en preentrenamiento | mejor época en fine-tuning |
|---|---|---|---|---|---|
| 30 | 0,9440 | 0,9266 | 0,8987 | 274 de 294 | 48 de 68 |
| 31 | 0,9442 | 0,9160 | 0,8907 | 279 de 299 | 61 de 81 |
| 32 | 0,9484 | 0,9247 | 0,9057 | 482 de 502 | 62 de 82 |
| 33 | 0,9510 | 0,9264 | 0,8991 | 370 de 390 | 70 de 90 |
| 34 | 0,9376 | 0,9175 | 0,8894 | 133 de 153 | 72 de 92 |
| media ± desv. est. | 0,9450 ± 0,0051 | 0,9222 ± 0,0051 | 0,8967 ± 0,0067 | | |

Tiempos medidos: preentrenamiento 1.398–4.586 s (H200); fine-tuning 1.698–2.271 s (L40S).

El entrenamiento en GPU no es determinista (no se usó --deterministic). Por eso, en otro
cluster, los valores de cada semilla no van a ser idénticos. Lo que se espera es que la media
de las 5 semillas quede cerca de 0,8967 en test, dentro de la variación entre semillas.
