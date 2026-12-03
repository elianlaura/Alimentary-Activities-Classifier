# Resultados originales de I2-S: CABiGRU 2 con la receta A2 (cluster abaporu)

CABiGRU 2 = F1+F5: front-end con Conv1D kernel 5, 64 y 128 filtros, BatchNorm y GELU; un solo
Dropout 0,2 y sin L2; decoder renovado (Conv1D kernel 5 + BatchNorm). Preentrenado con el corpus
nbh_full_x1 y fine-tuning A2 (200 épocas, parada por val BA, aumentación fuerte).

Cada carpeta seedNN tiene:
- pretrain_done.json y pretrain_history.csv: preentrenamiento del autoencoder (ronda I, GPU H200).
- done.json, history.csv, metrics_{train,val,test}.json: fine-tuning (job 30706, GPU L40S).

Balanced accuracy por semilla:

| semilla | train | val | test | época elegida en preentrenamiento | mejor época en fine-tuning |
|---|---|---|---|---|---|
| 30 | 0,9665 | 0,9360 | 0,9136 | 178 de 198 | 96 de 116 |
| 31 | 0,9634 | 0,9313 | 0,9211 | 201 de 221 | 64 de 84 |
| 32 | 0,9574 | 0,9320 | 0,9209 | 215 de 235 | 54 de 74 |
| 33 | 0,9586 | 0,9321 | 0,9159 | 61 de 81 | 51 de 71 |
| 34 | 0,9642 | 0,9336 | 0,9142 | 896 de 916 | 89 de 109 |
| media ± desv. est. | 0,9620 ± 0,0039 | 0,9330 ± 0,0019 | 0,9172 ± 0,0036 | | |

Tiempos medidos: preentrenamiento 436–4.828 s (H200); fine-tuning 1.748–2.898 s (L40S).
Memoria máxima del fine-tuning: 9,3 GB.

No hay resultado de referencia para CABiGRU 2 con el corpus diff_gru_x1 (el corpus de A2):
esa combinación no se corrió en el cluster original.
