# SCR: CABiGRU 1 entrenado desde cero (sin preentrenamiento)

Origen: deo_runs_r1_02_attention_ablation/screen_scratch/finetune/deo_dedup/scratch_cabigru
(jobs 29813, 29815, 29816, 29817 y 29818). En done.json, "pretrained" es "none".

Cada carpeta seedNN tiene:
- predictions_test.npz: predicciones en test del modelo de la mejor época;
- metrics_test.json: métricas de test;
- done.json: configuración del entrenamiento y balanced accuracy de val y test.

Balanced accuracy de test por semilla: 30 = 0,8691; 31 = 0,8541; 32 = 0,8685; 33 = 0,8761; 34 = 0,8556.
Media ± desv. est. = 0,8647 ± 0,0095.
