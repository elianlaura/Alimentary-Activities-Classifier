# A01: resultados e interpretación del factorial controlado

Revisión del 30 de noviembre de 2026. Fuentes: `aggregate.csv`, `per_seed.csv`, `comparisons.json`, `compute_cost.json`, contratos y predicciones de cada ejecución. Los resultados históricos no se mezclan con este estudio.

## Estado y protocolo

Slurm registra las cinco tareas de `197826` y el análisis `197827` como `COMPLETED`, todas con salida `0:0`. Hay 40 entrenamientos supervisados y cinco preentrenamientos. Cada condición utiliza las semillas 30–34 y los mismos 29 participantes de test, con 48.452 ventanas. El split completo es 55/10/29, no 60/10/29.

El presupuesto estándar es de 36.000 actualizaciones (50 épocas) y el extendido de 144.000 (200 épocas), sin parada temprana. La selección se basa exclusivamente en la mejor balanced accuracy de validación. La normalización se calcula con train; la aumentación se aplica en unidades físicas antes de normalizar. Cada semilla comparte un único encoder preentrenado entre E5–E8.

## Métricas de test

Media ± desviación estándar muestral entre cinco semillas. Todas las métricas de esta tabla están expresadas en porcentaje. Los minutos son el tiempo medio de entrenamiento supervisado por semilla, incluida validación y guardado de checkpoints.

| ID | Condición | Balanced accuracy | Macro-F1 | Weighted-F1 | mAP | Minutos |
|---|---|---:|---:|---:|---:|---:|
| E1 | SCR | 86,90 ± 0,74 | 77,19 ± 1,36 | 90,83 ± 0,78 | 88,90 ± 0,66 | 16,65 |
| E2 | SCR + Aug | 89,29 ± 1,52 | 80,44 ± 2,06 | 92,24 ± 1,02 | 91,70 ± 1,18 | 23,62 |
| E3 | SCR + Ext | 87,47 ± 0,67 | 76,63 ± 1,00 | 90,43 ± 0,50 | 89,30 ± 1,05 | 66,44 |
| E4 | SCR + Aug + Ext | 90,12 ± 0,68 | 82,33 ± 1,25 | 93,17 ± 0,57 | 92,93 ± 0,75 | 94,78 |
| E5 | DPT | 86,68 ± 1,05 | 77,67 ± 2,63 | 91,13 ± 1,45 | 89,23 ± 1,06 | 16,67 |
| E6 | DPT + Aug | 89,92 ± 0,92 | 81,85 ± 1,50 | 92,88 ± 0,68 | 92,69 ± 0,39 | 23,62 |
| E7 | DPT + Ext | 87,53 ± 1,28 | 78,86 ± 4,12 | 91,53 ± 2,17 | 90,03 ± 1,46 | 66,77 |
| E8 | DPT-AFT | 89,78 ± 1,13 | 81,93 ± 2,37 | 92,94 ± 1,16 | 92,90 ± 1,03 | 93,58 |

E4 tiene la mayor media observada en las cuatro métricas. Esto no establece superioridad estadística frente a todas las alternativas ni justifica seleccionarlo o ajustar hiperparámetros usando test.

## Comparación principal: contribución del preentrenamiento a DPT-AFT

E8 − E4 = **−0,34 puntos porcentuales**, IC del 95% **[−1,13; +0,25]**. El test pareado entre semillas da t(4)=−0,873, p=0,432; tras Holm, p=1,000.

Con aumentación y duración supervisada controladas, este estudio no demuestra una ventaja de DPT-AFT debida al preentrenamiento sintético. El intervalo incluye cero: no demuestra equivalencia ni que el preentrenamiento perjudique el rendimiento.

## Efectos promedio e interacciones

| Efecto | Cambio de BA (pp) | IC 95% por sujetos | p de t-test con Holm |
|---|---:|---:|---:|
| Preentrenamiento | +0,03 | [−0,33; +0,39] | 1,000 |
| Aumentación | +2,64 | [+2,09; +3,23] | 0,000628 |
| Duración extendida | +0,53 | [+0,11; +0,99] | 1,000 |
| Preentrenamiento × aumentación | +0,22 | [−0,74; +1,03] | 1,000 |
| Preentrenamiento × duración | −0,35 | [−0,99; +0,27] | 1,000 |
| Aumentación × duración | −0,37 | [−1,23; +0,35] | 1,000 |
| Interacción triple | −1,26 | [−2,51; +0,01] | 1,000 |

La aumentación aporta la evidencia más consistente: mejora la BA en los cuatro contrastes simples, entre +2,25 y +3,25 pp, y todos sus intervalos por sujetos excluyen cero. El efecto promedio también es significativo en el análisis complementario entre semillas. Dos contrastes simples sobreviven a Holm: E4−E3 (p=0,0399) y E6−E5 (p=0,0241).

La extensión del entrenamiento tiene un beneficio promedio pequeño. Su intervalo por sujetos excluye cero, pero el t-test entre semillas no lo respalda (p sin ajustar=0,107). E8−E6 es −0,14 pp, IC [−0,74; +0,48]: cuadruplicar el presupuesto en DPT con aumentación no ofrece una mejora clara.

El preentrenamiento no presenta un efecto promedio claro. E6−E2 sí arroja +0,63 pp, IC [+0,03; +1,21], pero es un intervalo marginal, sin corrección por multiplicidad, condicionado a estas cinco semillas; el t-test correspondiente da p=0,419 antes de Holm. No basta para afirmar un beneficio general o una complementariedad robusta.

Ninguna interacción tiene un intervalo que excluya cero. No hay evidencia suficiente para clasificar la relación entre preentrenamiento y aumentación como complementaria, redundante o antagónica. En particular, la interacción triple se aproxima a cero en su extremo superior y no debe redondearse como si fuera concluyente.

## Qué representan los intervalos

Se utilizan 20.000 remuestreos pareados de participantes. En cada remuestreo se conservan todas las ventanas de cada sujeto seleccionado y se aplican las mismas multiplicidades a todas las configuraciones y semillas. Primero se calcula BA con los conteos de clases agrupados dentro de cada semilla; después se promedian las diferencias entre las cinco semillas.

Los intervalos cuantifican incertidumbre por muestreo de participantes, condicionada a las semillas entrenadas. No son intervalos de incertidumbre conjunta por participantes y semillas. La desviación estándar de las métricas describe variabilidad entre semillas. Los t-tests son complementarios, con cuatro grados de libertad y corrección de Holm para los 19 contrastes planificados. Los intervalos bootstrap son puntuales del 95%, no intervalos simultáneos corregidos por multiplicidad.

## Coste computacional

- Entrenamiento supervisado de las 40 corridas: **33,51 GPU-horas**.
- Cinco preentrenamientos nuevos: **0,113 GPU-horas**, unos **6,75 minutos** en total; se reutilizan en E5–E8.
- Tiempo total reservado por los cinco workers de Slurm: **34,05 GPU-horas**; incluye arranque y otras tareas además del entrenamiento medido.
- Entrenamiento histórico de los dos generadores reutilizados: **18,14 GPU-horas**.
- Muestreo histórico del corpus: **2,28 GPU-horas**.

Los costes históricos no se incurrieron de nuevo en A01. El coste marginal del preentrenamiento es pequeño, pero este estudio no demuestra un beneficio downstream promedio ni en la comparación principal que lo justifique por rendimiento. La amortización del generador depende de su reutilización; no se midieron energía ni FLOPs.

## Alcance científico y respuesta a los revisores

La conclusión defendible es que **la aumentación supervisada explica la mejora más consistente bajo este protocolo; no se demuestra una contribución adicional del preentrenamiento sintético al controlar aumentación y presupuesto**. El entrenamiento extendido ofrece una ganancia más modesta y menos consistente entre semillas.

Esto responde al problema de confusión experimental, aunque no confirma la interpretación favorable al preentrenamiento de los resultados históricos. La conclusión se limita al generador PaD-TS con atención, al corpus fijo de 13.096 ventanas, a 20 épocas/1.040 actualizaciones de reconstrucción y a un split de participantes. No refuta otras variantes de difusión, otros corpus o presupuestos de preentrenamiento. No deben elegirse nuevos hiperparámetros usando estos resultados de test.

Los datos por clase, las 40 métricas individuales y todos los contrastes están en `aggregate.csv`, `per_seed.csv` y `comparisons.csv`. Las figuras y tablas LaTeX están en este mismo directorio. La verificación posterior se registra en `verification_2026-11-30.json`.
