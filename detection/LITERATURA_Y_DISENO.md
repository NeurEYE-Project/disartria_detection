# Selección del método para NeurEYE

Revisión realizada el 29 de noviembre de 2026. Objetivo: clasificación binaria de disartria mediante una grabación individual de aproximadamente diez segundos, procesada en diferido. Se priorizan fuentes primarias y se distinguen detección binaria, gravedad y reconocimiento de palabras.

## Decisión

La primera implementación combina **XLS-R-300M congelado, capa 12, pooling temporal y regresión logística regularizada**. Se entrena solo el clasificador; el encoder aporta representaciones de voz aprendidas previamente. Es una elección para las condiciones actuales de NeurEYE, no una afirmación de que XLS-R sea superior a HuBERT o WavLM en todos los estudios.

## Evidencia revisada

| Trabajo | Evidencia pertinente | Consecuencia para esta implementación |
|---|---|---|
| Javanmardi, Kadiri y Alku, *Speech Communication* 158, 103047 (2024). DOI: [10.1016/j.specom.2024.103047](https://doi.org/10.1016/j.specom.2024.103047). [Portal de los autores](https://research.aalto.fi/en/publications/pre-trained-models-for-detection-and-severity-level-classificatio/). | Compara wav2vec2 y HuBERT con MFCC, openSMILE y eGeMAPS en TORGO y UA-Speech; usa SVM y CNN. Las representaciones preentrenadas mejoran los baselines; HuBERT destaca en esas condiciones. | Justifica el diseño de extractor neuronal preentrenado más clasificador supervisado. No implica que el mejor modelo de un corpus inglés sea el mejor para NeurEYE. |
| Javanmardi, Kadiri y Alku, *IEEE JBHI* 28(8), 4951–4962 (2024). DOI: [10.1109/JBHI.2024.3392829](https://doi.org/10.1109/JBHI.2024.3392829). [PDF de los autores](https://acris.aalto.fi/ws/portalfiles/portal/154649314/Exploring_the_Impact_of_Fine-Tuning_the_Wav2vec2_Model_in_Database-Independent_Detection_of_Dysarthric_Speech.pdf). | Estudia wav2vec2 más SVM en escenarios entre bases de datos, tanto dentro de un idioma como entre idiomas. Encuentra mejoras con fine-tuning respecto al extractor no adaptado. | El fine-tuning es una segunda etapa razonable; la evaluación externa es necesaria para comprobar transferencia de micrófono, hablantes e idioma. |
| Sapkota et al., *Speech Communication* 175, 103326 (2025). DOI: [10.1016/j.specom.2025.103326](https://doi.org/10.1016/j.specom.2025.103326). [Artículo](https://www.sciencedirect.com/science/article/pii/S0167639325001414). | Analiza capas de modelos SSL para gravedad con pacientes separados en TORGO; estudia reducción de dimensión y combinación con rasgos acústicos. Su objetivo es gravedad, no esta detección binaria. | La elección de capa y representación importa. No se debe utilizar una precisión de gravedad como estimación de detección binaria ni asumir que más dimensiones siempre ayudan. |
| Hernandez et al., *Adapting Self-Supervised Speech Representations for Cross-lingual Dysarthria Detection in Parkinson's Disease* (2026). [arXiv:2603.22225, texto v1 consultado](https://arxiv.org/html/2603.22225v1). [Código de los autores](https://github.com/abnerLing/language-shift-dysarthria). | Usa HuBERT, WavLM y XLS-R con regresión logística; para XLS-R extrae la capa 12. Evalúa DDK breve en checo, alemán y español y propone adaptación por centroides de controles. La clasificación del experimento separa cohortes Parkinson/control. | Apoya una línea base congelada y simple, con atención explícita al idioma. Sus resultados no validan automáticamente conversación de diez segundos, otras etiologías ni diagnóstico específico de disartria. |
| Babu et al., *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale* (2021/2022). [arXiv:2111.09296](https://arxiv.org/abs/2111.09296). [Checkpoint oficial](https://huggingface.co/facebook/wav2vec2-xls-r-300m). | Preentrenamiento multilingüe de representaciones de voz. El checkpoint admite audio a 16 kHz y necesita adaptación a tareas posteriores. | Es un punto de partida adecuado para estudiar transferencia al español; por sí solo no detecta disartria ni garantiza independencia del idioma. |

Se consultaron resúmenes y materiales publicados por autores/editoriales, el texto disponible del trabajo de 2026, su código de extracción, el artículo completo de JBHI y la documentación del checkpoint. No se presenta esta búsqueda como una revisión sistemática exhaustiva.

## Alternativas consideradas

**MFCC/eGeMAPS más SVM.** Es una alternativa útil, relativamente ligera y con rasgos que pueden relacionarse con subsistemas del habla. La evidencia comparativa de 2024 favorece estudiar embeddings SSL. Queda como baseline recomendado para una comparación posterior, no implementado en este primer paquete.

**HuBERT/WavLM congelados más SVM o regresión logística.** Son candidatos muy sólidos, especialmente HuBERT en los estudios revisados de TORGO y gravedad. Se elige XLS-R como primera opción por el destino multilingüe del proyecto y la correspondencia con un protocolo reciente. Esto es una decisión de diseño y deberá contrastarse con los datos de NeurEYE.

**Fine-tuning completo o parcial.** Tiene evidencia favorable en evaluación entre corpus. Se pospone para contar primero con una línea base reproducible y una cohorte mayor y bien etiquetada. Descongelar millones de parámetros con unas decenas de participantes puede aumentar el riesgo de sobreajuste; esa es una consideración de diseño, no una demostración de que el fine-tuning vaya a empeorar en nuestro caso.

**CNN/LSTM entrenadas desde cero.** No son la primera elección con los participantes actualmente disponibles. La gran cantidad de archivos de TORGO no equivale a diversidad suficiente de voces. Un entrenamiento desde cero necesitaría justificar que aprende rasgos pertinentes y no las peculiaridades de unos pocos pacientes.

**Adaptación por centroides de idioma (language shift).** Es prometedora para estudiar transferencia y no requiere reajustar el encoder. No se implementa por defecto: exige controles pertinentes del idioma objetivo, estimación dentro de cada partición y tareas comparables. El trabajo revisado se centra en DDK; aplicarlo sin verificar a habla libre sería otra hipótesis experimental. No se usa ningún audio de test para estimar centroides.

## Configuración concreta y relación con la literatura

1. Se decodifica un único canal y se remuestrea a 16 kHz.
2. Se selecciona una ventana central de hasta diez segundos. No se sintetizan diez segundos mediante repetición de palabras cortas.
3. Se extrae la capa 12 de XLS-R-300M con todos sus pesos congelados.
4. Se calcula media y desviación estándar de cada dimensión a lo largo del tiempo: 2.048 características. El pooling de media sola está disponible como ablación.
5. Se estandarizan características usando exclusivamente el entrenamiento de cada partición.
6. Se ajusta regresión logística L2, equilibrando el peso por participante y clase.
7. Se seleccionan regularización y umbral mediante validación interna por grupos.
8. Se evalúan grabaciones individuales de pacientes externos a esa selección.

La capa 12 y la familia encoder congelado más regresión logística siguen la línea del artículo de 2026. El pooling media+desviación, la ventana de diez segundos, la ponderación por paciente y el protocolo de evaluación son decisiones de este prototipo. **No es una reproducción exacta de sus experimentos ni de sus resultados.** La dimensión adicional del pooling requiere comprobarse en desarrollo frente a la media sola.

El clasificador no usa transcripciones, palabras que mencionen diagnósticos, identidad del hablante, etiología, corpus ni idioma como características de entrada. Esas variables se conservan para agrupar y auditar. Los embeddings pueden seguir codificando estos factores; omitirlos como columnas no elimina por sí solo sus efectos.

## Qué significa «detectar con diez segundos»

El formato de entrada admite una muestra real de diez segundos y se limita a esa cantidad por predicción. Eso es una propiedad de implementación, no evidencia de sensibilidad o especificidad suficientes.

En el trabajo de 2026 las DDK suelen ser breves; esa proximidad de duración no permite extrapolar sin más a una conversación de diez segundos. La tarea, los sonidos producidos, el ruido, el idioma y la etiología importan.

En nuestra colección inicial TORGO contiene numerosas palabras cortas. Para no perder todo ese material, el modo inicial acepta grabaciones originales de dos a diez segundos y reporta sus métricas separadas. Una evaluación ajustada al objetivo debe repetir el estudio con `--min-seconds 8`, preferiblemente con grabaciones nuevas del protocolo real. Si ese filtro deja muy pocos pacientes o clases, el problema no se resuelve rellenando con silencio o duplicando sonidos.

La salida puede apoyar un estudio de cribado. Una muestra corta negativa no descarta clínicamente una alteración del habla. La medición del grado y del subtipo requiere otras etiquetas y no forma parte de este primer clasificador binario.

## Diseño de evaluación

La unidad que determina independencia es el paciente, conectando además duplicados exactos y grupos declarados. Los micrófonos y sesiones no se reparten entre entrenamiento y prueba.

La validación anidada evita escoger parámetros o umbral mirando el resultado externo. Los normalizadores se ajustan de nuevo dentro de cada entrenamiento. No se hace selección de características, PCA o aprendizaje de representaciones sobre los pacientes de test.

La métrica principal se calcula por grabación individual y pondera por igual la contribución total de cada paciente. Esto se acerca a la pregunta «¿qué ocurre con una muestra corta de un paciente nuevo?» sin dejar que una persona con más archivos domine el resultado. No sustituye una evaluación prospectiva con una muestra predefinida por participante.

Se calculan sensibilidad, especificidad, balanced accuracy, macro-F1, AUROC, Brier y matrices de confusión. Los intervalos se estiman por bootstrap de grupos, con el número de pacientes indicado. La agregación de varias grabaciones de un paciente se reporta solo como análisis secundario.

El objetivo de sensibilidad 0,90 orienta la selección de umbral dentro del desarrollo; no se presenta como resultado alcanzado. Deben valorarse conjuntamente los falsos positivos y negativos. La probabilidad logística se expone como score y no como riesgo clínico calibrado.

## Ruta posterior con mayor valor para NeurEYE

- Incorporar etiquetas de disartria verificadas en español, con controles del mismo protocolo y, cuando proceda, pacientes neurológicos sin disartria.
- Mantener el conjunto propio de pacientes nuevos fuera de las decisiones de arquitectura y parámetros.
- Evaluar de forma específica niños si esa es una población objetivo; no asumir transferencia desde adultos.
- Comparar XLS-R congelado con HuBERT/WavLM y un baseline acústico, usando las mismas particiones y muestras.
- Estudiar ajuste parcial del encoder cuando el número y diversidad de pacientes lo permitan.
- Evaluar adaptación por idioma solo con controles de desarrollo y una hipótesis de tarea clara.
- Medir latencia en el Mac y en el servidor objetivo; mantener el encoder cargado si se analiza una sucesión de muestras.

No se ha ejecutado un entrenamiento clínico con los datasets del usuario en esta entrega. Se proporciona el protocolo y el software para realizarlo, junto con verificaciones funcionales independientes de los resultados médicos.
