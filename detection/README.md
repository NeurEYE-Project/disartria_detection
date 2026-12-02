# NeurEYE: primera implementación de detección de disartria

Un sistema reproducible de investigación para clasificar grabaciones de un paciente de aproximadamente 10 segundos. Usa XLS-R-300M congelado, capa 12, pooling temporal de media y desviación estándar y regresión logística con regularización L2.

El paquete contiene código para preparar datos, extraer características, entrenar, evaluar y predecir. **No incluye un clasificador clínico entrenado ni una precisión prometida.** Los pesos genéricos del encoder se descargan desde Hugging Face al ejecutar por primera vez la extracción; aún necesitan el clasificador supervisado entrenado con sus datos.

## 1. Instalación en el Mac

Descomprima el paquete, abra una terminal en `neureye_dysarthria` y active su venv. Es compatible con el entorno del proyecto; los requisitos fijan Transformers a la serie 4 para reducir cambios de API.

```bash
python -m pip install -r requirements.txt
```

FFmpeg y ffprobe deben estar instalados:

```bash
brew install ffmpeg
```

La primera extracción descarga un modelo de unos 300 millones de parámetros, del orden de 1,2 GB de pesos. Se utiliza una muestra por pasada para contener la memoria. `--device auto` selecciona CUDA, MPS o CPU, en ese orden. En el Mac puede usar `--device mps`; si su versión de PyTorch presenta una operación no soportada, utilice `--device cpu`.

No requiere GPU para ajustar la regresión logística. La extracción neuronal es la parte costosa y se guarda en caché. No se ha medido aquí la latencia de XLS-R-300M en su Mac.

## 2. Preparar los datos que ya ha descargado

### Opción A: TORGO de Hugging Face exportado por el descargador anterior

Desde esta carpeta, ajuste la ruta al lugar donde guardó `datasets`:

```bash
python dysarthria.py prepare \
  --manifest ../datasets/torgo_huggingface/metadata.csv \
  --output work/data
```

Si los datasets están dentro de la carpeta actual, use `datasets/...` en lugar de `../datasets/...`.

El CSV del descargador anterior ya contiene `audio_path`, `speaker_id`, `original_corpus`, `dysarthria_label` y otros metadatos. El programa resuelve rutas relativas a la carpeta del CSV.

### Opción B: dataset unificado

```bash
python dysarthria.py prepare \
  --manifest ../dataset_management/neureye_data/merged/binary.csv \
  --output work/data
```

Use solo una de estas opciones por ejecución. `--audio-root` permite señalar otra base para las rutas relativas. La salida no puede existir previamente, para conservar los resultados anteriores.

Esquema mínimo de un CSV propio:

```csv
audio_path,speaker_id,original_corpus,dysarthria_label,label_basis,language
paciente_01.wav,P01,NEUREYE,1,Valoración profesional documentada,es
control_01.wav,C01,NEUREYE,0,Valoración profesional documentada,es
```

Estas filas son ilustrativas; necesita más pacientes independientes. Para las fuentes distintas de TORGO, se exige una descripción del fundamento de la etiqueta. Las filas sin `dysarthria_label=0/1` se omiten y se registran en `work/data/audit.json`. El programa no convierte Parkinson, ELA, ictus o inteligibilidad en disartria. Tampoco utiliza las transcripciones para clasificar.

Si existe `eligible_binary`, solo admite los casos elegibles. Si existen particiones `test`, se conservan como prueba final. `train` y `validation` se usan conjuntamente para el desarrollo con validación cruzada anidada; la división externa `test` sigue totalmente apartada.

El programa selecciona un micrófono por emisión cuando hay `recording_group_id`, dando preferencia a diadema. Todas las sesiones de una persona mantienen la misma identidad. Este primer protocolo exige etiqueta binaria consistente por hablante; un estudio longitudinal con cambios de etiqueta necesita otro diseño.

Para una prueba de funcionamiento más corta, puede limitar grabaciones por paciente con `--max-per-speaker 30`. No lo use para comparar resultados con una ejecución completa sin documentarlo.

## 3. Extraer características

```bash
python dysarthria.py extract \
  --manifest work/data/manifest.jsonl \
  --output work/features.npz \
  --cache work/cache \
  --device auto
```

Configuración predeterminada:

- Encoder `facebook/wav2vec2-xls-r-300m`, revisión fijada al resolver la primera carga.
- Capa transformer 12: `hidden_states[12]`, siendo el índice cero la salida previa a las capas transformer.
- Pooling de media y desviación estándar: 2.048 valores en el modelo de producción.
- Una ventana central de hasta 10 segundos por archivo. Si es más corto, usa su duración real, sin repetir ni rellenar.
- Mínimo de dos segundos; los archivos más breves se omiten con un motivo en el informe.
- WAV/MP3/M4A/FLAC y otros formatos que pueda decodificar FFmpeg; selección explícita del canal cero, remuestreo a 16 kHz.
- No se eliminan pausas, no se aplica reducción de ruido ni se concatenan palabras aisladas de pacientes diferentes.
- El procesador de XLS-R sí realiza la normalización de onda esperada por el modelo preentrenado; no conserva la amplitud absoluta como biomarcador calibrado.

Opciones útiles:

```bash
# Mayor correspondencia con el escenario de muestras cercanas a diez segundos:
python dysarthria.py extract \
  --manifest work/data/manifest.jsonl \
  --output work/features_8s.npz \
  --cache work/cache \
  --min-seconds 8 --device auto
```

```bash
# Ablación más próxima al pooling de media usado en parte de la literatura:
python dysarthria.py extract \
  --manifest work/data/manifest.jsonl \
  --output work/features_mean.npz \
  --cache work/cache \
  --pooling mean --device auto
```

La selección entre variantes debe hacerse en desarrollo, sin comparar y escoger la mejor en el test final. No todos los participantes tienen necesariamente suficientes frases largas; revisar `features.audit.json` es imprescindible para interpretar qué población quedó representada.

La caché depende de la revisión del modelo, el preprocesamiento y la señal exacta de la ventana. Cambiar una etiqueta no necesita volver a calcular el embedding, pero sí volver a generar el archivo de características con los metadatos correctos y reentrenar.

La extracción detecta duplicados de ventana y une los grupos de hablante antes de seleccionar una copia. Los hashes del archivo también conectan versiones de una misma entrada. Los duplicados acústicos aproximados —recortes desplazados, ruido añadido, versiones transformadas— requieren auditoría adicional. Las sesiones y micrófonos con identidad conocida permanecen agrupados aunque sus hashes difieran.

## 4. Entrenar y evaluar

```bash
python dysarthria.py train \
  --features work/features.npz \
  --output runs/xlsr_v1 \
  --folds 5 --inner-folds 3 \
  --target-sensitivity 0.90
```

Requiere al menos tres grupos independientes por clase para realizar el esquema anidado. TORGO completo tiene 15 participantes: muchas grabaciones no equivalen a muchos pacientes.

Funcionamiento:

1. Se separan las entradas marcadas como `test`, si existen.
2. En desarrollo se realizan hasta cinco particiones externas por grupos independientes, con ambas clases.
3. En cada entrenamiento externo, una validación interna elige `C` entre 0,01, 0,1 y 1 usando AUROC ponderada por paciente.
4. Las predicciones internas fuera de entrenamiento eligen un umbral que maximiza especificidad sujeto a sensibilidad de al menos 0,90 en esas predicciones.
5. Se ajustan normalización y clasificador exclusivamente con los datos de entrenamiento de esa partición y se evalúa la partición externa.
6. Se seleccionan parámetros para el modelo final con validación interna sobre todo el desarrollo; después se ajusta con todo el desarrollo.
7. Si existe test separado, se evalúa una sola vez con el modelo y umbral ya fijados.

El objetivo de sensibilidad 0,90 **no garantiza** esa sensibilidad en pacientes nuevos. Puede obtenerse baja especificidad si los datos no permiten una buena separación. El reporte permite comprobarlo.

Los pesos dan el mismo total a cada paciente y equilibran las clases por número de pacientes en el ajuste. Así, un participante con mil palabras no domina a otro con veinte. El escalador recibe los mismos pesos y se ajusta dentro de cada partición. No se añade duración, identidad del hablante, enfermedad, corpus ni contenido de la frase al vector del clasificador.

Para reservar un corpus entero con etiquetas pertinentes:

```bash
python dysarthria.py train \
  --features work/features.npz \
  --output runs/external_validation \
  --holdout-corpus NEUREYE
```

Si un hablante o un audio exacto aparece a la vez en desarrollo y test, el programa falla para que se resuelva la fuga. El grafo de grupos ya debe reflejar una auditoría correcta de identidades entre corpus.

## 5. Archivos de resultados

- `model.joblib`: clasificador, normalizador, umbral, revisión del encoder y metadatos del entrenamiento. No contiene los pesos completos de XLS-R.
- `evaluation.json`: validación anidada, test externo si existe, sensibilidad, especificidad, balanced accuracy, macro-F1, AUROC, Brier y matrices de confusión.
- `nested_predictions.csv`: una predicción externa por grabación de desarrollo, con hablante, duración y umbral de su partición.

Las métricas principales evalúan **grabaciones individuales**, ponderadas para que cada paciente contribuya el mismo total. Los intervalos del 95 % se estiman mediante bootstrap por grupos de pacientes; con pocos pacientes pueden ser muy amplios y no deben interpretarse como validación clínica.

También se informa por corpus, idioma y duración (menos de ocho segundos frente a ocho-diez segundos). Un subgrupo sin ambas clases no tiene AUROC calculable. Las matrices ponderadas pueden contener valores no enteros.

La agregación por paciente es un resultado secundario: promedia varias grabaciones. **No demuestra el rendimiento con una sola muestra de diez segundos.**

El score de la regresión logística no está calibrado como probabilidad de enfermedad en la población de NeurEYE. Los pesos de clase modifican el prior; Brier se informa como diagnóstico del modelo, no como certificado de calibración. Las predicciones OOF de la CV anidada proceden de modelos y umbrales de distintas particiones.

## 6. Analizar una grabación nueva

Después de entrenar:

```bash
python dysarthria.py predict \
  --model runs/xlsr_v1/model.joblib \
  --audio /ruta/paciente_10s.wav \
  --language es \
  --device auto \
  --output resultado.json
```

Devuelve `model_class` (0/1), nombre de clase, score, umbral, duración analizada, calidad básica y advertencias de dominio. `score_is_clinical_probability` y `clinical_validation` son falsos en esta primera versión.

Si el entrenamiento solo contiene inglés y se indica `--language es`, se comunica que la transferencia al español no se ha validado. El argumento de idioma es información proporcionada por el usuario; no se hace identificación automática del idioma.

Para integrarlo en un backend Python, también puede importar `Encoder`, `decode_audio`, `crop_audio` y `score` y mantener el encoder en memoria entre análisis. La CLI vuelve a cargarlo en cada llamada y mide ese tiempo en `elapsed_seconds_including_model_load`.

## 7. Protocolo de grabación propuesto para el pilotaje

Grabe al paciente solo, aproximadamente 10 segundos, con una frase o habla continua de contenido neutro, distancia estable a la tableta y ambiente razonablemente silencioso. Mantenga condiciones equivalentes para positivos y controles. Evite que el fisioterapeuta o una televisión hablen simultáneamente.

La primera versión no realiza diarización ni verifica de forma fiable que el contenido sea voz humana. Rechaza cero digital, archivos inválidos y duración insuficiente; informa de posible saturación. Ruido no nulo puede superar esas comprobaciones, por lo que se necesita revisión de calidad o un módulo específico antes del despliegue.

Este es un protocolo inicial de ingeniería, no una prueba clínica validada. No se debe interpretar una salida negativa como descarte de disartria. Para población pediátrica hace falta validación específica con niños.

TORGO contiene muchas palabras aisladas de menos de diez segundos. Por ello no se debe afirmar rendimiento en diez segundos por el mero hecho de que el sistema acepte esa duración. Una evaluación apropiada reserva grabaciones reales de ocho-diez segundos, de pacientes nuevos y en español, capturadas con el equipamiento objetivo.

## 8. Pruebas y alcance de validación

```bash
python -m unittest discover -s tests -v
```

Incluye pruebas de audio real mediante FFmpeg, recorte temporal, conservación de muestras cortas, ausencia de etiquetas inventadas, grupos de pacientes, hashes, pesos, selección de umbral, normalización sin fuga y entrenamiento anidado con test separado. También ejecuta un transformer Wav2Vec2 pequeño con pesos aleatorios locales para verificar la extracción neuronal y la interfaz de predicción sin descargar pesos de gran tamaño.

Los pesos aleatorios de esa prueba **no son el modelo propuesto** y no se distribuye ningún artefacto entrenado con señales sintéticas. Las métricas sintéticas sirven para comprobar el código y no predicen resultados clínicos. No se ha entrenado ni evaluado XLS-R-300M con su colección real en esta entrega.

La revisión bibliográfica y la justificación de las decisiones están en `LITERATURA_Y_DISENO.md`.
