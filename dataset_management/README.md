# Fusión de datasets de habla para NeurEYE

Un script Python para reunir las cinco fuentes iniciales, Speech Accessibility Project (SAP) y NeuroVoz. Construye audio normalizado, un catálogo común y manifiestos por tarea. No entrena un clasificador y no contiene grabaciones de pacientes.

## 1. Requisitos

- Python 3.10 o posterior.
- FFmpeg y ffprobe disponibles en `PATH`.
- Espacio para conservar originales y una copia normalizada del audio único.
- Para la fusión local **no necesita instalar paquetes Python**.

Instalación de FFmpeg:

```bash
# macOS con Homebrew
brew install ffmpeg
```

```bash
# Ubuntu / Debian
sudo apt-get update
sudo apt-get install ffmpeg
```

En Windows, instale FFmpeg y añada su carpeta `bin` a PATH. Después compruebe:

```bash
python --version
ffmpeg -version
ffprobe -version
```

En sistemas donde el intérprete se llama `python3`, sustituya `python` por `python3` en los comandos. No requiere GPU.

## 2. Crear el área de trabajo

Descomprima el ZIP y abra una terminal en la carpeta `neureye_dataset_merger`:

```bash
python merge_datasets.py init --workspace neureye_data
```

Se crean `neureye_data/config.json`, las carpetas `raw` y dos plantillas CSV. Las rutas de configuración son relativas a la ubicación de `config.json`, no al directorio desde el que lance Python. También se aceptan rutas absolutas.

| Carpeta dentro de `neureye_data/raw/` | Qué debe contener, ya descomprimido |
|---|---|
| `torgo_pranay/` | Distribución TORGO de Pranay, con carpetas `F_Con`, `F_Dys`, `M_Con`, `M_Dys`. |
| `torgo_pooja/` | Distribución de Pooja, incluido `data_with_path.csv` si lo tiene. |
| `torgo_hungund/` | Distribución de Hungund; se admite la carpeta interior `torgo_data`. |
| `s_diverse/` | `data/s-diverse.tsv` y los segmentos de audio. La estructura recomendada es `data/audio/ENFERMEDAD/Sample_ID.wav`. |
| `parkinson_tabular/` | `Parkinsson disease.csv` o tabla UCI equivalente con columnas `name` y `status`. |
| `sap/` | Distribución autorizada de SAP, con audios y JSON por participante. Se admite un árbol separado `metadata/Train/` si está dentro de esta raíz. |
| `neurovoz/` | Audios autorizados `HC_TAREA_ID.wav` / `PD_TAREA_ID.wav` y, si están disponibles, `metadata_hc.csv`, `metadata_pd.csv` y transcripciones. |

Los importadores exploran recursivamente estas raíces. No necesita aplanar ni renombrar los archivos.

SAP y NeuroVoz deben descargarse por las vías autorizadas de sus responsables. El programa no intenta eludir su acceso ni incluye credenciales. **El adaptador no garantiza que una versión futura de la distribución mantenga exactamente el mismo formato**: se conserva un importador CSV explícito para esos casos.

### Descarga opcional de las fuentes públicas

Puede descargar y descomprimir manualmente las cuatro distribuciones Kaggle. Como alternativa, instale las dependencias opcionales y configure la autenticación de Kaggle en su equipo:

```bash
python -m pip install -r requirements.txt
python merge_datasets.py download-public --raw neureye_data/raw
```

Este comando descarga las cuatro fuentes Kaggle y el TSV de S-DiverSe. **No descarga SAP ni NeuroVoz.** Nunca se ejecuta implícitamente al fusionar. Las carpetas no vacías se conservan sin descargarlas de nuevo; eso no certifica que una descarga manual anterior esté completa. Si una descarga falló y dejó una carpeta parcial, retírela o renómbrela antes de reintentar, o complete su contenido manualmente.

Si Kaggle pide autenticación, siga [su documentación oficial](https://github.com/Kaggle/kaggle-api). Si falla una descarga, se indica cuál y puede descargarla manualmente desde su ficha. El acceso de un recurso puede cambiar.

### Obtener los segmentos de S-DiverSe

Si ya los tiene, basta con colocarlos bajo `raw/s_diverse/`: se buscan por `Sample_ID`. Si todavía no tiene los WAV:

```bash
python merge_datasets.py download-sdiverse \
  --tsv neureye_data/raw/s_diverse/data/s-diverse.tsv \
  --output neureye_data/raw/s_diverse/data/audio \
  --cache neureye_data/sdiverse_source_cache
```

Usa yt-dlp para obtener cada vídeo una vez y FFmpeg para extraer los intervalos. Requiere que su uso esté permitido. Algunos vídeos pueden haber desaparecido o requerir intervención; YouTube/yt-dlp pueden necesitar una actualización o componentes adicionales. Las descargas fallidas se registran en `download_errors.json`; los segmentos ya obtenidos se conservan. No descarga una duración fijada de todo el corpus ni promete disponibilidad de todos los vídeos.

La caché de vídeos debe estar **fuera de `raw/s_diverse/`**, para que no se interprete como segmentos del corpus. Se preserva el primer canal y se convierte a 16 kHz; no elimina silencios ni normaliza volumen.

## 3. Revisar la configuración

El archivo inicial incluye las siete fuentes. `require_all_sources: false` permite trabajar con las disponibles y registra las que faltan en `summary.json` e `issues.csv`. Use `true` si desea que el proceso falle cuando falte una fuente habilitada. Puede poner `enabled: false` en las que todavía no utilizará.

Configuración principal:

```json
{
  "output": "merged",
  "sample_rate": 16000,
  "workers": 4,
  "seed": 42,
  "split_fractions": [0.8, 0.1, 0.1],
  "require_all_sources": false,
  "annotations": null,
  "max_audio_seconds": 1800,
  "ffmpeg_timeout_seconds": 300
}
```

Este fragmento explica los parámetros; utilice el `config.json` completo generado por `init`, que también contiene `sources`.

- `output`: carpeta de salida nueva, separada de las fuentes. Si ya existe, el programa falla para conservar la ejecución anterior. Cambie el nombre para repetir, por ejemplo `merged_v2`.
- `sample_rate`: 16 kHz por defecto, mono PCM de 16 bits, sin cambios de volumen ni reducción de ruido.
- `workers`: número de archivos convertidos a la vez. Empiece por cuatro. El procesamiento se envía en lotes acotados, adecuados para colecciones grandes.
- `channel` por fuente: canal cero por defecto; si hay varios, selecciona explícitamente ese canal. No mezcla canales por promedio. Se registra la selección.
- `split_fractions`: entrenamiento, validación y prueba para grupos nuevos. Las particiones originales de SAP reconocidas se conservan.
- `max_audio_seconds`: rechaza archivos excesivamente largos; nunca guarda silenciosamente una truncación al límite.
- `version` por fuente: introduzca la versión real que descargó. `local-unspecified` indica que todavía no la ha documentado. El descargador del TSV guarda también el SHA del blob descargado.

## 4. Ejecutar la fusión

```bash
python merge_datasets.py merge --config neureye_data/config.json
```

El proceso lee los originales y escribe la salida. No modifica ni elimina las fuentes.

Si se interrumpe o falla, una marca `RUNNING` identifica la salida incompleta. Si ningún audio resulta utilizable, el comando termina con error y conserva los informes para revisar las causas. No implemente una reanudación copiando esa marca: para repetir, elija una nueva carpeta de salida. Solo una ejecución que llega al final crea `COMPLETE`.

## 5. Archivos generados

| Archivo o carpeta | Contenido |
|---|---|
| `audio/` | WAV únicos después de conversión, nombrados por hash. Varias fuentes pueden apuntar al mismo WAV. |
| `manifest_all.csv` y `.jsonl` | Todas las entradas de audio indexadas: copias, faltantes del TSV/JSON y errores de procesamiento. |
| `manifest.csv` y `.jsonl` | Una entrada canónica por señal normalizada disponible. Puede incluir muestras sin etiqueta clínica; no equivale a entrenamiento supervisado. |
| `binary.csv` y `.jsonl` | Solo señales utilizables con etiqueta binaria explícita y hablante identificado. Selecciona una vista por emisión cuando su identidad es conocida. |
| `severity.csv` y `.jsonl` | Casos positivos con gravedad y escala documentadas. Puede estar vacío y es un manifiesto de tarea independiente. |
| `intelligibility.csv` y `.jsonl` | Señales con etiqueta y escala de inteligibilidad. No implica gravedad clínica. |
| `parkinson_tabular.csv` | Tabla de Parkinson separada, con `eligible_binary=false`. No se transforma en audio ni en disartria. |
| `issues.csv` | Rutas inexistentes, etiquetas conflictivas, audios no decodificables, identidades no interpretables y otras incidencias. |
| `summary.json` | Cobertura de fuentes, recuentos, horas, duplicados y hablantes por clase/partición. |
| `config_used.json` | Copia de la configuración empleada. |
| `COMPLETE` | Marca de finalización correcta. |

`audio_path` es relativo a la raíz de salida. Si mueve **toda** la carpeta `merged`, las rutas normalizadas siguen funcionando. `source_path` conserva la ruta absoluta del archivo original y puede dejar de ser accesible en otra máquina. Los JSONL mantienen nulos y booleanos reales; los CSV representan los nulos como campos vacíos.

Las horas únicas son la duración de los archivos completos normalizados; no son horas de habla efectiva del paciente. Dos micrófonos con señales distintas cuentan como audio distinto en `manifest`, aunque compartan emisión. El manifiesto binario intenta elegir una vista por emisión conocida. El programa no realiza diarización, detección de habla, diagnóstico ni inspección humana.

## 6. Cómo se interpretan las etiquetas

| Fuente | Etiqueta binaria por defecto |
|---|---|
| TORGO y sus tres copias | 0/1 según el grupo del participante, comprobando contradicciones del CSV. |
| S-DiverSe | Desconocida. Conserva enfermedad e inteligibilidad. |
| SAP | Desconocida. Conserva etiología, transcripciones, anotaciones y metadatos originales. |
| NeuroVoz, incluidos HC y PD | Desconocida. Conserva el grupo original y los metadatos; no inventa un diagnóstico clínico de disartria a partir del nombre. |
| UCI/Kaggle Parkinson tabular | Desconocida para disartria; conserva 0/1 de Parkinson en tabla separada. |

Esto significa que, **sin anotaciones adicionales, `binary.csv` se nutrirá de TORGO**, aunque el catálogo integre el resto de audios. Aumentar el audio auxiliar no aumenta automáticamente el número de positivos o negativos clínicamente verificados.

Las puntuaciones SAP permanecen en `metadata_original`; se necesita una regla clínicamente justificada para convertirlas en objetivos comunes. UPDRS total, GRBAS e inteligibilidad no se traducen automáticamente a una gravedad homogénea de disartria.

### Añadir anotaciones clínicas

Copie `annotations.template.csv` a `annotations.csv`. Ejemplo ilustrativo —no es un diagnóstico de una persona real—:

```csv
original_corpus,speaker_id,source_sample_id,dysarthria_label,label_basis,clinical_severity,severity_scale,intelligibility_raw,intelligibility_scale
NEUROVOZ,3,,1,Valoración clínica documentada,leve,Escala empleada en el estudio,,
SAP,uuid-del-participante,,0,Valoración clínica documentada,,,,
```

Después configure:

```json
"annotations": "annotations.csv"
```

Reglas:

- Use los identificadores exactos de `manifest_all.csv`: `original_corpus`, `speaker_id` y, si corresponde, `source_sample_id`.
- NeuroVoz normaliza el número de participante: `0003` se representa como `3`. SAP convierte el identificador de participante a minúsculas. TORGO usa `F01`, `FC01`, etc.
- `source_sample_id` vacío aplica al hablante en esa fuente original. Si se rellena, aplica a esa muestra; una anotación de muestra tiene prioridad sobre la de hablante.
- `dysarthria_label` acepta `0`, `1` o vacío. `label_basis` es obligatorio.
- `clinical_severity` requiere `severity_scale`. El script conserva sus valores y no determina puntos de corte.
- No se aceptan anotaciones sin coincidencia ni contradicciones del mismo alcance. Si usa anotaciones específicas de una muestra repetida en varias copias, revise sus identificadores y el resultado de deduplicación.
- Las anotaciones se aplican durante una nueva fusión. Cambie `output` para conservar la ejecución previa.

## 7. Duplicados y particiones

Se calculan SHA-256 del archivo y de la señal normalizada. Tres copias idénticas generan una sola señal; `manifest_all` conserva su procedencia y referencia a la entrada canónica. Se recuperan metadatos faltantes de copias exactas solo cuando coinciden, por ejemplo una sesión omitida por una distribución.

Se unen componentes por hablante y por hashes **antes** de asignar particiones. Todas las sesiones y micrófonos de un participante permanecen juntos. Un duplicado exacto con etiquetas binarias opuestas se excluye del entrenamiento. Las discrepancias de gravedad o inteligibilidad entre copias se excluyen de esas tareas concretas sin inventar una equivalencia. Las contradicciones de partición original se marcan como `quarantine`, sin elegir silenciosamente una de ellas. Sin identidad de hablante no se asigna una muestra al entrenamiento supervisado.

Los grupos nuevos se distribuyen de forma determinista según la semilla, el corpus y las etiquetas disponibles. Las proporciones son aproximadas por grupos, no por archivos. Con pocos participantes no está garantizada la presencia de ambas clases en todos los subconjuntos; se advierte y se informa de los recuentos.

**Límite explícito:** no incorpora detección acústica aproximada de recortes o desplazamientos. Señales parecidas con hashes diferentes pueden ser versiones del mismo audio. Las variantes de TORGO se agrupan además por identidad de emisión cuando se conoce la sesión; donde falte, la agrupación por hablante sigue evitando cruces entre entrenamiento y prueba. Para una publicación, revise también duplicados aproximados entre fuentes y errores de identidad.

Las emisiones de TORGO con micrófonos simultáneos se mantienen disponibles en `manifest`; `binary` elige preferentemente diadema para la misma emisión conocida. S-DiverSe conserva la inteligibilidad original, codificada de 1=baja a 5=alta, y no trata los cortes de un mismo hablante como pacientes independientes.

Los archivos totalmente a cero se registran como errores; no se eliminan por sistema pausas largas, voz baja o habla poco inteligible. Estos rasgos pueden ser relevantes para el estudio.

## 8. Versiones con otro formato: importador CSV

Si su distribución SAP/NeuroVoz no coincide con el formato documentado, prepare un CSV con una fila por grabación y utilice el adaptador `csv`. La plantilla `generic.template.csv` incluye sus columnas. No es necesario cambiar el código:

```json
{
  "name": "sap_release_custom",
  "adapter": "csv",
  "corpus": "SAP",
  "root": "raw/sap",
  "metadata": "import.csv",
  "enabled": true,
  "version": "version-real-descargada",
  "language": "en",
  "license": "SAP data use agreement",
  "channel": 0
}
```

Sustituya la entrada SAP previa, para no indexar el mismo paquete dos veces. El CSV requiere `audio_path`, `speaker_id`, `sample_id`. Las rutas de audio se resuelven dentro de `root`. Otras columnas opcionales están en la plantilla; una etiqueta binaria explícita requiere `label_basis`. Las particiones válidas son train/dev/validation/test/test1/test2 y se normalizan.

El programa conserva metadatos originales por fila. No convierte automáticamente un esquema JSON desconocido ni adivina que un nombre de archivo es una identidad clínica.

## 9. Pruebas

Ejecute desde la carpeta del proyecto:

```bash
python -m unittest discover -s tests -v
```

Las pruebas usan señales sintéticas para comprobar, entre otros aspectos: los formatos TORGO, la diferencia entre `No` y una cadena verdadera de Python, resolución inequívoca de rutas, las siete fuentes en una ejecución, hashes, micrófonos, particiones oficiales, anotaciones clínicas, etiquetas contradictorias, canales, archivos dañados y ausencia de pacientes identificados.

Además se realizó una prueba con cuatro WAV reales de las tres distribuciones TORGO: produjo dos señales únicas y dos copias exactas descartadas. Los hashes se conservan en `real_torgo_smoke_result.json`, sin incluir los audios.

Se han validado los adaptadores SAP/NeuroVoz contra su documentación pública y con fixtures sintéticos; **no se ha ejecutado sobre las distribuciones restringidas completas**. El número final de muestras utilizables solo lo determinará la ejecución sobre sus descargas.

## 10. Fuentes consultadas y condiciones

- S-DiverSe: https://github.com/ferugit/s-diverse
- TORGO original: https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html
- Pooja: https://www.kaggle.com/datasets/poojag718/dysarthria-and-nondysarthria-speech-dataset
- Pranay: https://www.kaggle.com/datasets/pranaykoppula/torgo-audio
- Hungund: https://www.kaggle.com/datasets/iamhungundji/dysarthria-detection
- Parkinson tabular: https://www.kaggle.com/datasets/debasisdotcom/parkinson-disease-detection
- SAP y acceso: https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project
- Esquema SAP `Files`, `Filename`, `Prompt`, `Etiology`: https://github.com/speechaccessibility/SplitTrainTest/blob/main/new_split_code/reader.py
- Ejemplo sintético de `Contributor ID` y estructura Prompt: https://github.com/speechaccessibility/SplitTrainTest/blob/main/old_split_code/src/generate_fake_data.py
- NeuroVoz: https://zenodo.org/records/13647600
- Nombres y CSV de NeuroVoz: https://github.com/BYO-UPM/Neurovoz_Dababase/blob/main/audio_statistics.py

La licencia del código de los responsables no sustituye las condiciones de sus datos. El programa conserva una descripción de condiciones por fuente, pero no emite una licencia conjunta ni autoriza redistribución. El ZIP que recibe contiene código, documentación y pruebas; no contiene datos de esas colecciones.
