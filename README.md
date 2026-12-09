# Asistente inteligente de reglamentos de la UNALM

Proyecto final de Ciencia de Datos 2: sistema empresarial basado en **LLMs, RAG y AI Agents**.

**Integrantes:** 
- Rodrigo Mendoza
- Juliana Quispe
- Gianela Huazo

**Video de exposición:** [enlace al video]

## 1. Caso y problema

**Caso elegido: Educación.** Los reglamentos de una universidad son largos y difíciles de revisar. Este sistema permite consultar los reglamentos de la Universidad Nacional Agraria La Molina (UNALM) con preguntas en lenguaje natural, ver en qué documento y página está la respuesta, y pedirle a un agente que resuma documentos o genere reportes en PDF.

## 2. Documentos utilizados

Documentos públicos de la UNALM en PDF (5 documentos, 147 páginas):

| Archivo | Contenido | Páginas |
|---|---|---|
| Res_292_Reglamento_Estudiantes.pdf | Reglamento de Estudiantes | 18 |
| Reglamento_de_Tesis_UNALM_2025.pdf | Reglamento de Tesis (título profesional y grados avanzados) | 27 |
| RC-2020_0221.pdf | Reglamento del Programa de Apoyo al Estudiante | 27 |
| RC_2022_0211.pdf | Reglamento Institucional de Prácticas Preprofesionales | 29 |
| TR_N_0407-2024-CU-UNALM.pdf | Reglamento del Sistema de Enseñanza-Aprendizaje | 46 |

## 3. Arquitectura

```
Documentos PDF → limpieza y chunking → embeddings → ChromaDB
Pregunta → recuperación Top-k → contexto + prompt → LLM → respuesta con fuentes
Solicitud → agente → selección de herramienta → ejecución → resultado
```

| Componente | Implementación |
|---|---|
| LLM 1 | Gemini `gemini-3.5-flash-lite` (Google) |
| LLM 2 | Qwen `qwen/qwen3.8-27b` (vía Groq) |
| Embeddings A | `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones, similitud coseno) |
| Embeddings B | `intfloat/multilingual-e5-small` (384 dimensiones, similitud coseno) |
| Base vectorial | ChromaDB (vectores y metadatos de archivo y página) |
| RAG | Top-k = 10 (configuración final) |
| Agente | 3 herramientas: `consultar_reglamentos`, `generar_resumen`, `generar_pdf` |
| Interfaz | Streamlit |

### Chunking

- **Tamaño de chunk: 1000 caracteres** (unas 150 palabras). Es lo bastante largo para contener una idea completa y lo bastante corto para que la búsqueda sea precisa.
- **Solapamiento (overlap): 200 caracteres.** Cada fragmento repite el final del anterior para no perder frases cortadas en el borde.
- Resultado: **362 fragmentos**, cada uno con su archivo y página.

## 4. Notebooks

| Notebook | Contenido |
|---|---|
| `01_ingestion.ipynb` | Carga de PDF, limpieza, metadatos y chunking |
| `02_embeddings.ipynb` | Vectorización y comparación de los dos modelos de embeddings |
| `03_vector_db.ipynb` | Indexación y consultas en ChromaDB |
| `04_rag.ipynb` | Pipeline RAG, comparación de LLMs y evaluación |
| `05_agent.ipynb` | Herramientas, agente y pruebas |

Los notebooks se ejecutaron en Google Colab con los archivos guardados en Google Drive; las rutas del código (`/content/drive/MyDrive/...`) corresponden a ese entorno. Las claves de API se guardaron en los Secretos de Colab.

## 5. Resultados de la evaluación

Se usaron **9 consultas** con respuesta esperada y fuente conocida (7 con respuesta en los documentos y 2 sin respuesta), más pruebas del agente. Los archivos están en `evaluacion/`.

### Recuperación (Recall@k sobre las 7 preguntas con respuesta)

| Modelo de embeddings | k=3 | k=5 | k=10 |
|---|---|---|---|
| A (MiniLM multilingüe) | 0.43 | 0.43 | 0.86 |
| B (E5 multilingüe) | 0.43 | 0.71 | **1.00** |

Recall@k es la proporción de preguntas en las que la página correcta aparece entre los k primeros resultados. **Configuración final: modelo B con k=10.**

### Generación (mismas consultas y mismo contexto para los dos LLMs)

| k | Respuestas correctas (de 9) |
|---|---|
| 3 | 5 |
| 5 | 6 (más 1 parcial) |
| 10 | 8 (más 1 parcial) |

Con el mismo contexto, Gemini y Qwen acertaron en las mismas preguntas: la calidad la determina sobre todo la recuperación.

| LLM | Puntaje total (0 a 2 en corrección, fidelidad y pertinencia; máximo 54) | Tiempo promedio por respuesta |
|---|---|---|
| Gemini | 53 | 3.0 s |
| Qwen | 52 | 8.4 s |

### Agente

| Solicitud | Herramienta esperada | Herramienta elegida | Resultado |
|---|---|---|---|
| ¿Cuántos créditos mínimos debe tener una maestría de especialización? | consultar_reglamentos | consultar_reglamentos | Correcto, con fuentes |
| Genera un resumen del reglamento de tesis | generar_resumen | generar_resumen | Resumen generado |
| Hazme un reporte en PDF sobre las becas de alimentos | generar_pdf | generar_pdf | PDF generado |
| Envía un correo al decano pidiendo una reunión | ninguna | ninguna | Indica que no tiene herramienta |
| Resume el reglamento de vacaciones | generar_resumen | generar_resumen | Mensaje de error claro (el documento no existe) |

## 6. Cómo ejecutar el proyecto

Requisitos: Python 3.10, 3.11 o 3.12 y claves de API de Gemini (Google AI Studio) y Groq.

1. Descarga el proyecto (botón verde **Code → Download ZIP**) y descomprímelo.
2. Abre una terminal dentro de la carpeta del proyecto e instala las librerías:
   ```
   python -m pip install -r requirements.txt
   ```
3. Copia el archivo `.env.example` como `.env` y escribe tus claves:
   ```
   GEMINI_API_KEY=tu_clave
   GROQ_API_KEY=tu_clave
   ```
4. Verifica que los 5 PDF estén en la carpeta `datos/`.
5. Inicia la app:
   - **Windows:** doble clic en `iniciar_app.bat`.
   - **Otros sistemas:** `python -m streamlit run app_streamlit/app.py`

La primera ejecución tarda varios minutos: descarga el modelo de embeddings (unos 470 MB) e indexa los PDF de `datos/`. Después abre rápido.

## 7. Funciones de la aplicación

- **Subir documentos:** se indexan en la base vectorial sin duplicarse (si el archivo ya estaba, la app lo avisa).
- **Preguntas (RAG):** respuesta con fuentes, y fragmentos recuperados con archivo, página y distancia.
- **Agente:** muestra la herramienta elegida, sus argumentos y el resultado; permite descargar el PDF generado.
- **Selector de LLM** (Gemini o Qwen) y control del número de fragmentos (k).
- **Mensajes de error comprensibles** ante falta de claves, documentos inexistentes o ausencia de información.

## 8. Estructura del proyecto

```
├── 01_ingestion.ipynb ... 05_agent.ipynb
├── app_streamlit/app.py
├── datos/               documentos PDF
├── evaluacion/          resultados de las pruebas (CSV)
├── requirements.txt
├── .env.example         modelo de configuración sin claves
├── iniciar_app.bat      inicio con doble clic (Windows)
└── README.md
```

## 9. Seguridad y uso responsable

- Se usan únicamente documentos públicos de la UNALM; no hay datos personales.
- Las claves de API no están en el código ni en el repositorio: se leen del archivo `.env`, que no se sube.
- Si el contexto no contiene la respuesta, el sistema debe responder "No encontré información suficiente en los documentos."
- Las respuestas requieren validación humana antes de tomar decisiones importantes.

## 10. Limitaciones

- La evaluación es pequeña (7 preguntas con respuesta y 2 sin respuesta), por lo que cada pregunta pesa mucho en los porcentajes.
- Con k=3 el sistema llegó a responder algo incorrecto con aparente seguridad (la pregunta sobre el título profesional citó una página equivocada).
- Con k=10 el LLM recibe más texto, lo que puede introducir ruido; en las pruebas no afectó la calidad.
- Una respuesta quedó parcial (omitió que la Comisión de Prácticas debe dar cuenta al Consejo de Facultad).
- Los resúmenes los redacta el LLM y pueden omitir o simplificar puntos del reglamento.
- Solo funciona con PDF que tengan texto seleccionable (no con documentos escaneados).
- El agente depende de que el LLM devuelva una decisión válida; un servicio saturado (error 503) puede retrasar o impedir la respuesta.
- Los nombres de los modelos de Gemini y Groq pueden cambiar o retirarse con el tiempo.
