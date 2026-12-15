import os, io, re, json, time, hashlib
from xml.sax.saxutils import escape

import streamlit as st
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai
from groq import Groq
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

load_dotenv()
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS = os.path.join(RAIZ, "datos")
RUTA_CHROMA = os.path.join(RAIZ, "chroma_db")
RUTA_REPORTES = os.path.join(RAIZ, "reportes")
MODELO_GEMINI = os.getenv("MODELO_GEMINI", "gemini-3.5-flash-lite")
MODELO_QWEN = os.getenv("MODELO_QWEN", "qwen/qwen3.8-27b")
CHUNK_SIZE, OVERLAP = 1000, 200

st.set_page_config(page_title="Asistente de reglamentos UNALM", page_icon="📚", layout="wide")


# ---------- Recursos que se cargan una sola vez ----------
@st.cache_resource(show_spinner="Cargando modelo de embeddings (la primera vez tarda unos minutos)...")
def cargar_modelo():
    return SentenceTransformer("intfloat/multilingual-e5-small")

@st.cache_resource
def cargar_coleccion():
    cliente = chromadb.PersistentClient(path=RUTA_CHROMA)
    return cliente.get_or_create_collection("reglamentos_b", metadata={"hnsw:space": "cosine"})

modelo_emb = cargar_modelo()
coleccion = cargar_coleccion()


# ---------- Indexación (sin duplicados) ----------
def indexar_pdf(nombre, datos):
    h = hashlib.md5(datos).hexdigest()[:12]
    if coleccion.get(where={"hash": h}, limit=1)["ids"]:
        return "ya_indexado", 0
    try:
        lector = PdfReader(io.BytesIO(datos))
    except Exception:
        return "ilegible", 0
    cortador = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP)
    textos, metas = [], []
    for num, pagina in enumerate(lector.pages, start=1):
        texto = re.sub(r"\s+", " ", pagina.extract_text() or "").strip()
        if len(texto) < 50:
            continue
        for trozo in cortador.split_text(texto):
            textos.append(trozo)
            metas.append({"archivo": nombre, "pagina": num, "hash": h})
    if not textos:
        return "sin_texto", 0
    embs = modelo_emb.encode(["passage: " + t for t in textos], normalize_embeddings=True)
    for i in range(0, len(textos), 500):
        coleccion.upsert(
            ids=[f"{h}_{j}" for j in range(i, min(i + 500, len(textos)))],
            embeddings=embs[i:i + 500].tolist(),
            documents=textos[i:i + 500],
            metadatas=metas[i:i + 500],
        )
    return "indexado", len(textos)

def indexar_carpeta():
    os.makedirs(RUTA_DATOS, exist_ok=True)
    for f in sorted(os.listdir(RUTA_DATOS)):
        if f.lower().endswith(".pdf"):
            with open(os.path.join(RUTA_DATOS, f), "rb") as fh:
                indexar_pdf(f, fh.read())

def documentos_indexados():
    metas = coleccion.get(include=["metadatas"])["metadatas"]
    conteo = {}
    for m in metas:
        conteo[m["archivo"]] = conteo.get(m["archivo"], 0) + 1
    return conteo

if "carpeta_indexada" not in st.session_state:
    with st.spinner("Indexando los documentos de la carpeta datos/ ..."):
        indexar_carpeta()
    st.session_state["carpeta_indexada"] = True


# ---------- RAG ----------
def recuperar(pregunta, k):
    total = coleccion.count()
    if total == 0:
        raise ValueError("No hay documentos indexados. Sube al menos un PDF desde el panel izquierdo.")
    q = modelo_emb.encode(["query: " + pregunta], normalize_embeddings=True)
    res = coleccion.query(query_embeddings=q.tolist(), n_results=min(k, total))
    return [{"texto": d, "archivo": m["archivo"], "pagina": m["pagina"], "distancia": round(x, 3)}
            for d, m, x in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]

def construir_prompt(pregunta, chunks):
    contexto = "\n\n".join(f"[Fuente: {c['archivo']}, pág {c['pagina']}]\n{c['texto']}" for c in chunks)
    return f"""Eres un asistente que responde preguntas sobre reglamentos de la UNALM.
Responde SOLO con la información del contexto. Si el contexto no contiene la respuesta,
responde exactamente: "No encontré información suficiente en los documentos."
Responde en español, de forma breve, e indica la fuente (archivo y página).

CONTEXTO:
{contexto}

PREGUNTA: {pregunta}

RESPUESTA:"""


# ---------- LLMs ----------
def _gemini(prompt):
    clave = os.getenv("GEMINI_API_KEY")
    if not clave:
        raise RuntimeError("Falta GEMINI_API_KEY en el archivo .env")
    cliente = genai.Client(api_key=clave)
    for n in range(4):
        try:
            r = cliente.models.generate_content(model=MODELO_GEMINI, contents=prompt, config={"temperature": 0})
            return r.text
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                time.sleep(5 * (n + 1))
                continue
            raise RuntimeError(f"Error al llamar a Gemini: {e}")
    raise RuntimeError("Gemini está saturado en este momento. Intenta de nuevo en unos minutos.")

def _qwen(prompt):
    clave = os.getenv("GROQ_API_KEY")
    if not clave:
        raise RuntimeError("Falta GROQ_API_KEY en el archivo .env")
    try:
        r = Groq(api_key=clave).chat.completions.create(
            model=MODELO_QWEN, messages=[{"role": "user", "content": prompt}], temperature=0)
    except Exception as e:
        raise RuntimeError(f"Error al llamar a Qwen (Groq): {e}")
    return re.sub(r"<think>.*?</think>", "", r.choices[0].message.content, flags=re.DOTALL).strip()

def llamar_llm(prompt):
    return _gemini(prompt) if st.session_state["llm"].startswith("Gemini") else _qwen(prompt)


# ---------- Herramientas del agente ----------
ALIAS = {"estudiantes": "estudiantes", "tesis": "tesis", "apoyo": "RC-2020", "bienestar": "RC-2020",
         "practicas": "RC_2022", "prácticas": "RC_2022", "enseñanza": "TR_N_0407", "ensenanza": "TR_N_0407",
         "aprendizaje": "TR_N_0407"}

def buscar_archivo(nombre):
    n = nombre.lower()
    archivos = list(documentos_indexados().keys())
    for clave, patron in ALIAS.items():
        if clave in n:
            for a in archivos:
                if patron.lower() in a.lower():
                    return a
    genericas = {"reglamento", "reglamentos", "documento", "universidad", "unalm", "sobre", "para"}
    palabras = [p for p in re.split(r"\W+", n) if len(p) >= 4 and p not in genericas]
    for a in archivos:
        if any(p in a.lower() for p in palabras):
            return a
    raise ValueError(f"No encontré el documento '{nombre}'. Disponibles: " + ", ".join(archivos))

def consultar_reglamentos(pregunta):
    chunks = recuperar(pregunta, st.session_state["k"])
    respuesta = llamar_llm(construir_prompt(pregunta, chunks))
    return {"respuesta": respuesta, "fuentes": sorted({f"{c['archivo']} pág {c['pagina']}" for c in chunks})}

def generar_resumen(documento):
    archivo = buscar_archivo(documento)
    datos = coleccion.get(where={"archivo": archivo}, include=["documents"])
    orden = sorted(zip(datos["ids"], datos["documents"]), key=lambda x: int(x[0].split("_")[-1]))
    texto = " ".join(d for _, d in orden)[:120000]
    prompt = f"Resume en español el siguiente reglamento de la UNALM en máximo 8 viñetas cortas. Usa solo el texto dado.\n\nTEXTO:\n{texto}\n\nRESUMEN:"
    return {"archivo": archivo, "resumen": llamar_llm(prompt)}

def generar_pdf(tema):
    r = consultar_reglamentos(tema)
    os.makedirs(RUTA_REPORTES, exist_ok=True)
    nombre = re.sub(r"[^a-z0-9]+", "_", tema.lower())[:40].strip("_") or "reporte"
    ruta = os.path.join(RUTA_REPORTES, f"reporte_{nombre}.pdf")
    est = getSampleStyleSheet()
    partes = [Paragraph(escape(f"Reporte: {tema}"), est["Title"]), Spacer(1, 12),
              Paragraph(escape(r["respuesta"]).replace("\n", "<br/>"), est["BodyText"]), Spacer(1, 12),
              Paragraph("Fuentes consultadas:", est["Heading3"])]
    partes += [Paragraph(escape(f), est["BodyText"]) for f in r["fuentes"]]
    SimpleDocTemplate(ruta, pagesize=A4).build(partes)
    return {"ruta": ruta, "fuentes": r["fuentes"]}

HERRAMIENTAS = {"consultar_reglamentos": consultar_reglamentos,
                "generar_resumen": generar_resumen,
                "generar_pdf": generar_pdf}

def decidir(solicitud):
    docs = ", ".join(documentos_indexados().keys())
    prompt = f"""Eres un agente que elige UNA herramienta para atender la solicitud del usuario.

Herramientas:
1. consultar_reglamentos(pregunta): responde una pregunta con datos de los reglamentos.
2. generar_resumen(documento): resume un reglamento completo. En documento escribe la palabra clave tal como la dijo el usuario (por ejemplo tesis, estudiantes, apoyo, practicas, enseñanza). Si el usuario nombra otro documento, escríbelo igual; no lo cambies por otro.
3. generar_pdf(tema): crea un archivo PDF con un reporte sobre un tema, basado en los reglamentos.
Si la solicitud no corresponde a ninguna (por ejemplo enviar correos, buscar en internet, hacer cálculos), usa "ninguna".

Documentos disponibles: {docs}

Responde SOLO con un JSON, sin texto extra, con este formato:
{{"herramienta": "nombre_o_ninguna", "argumentos": {{"nombre_argumento": "valor"}}}}

Solicitud: {solicitud}"""
    texto = llamar_llm(prompt)
    return json.loads(re.search(r"\{.*\}", texto, re.DOTALL).group(0))


# ---------- Panel izquierdo ----------
with st.sidebar:
    st.header("⚙️ Configuración")
    st.radio("Modelo de lenguaje (LLM)",
             [f"Gemini ({MODELO_GEMINI})", f"Qwen ({MODELO_QWEN})"], key="llm")
    st.slider("Fragmentos a recuperar (k)", 3, 10, 10, key="k")

    st.header("📄 Documentos")
    subidos = st.file_uploader("Sube reglamentos en PDF", type="pdf", accept_multiple_files=True)
    if st.button("Indexar documentos subidos") and subidos:
        for f in subidos:
            estado, n = indexar_pdf(f.name, f.getvalue())
            if estado == "indexado":
                st.success(f"{f.name}: indexado ({n} fragmentos).")
            elif estado == "ya_indexado":
                st.info(f"{f.name}: ya estaba indexado, no se duplicó.")
            elif estado == "sin_texto":
                st.warning(f"{f.name}: no tiene texto seleccionable (parece escaneado).")
            else:
                st.error(f"{f.name}: no se pudo leer el archivo.")

    docs = documentos_indexados()
    st.caption(f"{len(docs)} documentos indexados · {coleccion.count()} fragmentos")
    for nombre, n in docs.items():
        st.write(f"• {nombre} ({n})")


# ---------- Pantalla principal ----------
st.title("📚 Asistente de reglamentos de la UNALM")
st.caption("Sistema RAG con agente. Las respuestas requieren validación humana en decisiones importantes.")
tab_rag, tab_agente = st.tabs(["💬 Preguntas (RAG)", "🤖 Agente"])

with tab_rag:
    pregunta = st.text_input("Escribe tu pregunta sobre los reglamentos")
    if st.button("Preguntar") and pregunta.strip():
        try:
            t = time.time()
            with st.spinner("Buscando y respondiendo..."):
                chunks = recuperar(pregunta, st.session_state["k"])
                respuesta = llamar_llm(construir_prompt(pregunta, chunks))
            st.subheader("Respuesta")
            if "No encontré información suficiente" in respuesta:
                st.warning(respuesta)
            else:
                st.write(respuesta)
            st.caption(f"Tiempo: {time.time() - t:.1f} s · LLM: {st.session_state['llm']} · k={st.session_state['k']}")
            st.subheader("Fuentes recuperadas")
            for c in chunks:
                with st.expander(f"{c['archivo']} · pág {c['pagina']} · distancia {c['distancia']}"):
                    st.write(c["texto"])
        except Exception as e:
            st.error(f"No se pudo responder: {e}")

with tab_agente:
    st.write("Ejemplos: *Genera un resumen del reglamento de tesis* · *Hazme un reporte en PDF sobre las becas de alimentos* · *¿Cuántos créditos tiene una maestría?*")
    solicitud = st.text_input("Escribe tu solicitud para el agente")
    if st.button("Ejecutar agente") and solicitud.strip():
        try:
            with st.spinner("El agente está decidiendo..."):
                decision = decidir(solicitud)
            herramienta, args = decision.get("herramienta"), decision.get("argumentos", {})
            st.markdown(f"**Herramienta seleccionada:** `{herramienta}`")
            st.markdown("**Argumentos:**")
            st.json(args)
            if herramienta not in HERRAMIENTAS:
                st.info("Ninguna herramienta disponible sirve para esta solicitud (por ejemplo, no puedo enviar correos).")
            else:
                with st.spinner("Ejecutando la herramienta..."):
                    res = HERRAMIENTAS[herramienta](**args)
                st.markdown("**Resultado:**")
                if herramienta == "consultar_reglamentos":
                    st.write(res["respuesta"])
                    st.caption("Fuentes: " + " · ".join(res["fuentes"]))
                elif herramienta == "generar_resumen":
                    st.caption(f"Documento: {res['archivo']}")
                    st.write(res["resumen"])
                else:
                    st.success("PDF generado.")
                    st.caption("Fuentes: " + " · ".join(res["fuentes"]))
                    with open(res["ruta"], "rb") as fh:
                        st.download_button("⬇️ Descargar PDF", fh.read(),
                                           file_name=os.path.basename(res["ruta"]), mime="application/pdf")
        except Exception as e:
            st.error(f"No se pudo completar la solicitud: {e}")