"""App Streamlit + Groq – Categoría CULTURA (datos.gob.mx / INAH Museos)"""
import os
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Clasificador de Recintos Culturales", page_icon="🏛️", layout="wide")

GROQ_URL = "https://api.groq.com/openai/v1"
PREFERIDOS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "gemma2-9b-it"]
EXCLUIR = ("whisper", "guard", "tts", "playai", "distil-whisper", "embed")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_cultura.pkl")


@st.cache_data
def cargar_datos():
    p = Path("data/museos_limpio.csv")
    return pd.read_csv(p, dtype=str) if p.exists() else None


def api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


@st.cache_data(ttl=3600, show_spinner=False)
def modelo_groq_activo(key: str) -> str:
    """Detección dinámica: consulta /models y elige el primer modelo activo preferido."""
    r = requests.get(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=15)
    r.raise_for_status()
    ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
    for p in PREFERIDOS:
        if p in ids:
            return p
    texto = [i for i in ids if not any(x in i.lower() for x in EXCLUIR)]
    if not texto:
        raise RuntimeError("Groq no devolvió modelos de texto activos.")
    return texto[0]


def pedir_groq(prompt: str) -> tuple[str, str]:
    key = api_key()
    if not key:
        raise RuntimeError("Falta GROQ_API_KEY (st.secrets o variable de entorno).")
    modelo = modelo_groq_activo(key)
    r = requests.post(
        f"{GROQ_URL}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": modelo, "temperature": 0.4, "max_tokens": 700,
              "messages": [
                  {"role": "system", "content": "Eres asesor de política cultural en México. Respondes en español, claro, concreto y con enfoque de impacto social."},
                  {"role": "user", "content": prompt}]},
        timeout=40)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], modelo


# ------------------------------------------------------------------ UI
st.title("🏛️ Clasificador Inteligente de Recintos Culturales")
st.caption("Categoría: Cultura · Datos: INAH – Museos (datos.gob.mx) · ML: scikit-learn · IA: Groq API")

if not Path("modelo_cultura.pkl").exists():
    st.error("No encuentro modelo_cultura.pkl. Ejecuta primero:  python train_model.py")
    st.stop()

M = cargar_modelo()
df = cargar_datos()
pipe = M["modelo"]

with st.sidebar:
    st.header("Datos del recinto")
    nombre = st.text_input("Nombre del recinto", "Museo Comunitario de la Sierra")
    estado = st.selectbox("Estado", M["estados"])
    muni = st.text_input("Municipio / localidad", "Centro")
    cp = st.text_input("Código postal", "20000", max_chars=5)
    cond = st.selectbox("Condición", M["condiciones"])

zona = (cp.strip().zfill(5)[:2]) if cp.strip().isdigit() else "00"
X = pd.DataFrame([{"nombre": nombre, "estado": estado, "municipio_localidad": muni.title(),
                   "zona_postal": zona, "condicion": cond}])
probs = pipe.predict_proba(X)[0]
clases = list(pipe.classes_)
idx = int(probs.argmax())
pred, conf = clases[idx], float(probs[idx])

tab1, tab2, tab3 = st.tabs(["🔮 Predicción", "📊 Exploración", "🤖 Recomendaciones IA (Groq)"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tipo predicho", pred.title())
    c2.metric("Probabilidad", f"{conf:.1%}")
    c3.metric("Precisión del modelo", f"{M['accuracy']:.1%}", f"{(M['accuracy'] - M['baseline']) * 100:+.1f} pts vs. línea base")
    c4.metric("Registros de entrenamiento", f"{M['n_registros']:,}")
    st.subheader("Probabilidad por tipo (predict_proba)")
    st.bar_chart(pd.Series(probs, index=[c.title() for c in clases]).sort_values(ascending=False))

with tab2:
    if df is None:
        st.info("Ejecuta train_model.py para generar data/museos_limpio.csv.")
    else:
        a, b = st.columns(2)
        a.subheader("Recintos por estado (top 15)")
        a.bar_chart(df["estado"].value_counts().head(15))
        b.subheader("Distribución por tipo")
        b.bar_chart(df["tipo"].str.title().value_counts())
        st.subheader(f"Recintos en {estado}")
        sub = df[df["estado"] == estado]
        k1, k2, k3 = st.columns(3)
        k1.metric("Total en el estado", len(sub))
        k2.metric("Cerrados", int((sub["condicion"] == "cerrado").sum()))
        k3.metric("Lugar nacional", f"#{int(df['estado'].value_counts().rank(ascending=False).get(estado, 0))}")

with tab3:
    st.write("La IA recibe la predicción del modelo y el contexto del estado para proponer acciones.")
    if st.button("✨ Generar recomendaciones estratégicas y de impacto social", type="primary"):
        total = len(df) if df is not None else 0
        sub = df[df["estado"] == estado] if df is not None else pd.DataFrame()
        cerrados = int((sub["condicion"] == "cerrado").sum()) if len(sub) else 0
        prompt = f"""Recinto: "{nombre}" ({muni}, {estado}). Condición: {cond}.
Un modelo de ML (precisión {M['accuracy']:.0%}) lo clasifica como "{pred}" con {conf:.0%} de probabilidad.
Contexto INAH: {len(sub)} recintos en {estado} (de {total} a nivel nacional), {cerrados} cerrados al público.
Entrega: 1) Diagnóstico breve (2 líneas). 2) Tres acciones estratégicas para fortalecer este tipo de recinto.
3) Impacto social esperado (acceso a la cultura, comunidades, economía local). 4) Un indicador para medir el avance."""
        with st.spinner("Consultando Groq…"):
            try:
                texto, mod = pedir_groq(prompt)
                st.markdown(texto)
                st.caption(f"Modelo Groq activo detectado: `{mod}`")
            except Exception as e:
                st.error(f"No se pudo consultar Groq: {e}")
