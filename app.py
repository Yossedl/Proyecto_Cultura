"""App Streamlit + Groq – Categoría CULTURA (datos.gob.mx / INAH Museos)"""
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Recintos Culturales IA", page_icon="🏛️", layout="wide")

GROQ_URL = "https://api.groq.com/openai/v1"
PREFERIDOS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "gemma2-9b-it"]
EXCLUIR = ("whisper", "guard", "tts", "playai", "embed")
PALETA = ["#8B5CF6", "#60A5FA", "#34D399", "#FBBF24", "#F472B6", "#22D3EE", "#A78BFA", "#FB7185"]

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{background:linear-gradient(135deg,#8B5CF6,#6366F1,#3B82F6);padding:26px 32px;
      border-radius:18px;margin-bottom:18px;box-shadow:0 8px 28px rgba(99,102,241,.35)}
.hero h1{color:#fff;margin:0;font-size:2rem}
.hero p{color:#E9E5FF;margin:6px 0 0;font-size:1rem}
.pill{display:inline-block;background:rgba(255,255,255,.18);color:#fff;border-radius:20px;
      padding:3px 12px;margin:10px 6px 0 0;font-size:.78rem;font-weight:600}
[data-testid="stMetric"]{background:#141724;border:1px solid #23283B;border-radius:14px;padding:14px 16px}
[data-testid="stMetricValue"]{color:#C084FC}
.stTabs [data-baseweb="tab"]{font-weight:700;padding:10px 18px}
.stButton>button{border-radius:10px;font-weight:700}
.footer{text-align:center;color:#94A3B8;font-size:.8rem;margin-top:30px}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------ utilidades
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_cultura.pkl")


@st.cache_data
def cargar_datos():
    p = Path("data/museos_limpio.csv")
    return pd.read_csv(p, dtype=str) if p.exists() else None


def estilo(fig, h=360):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13))
    return fig


def api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


@st.cache_data(ttl=3600, show_spinner=False)
def modelo_groq_activo(key: str) -> str:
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


def pedir_groq(prompt: str, sistema: str) -> tuple[str, str]:
    key = api_key()
    if not key:
        raise RuntimeError("Falta GROQ_API_KEY (st.secrets o variable de entorno).")
    modelo = modelo_groq_activo(key)
    r = requests.post(f"{GROQ_URL}/chat/completions",
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json={"model": modelo, "temperature": 0.4, "max_tokens": 800,
                            "messages": [{"role": "system", "content": sistema},
                                         {"role": "user", "content": prompt}]}, timeout=40)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], modelo


# ------------------------------------------------------------ carga
if not Path("modelo_cultura.pkl").exists():
    st.error("No encuentro modelo_cultura.pkl. Ejecuta primero:  python train_model.py")
    st.stop()

M, df = cargar_modelo(), cargar_datos()
pipe = M["modelo"]
clases = list(pipe.classes_)

# estado de los controles (permite el botón "ejemplo real")
for k, v in {"nombre": "Museo Comunitario de la Sierra", "muni": "Centro", "cp": "20000",
             "estado": M["estados"][0], "cond": M["condiciones"][0], "resp": None, "hist": []}.items():
    st.session_state.setdefault(k, v)


def ejemplo_real():
    if df is None or df.empty:
        return
    r = df.sample(1).iloc[0]
    st.session_state.nombre = r["nombre"]
    st.session_state.muni = r["municipio_localidad"]
    st.session_state.cp = str(r["codigo_postal"])[:5]
    if r["estado"] in M["estados"]:
        st.session_state.estado = r["estado"]
    if r["condicion"] in M["condiciones"]:
        st.session_state.cond = r["condicion"]


# ------------------------------------------------------------ encabezado
st.markdown(f"""
<div class="hero">
  <h1>🏛️ Clasificador Inteligente de Recintos Culturales</h1>
  <p>Descubre qué tipo de recinto es y genera estrategias para acercar la cultura a más personas.</p>
  <span class="pill">Cultura · datos.gob.mx</span><span class="pill">INAH · Museos</span>
  <span class="pill">scikit-learn</span><span class="pill">Groq API</span>
  <span class="pill">{M['n_registros']:,} recintos</span>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📝 Datos del recinto")
    st.button("🎲 Cargar un ejemplo real", on_click=ejemplo_real, use_container_width=True)
    nombre = st.text_input("Nombre del recinto", key="nombre")
    estado = st.selectbox("Estado", M["estados"], key="estado")
    muni = st.text_input("Municipio / localidad", key="muni")
    cp = st.text_input("Código postal", key="cp", max_chars=5)
    cond = st.selectbox("Condición", M["condiciones"], key="cond")
    st.divider()
    st.caption(f"Modelo: regresión logística · precisión {M['accuracy']:.1%}")

zona = cp.strip().zfill(5)[:2] if cp.strip().isdigit() else "00"


def fila(est):
    return {"nombre": nombre, "estado": est, "municipio_localidad": muni.title(),
            "zona_postal": zona, "condicion": cond}


probs = pipe.predict_proba(pd.DataFrame([fila(estado)]))[0]
idx = int(probs.argmax())
pred, conf = clases[idx], float(probs[idx])

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predicción", "📊 Exploración", "🧪 Simulador", "🤖 Asesor IA (Groq)"])

# ------------------------------------------------------------ 1 predicción
with tab1:
    c1, c2, c3, c4_ = st.columns(4)
    c1.metric("Tipo predicho", pred.title())
    c2.metric("Probabilidad", f"{conf:.1%}")
    c3.metric("Precisión del modelo", f"{M['accuracy']:.1%}", f"{(M['accuracy'] - M['baseline']) * 100:+.1f} pts vs. base")
    c4_.metric("Validación cruzada", f"{M['cv']:.1%}")
    g, b = st.columns([1, 2])
    with g:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=conf * 100, number={"suffix": " %"},
                                     title={"text": "Confianza"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#8B5CF6"},
                                            "steps": [{"range": [0, 50], "color": "#1E2336"},
                                                      {"range": [50, 80], "color": "#2A3050"}]}))
        st.plotly_chart(estilo(fig, 300), use_container_width=True)
    with b:
        top = pd.DataFrame({"Tipo": [c.title() for c in clases], "Probabilidad": probs}).sort_values("Probabilidad")
        fig = px.bar(top, x="Probabilidad", y="Tipo", orientation="h", title="Probabilidad por tipo (predict_proba)",
                     color="Probabilidad", color_continuous_scale=["#3B82F6", "#8B5CF6", "#C084FC"])
        fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%")
        st.plotly_chart(estilo(fig, 300), use_container_width=True)

# ------------------------------------------------------------ 2 exploración
with tab2:
    if df is None:
        st.info("Ejecuta train_model.py para generar data/museos_limpio.csv.")
    else:
        f1, f2 = st.columns([2, 1])
        tipos_sel = f1.multiselect("Filtrar por tipo", sorted(df["tipo"].unique()), default=[])
        cond_sel = f2.radio("Condición", ["Todas"] + sorted(df["condicion"].unique()), horizontal=True)
        d = df.copy()
        if tipos_sel:
            d = d[d["tipo"].isin(tipos_sel)]
        if cond_sel != "Todas":
            d = d[d["condicion"] == cond_sel]
        k1, k2, k3 = st.columns(3)
        k1.metric("Recintos", f"{len(d):,}")
        k2.metric("Estados", d["estado"].nunique())
        k3.metric("Cerrados", f"{(d['condicion'] == 'cerrado').sum():,}")
        a, b = st.columns(2)
        e = d["estado"].value_counts().head(15).reset_index()
        e.columns = ["Estado", "Recintos"]
        fig = px.bar(e.sort_values("Recintos"), x="Recintos", y="Estado", orientation="h",
                     title="Top 15 estados", color_discrete_sequence=["#8B5CF6"])
        a.plotly_chart(estilo(fig), use_container_width=True)
        fig = px.pie(d, names="tipo", hole=0.55, title="Distribución por tipo", color_discrete_sequence=PALETA)
        b.plotly_chart(estilo(fig), use_container_width=True)
        if len(d):
            fig = px.treemap(d, path=["estado", "tipo"], title="Estado → tipo de recinto (clic para explorar)",
                             color_discrete_sequence=PALETA)
            st.plotly_chart(estilo(fig, 420), use_container_width=True)
        q = st.text_input("🔎 Buscar recinto por nombre")
        t = d[d["nombre"].str.contains(q, case=False, na=False)] if q else d
        st.dataframe(t[["nombre", "tipo", "estado", "municipio_localidad", "condicion"]],
                     use_container_width=True, hide_index=True, height=260)
        st.download_button("⬇️ Descargar selección (CSV)", t.to_csv(index=False).encode("utf-8-sig"),
                           "recintos_filtrados.csv", "text/csv")

# ------------------------------------------------------------ 3 simulador
with tab3:
    st.write(f"¿Cómo cambia la probabilidad de **{pred.title()}** para «{nombre}» según el estado donde se ubique?")
    sim = pipe.predict_proba(pd.DataFrame([fila(e) for e in M["estados"]]))[:, idx]
    s = pd.DataFrame({"Estado": M["estados"], "Probabilidad": sim}).sort_values("Probabilidad", ascending=False)
    n = st.slider("Estados a mostrar", 5, len(s), min(12, len(s)))
    s = s.head(n).copy()
    s["Seleccionado"] = s["Estado"] == estado
    fig = px.bar(s.sort_values("Probabilidad"), x="Probabilidad", y="Estado", orientation="h",
                 color="Seleccionado", color_discrete_map={True: "#34D399", False: "#6366F1"})
    fig.update_layout(showlegend=False, xaxis_tickformat=".0%")
    st.plotly_chart(estilo(fig, 420), use_container_width=True)
    st.caption("En verde, el estado elegido en la barra lateral.")

# ------------------------------------------------------------ 4 IA
with tab4:
    tono = st.radio("Enfoque de la recomendación", ["Institucional", "Comunitario", "Turístico"], horizontal=True)
    sub = df[df["estado"] == estado] if df is not None else pd.DataFrame()
    cerr = int((sub["condicion"] == "cerrado").sum()) if len(sub) else 0
    contexto = (f'Recinto "{nombre}" ({muni}, {estado}), condición {cond}. Modelo ML (precisión {M["accuracy"]:.0%}) '
                f'lo clasifica como "{pred}" ({conf:.0%}). INAH: {len(sub)} recintos en {estado}, {cerr} cerrados.')
    sistema = ("Eres asesor de política cultural en México. Respondes en español, claro y concreto, "
               f"con enfoque {tono.lower()} y de impacto social.")
    if st.button("✨ Generar recomendaciones estratégicas", type="primary"):
        prompt = (contexto + "\nEntrega: 1) Diagnóstico (2 líneas). 2) Tres acciones estratégicas. "
                  "3) Impacto social esperado. 4) Un indicador de avance.")
        with st.spinner("Consultando Groq…"):
            try:
                st.session_state.resp = pedir_groq(prompt, sistema)
                st.session_state.hist.append(nombre)
            except Exception as ex:
                st.session_state.resp = None
                st.error(f"No se pudo consultar Groq: {ex}")
    if st.session_state.resp:
        texto, mod = st.session_state.resp
        with st.container(border=True):
            st.markdown(texto)
        st.caption(f"Modelo Groq activo detectado: `{mod}`")
        st.download_button("⬇️ Descargar recomendación", texto, "recomendacion.txt")
    st.divider()
    preg = st.text_input("💬 Hazle una pregunta a la IA sobre este recinto o estado")
    if preg and st.button("Preguntar"):
        with st.spinner("Pensando…"):
            try:
                r, _ = pedir_groq(contexto + "\nPregunta: " + preg, sistema)
                with st.container(border=True):
                    st.markdown(r)
            except Exception as ex:
                st.error(f"No se pudo consultar Groq: {ex}")

st.markdown('<div class="footer">Proyecto Final · Cultura · Datos abiertos INAH (datos.gob.mx) · scikit-learn + Groq</div>',
            unsafe_allow_html=True)
