# Proyecto Final – Categoría 04 · CULTURA

## Pasos (5 min)
1. Descarga **INAH_museos.csv** de https://www.datos.gob.mx/dataset/museos_inah → guárdalo en `data/INAH_museos.csv`
2. `pip install -r requirements.txt`
3. `python train_model.py`  → imprime el accuracy (debe ser ≥ 80 %) y crea `modelo_cultura.pkl`
4. Copia `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml` y pon tu clave de Groq
5. `streamlit run app.py`
6. Sube a GitHub (con `modelo_cultura.pkl` y `data/museos_limpio.csv`, sin secrets.toml) y despliega en Streamlit Community Cloud; pega la clave en *Settings → Secrets*.

Trabaja en una carpeta fuera de OneDrive.
