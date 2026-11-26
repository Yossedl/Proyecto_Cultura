"""
Entrenamiento del modelo – Categoría CULTURA (datos.gob.mx)
Dataset: "Museos" del INAH  ->  https://www.datos.gob.mx/dataset/museos_inah
Archivo: INAH_museos.csv  (guardarlo en  data/INAH_museos.csv)

Problema: clasificar automáticamente el TIPO de recinto cultural
(regional, local, comunitario, de sitio, nacional, etc.) a partir de su
nombre, estado, municipio/localidad, zona postal y condición (abierto/cerrado).
Sirve para depurar y completar catálogos institucionales de patrimonio.

Uso:  python train_model.py [ruta_csv]
"""
import sys, json, unicodedata
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CSV = Path(sys.argv[1] if len(sys.argv) > 1 else "data/INAH_museos.csv")
MIN_POR_CLASE = 15          # clases con menos registros -> "otro"
SEMILLA = 42


def quitar_acentos(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def leer_csv(ruta: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            df = pd.read_csv(ruta, encoding=enc, sep=None, engine="python", dtype=str)
            if df.shape[1] >= 5:
                return df
        except Exception:
            continue
    raise SystemExit(f"No pude leer {ruta}. Descárgalo de datos.gob.mx y guárdalo ahí.")


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [quitar_acentos(c).strip().lower().replace(" ", "_") for c in df.columns]
    # tolerancia a nombres ligeramente distintos
    alias = {"municipio": "municipio_localidad", "cp": "codigo_postal", "tipo_de_museo": "tipo"}
    df = df.rename(columns={k: v for k, v in alias.items() if k in df.columns})
    req = ["nombre", "tipo", "estado", "municipio_localidad", "codigo_postal", "condicion"]
    faltan = [c for c in req if c not in df.columns]
    if faltan:
        raise SystemExit(f"Faltan columnas {faltan}. Columnas encontradas: {list(df.columns)}")

    df = df[req].copy()
    for c in req:
        df[c] = df[c].fillna("").astype(str).str.strip()
    df = df[(df["nombre"] != "") & (df["tipo"] != "")].drop_duplicates()
    df["tipo"] = df["tipo"].str.lower()
    df["estado"] = df["estado"].str.title()
    df["condicion"] = df["condicion"].str.lower().replace("", "sin dato")
    df["municipio_localidad"] = df["municipio_localidad"].str.title().replace("", "Sin dato")
    # zona postal = 2 primeros dígitos del CP (reduce cardinalidad)
    df["zona_postal"] = df["codigo_postal"].str.extract(r"(\d{4,5})")[0].str.zfill(5).str[:2].fillna("00")
    # agrupar clases raras
    conteo = df["tipo"].value_counts()
    raras = conteo[conteo < MIN_POR_CLASE].index
    df["tipo"] = df["tipo"].where(~df["tipo"].isin(raras), "otro")
    return df.reset_index(drop=True)


def main():
    df = limpiar(leer_csv(CSV))
    print(f"Registros limpios: {len(df)} | Clases: {df['tipo'].nunique()}")
    print(df["tipo"].value_counts().to_string(), "\n")

    X = df[["nombre", "estado", "municipio_localidad", "zona_postal", "condicion"]]
    y = df["tipo"]

    pre = ColumnTransformer([
        ("nombre", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, strip_accents="unicode"), "nombre"),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         ["estado", "municipio_localidad", "zona_postal", "condicion"]),
    ])
    modelo = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=5.0))])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)
    modelo.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, modelo.predict(X_te))
    base = y_te.value_counts(normalize=True).max()          # línea base: clase mayoritaria
    cv = cross_val_score(modelo, X, y, cv=5, scoring="accuracy").mean()

    print(classification_report(y_te, modelo.predict(X_te), zero_division=0))
    print(f"ACCURACY (test 20%): {acc:.2%} | Línea base: {base:.2%} | CV 5-fold: {cv:.2%}")
    print("✅ Cumple ≥ 80 %" if acc >= 0.80 else "⚠️ Accuracy < 80 %: revisa limpieza o columnas")

    modelo.fit(X, y)                                         # reentrena con todo
    joblib.dump({
        "modelo": modelo,
        "accuracy": float(acc), "baseline": float(base), "cv": float(cv),
        "clases": list(modelo.classes_),
        "estados": sorted(df["estado"].unique()),
        "condiciones": sorted(df["condicion"].unique()),
        "n_registros": int(len(df)),
    }, "modelo_cultura.pkl")
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/museos_limpio.csv", index=False)
    json.dump({"accuracy": acc, "baseline": base, "cv": cv}, open("metricas.json", "w"))
    print("Guardado: modelo_cultura.pkl, data/museos_limpio.csv, metricas.json")


if __name__ == "__main__":
    main()
