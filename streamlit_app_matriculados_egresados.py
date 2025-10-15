
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

def RMSE(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def R2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

def infer_flags(df, col_primer_sem, col_fecha_ing, col_grad_flag, col_fecha_grad):
    if col_primer_sem and col_primer_sem in df.columns:
        v = df[col_primer_sem].astype(str).str.strip().str.lower()
        m1 = v.isin(["si", "sí", "1", "true", "verdadero", "x", "primer", "si/1", "sí/1"])
    elif col_fecha_ing and col_fecha_ing in df.columns:
        m1 = df[col_fecha_ing].notna()
    else:
        m1 = pd.Series(False, index=df.index)

    if col_grad_flag and col_grad_flag in df.columns:
        gflag = df[col_grad_flag].astype(str).str.strip().str.lower().isin(
            ["si", "sí", "1", "true", "verdadero", "x", "graduado", "egresado"]
        )
    elif col_fecha_grad and col_fecha_grad in df.columns:
        gflag = df[col_fecha_grad].notna()
    else:
        gflag = pd.Series(False, index=df.index)
    return m1.fillna(False), gflag.fillna(False)

st.set_page_config(page_title="Matriculados 1S vs Egresados — BI", layout="wide")
st.markdown(
    "<style>.big-cta .stButton>button{font-size:1.2rem;padding:0.9rem 1.4rem;border-radius:12px;font-weight:700;box-shadow:0 4px 14px rgba(0,0,0,.15);} </style>",
    unsafe_allow_html=True,
)
st.title("Matriculados 1er semestre vs Egresados — Análisis y Proyección")
st.caption("Programa: Ingeniería de Sistemas y Computación • Asignatura: Business Intelligence")
st.caption("Alumno: Esteban Fonseca • Docente: Ivon Forero")

st.sidebar.header("1) Datos")
use_included = st.sidebar.checkbox("Usar base incluida (base_matriculados_egresados.xlsx)", value=True)
uploaded = st.sidebar.file_uploader("O sube otra base (.xlsx)", type=["xlsx"])

data_source, df = None, None
included_path = Path("base_matriculados_egresados.xlsx")

if uploaded is not None:
    data_source = "uploaded"
    try:
        xls = pd.ExcelFile(uploaded)
        sheets = {name: xls.parse(name) for name in xls.sheet_names}
        hoja = st.selectbox("Hoja a analizar", list(sheets.keys()))
        df = sheets[hoja].copy()
        st.sidebar.success("Usando base subida.")
    except Exception as e:
        st.error(f"No se pudo leer el archivo subido: {e}")
        st.stop()
elif use_included:
    if included_path.exists():
        try:
            xls = pd.ExcelFile(str(included_path))
            sheets = {name: xls.parse(name) for name in xls.sheet_names}
            hoja = st.selectbox("Hoja a analizar", list(sheets.keys()))
            df = sheets[hoja].copy()
            st.sidebar.success("Usando base incluida del repositorio.")
        except Exception as e:
            st.error(f"No se pudo leer la base incluida: {e}")
            st.stop()
    else:
        st.error("No se encontró 'base_matriculados_egresados.xlsx'. Súbela o desmarca 'Usar base incluida'.")
        st.stop()

if df is None:
    st.stop()

cols = list(df.columns)

st.sidebar.header("2) Mapeo de columnas")
sugerido_primer = [c for c in ["PrimerSemestre"] if c in cols]
sugerido_fing = [c for c in ["FechaIngreso"] if c in cols]
sugerido_grad_flag = [c for c in ["Graduado", "Egresado"] if c in cols]
sugerido_fgrad = [c for c in ["FechaGrado"] if c in cols]

agrup_opts = [c for c in ["Cohorte", "Programa"] if c in cols] or [cols[0]]
col_agrup = st.sidebar.selectbox("Agrupar por", options=agrup_opts, index=0, help="Sugerido: Cohorte (o Programa)")

col_primer_sem = st.sidebar.selectbox(
    "Columna 'Primer semestre' (opcional)", options=["(ninguna)"] + cols,
    index=(["(ninguna)"] + cols).index(sugerido_primer[0]) if sugerido_primer else 0
)
col_fecha_ing = st.sidebar.selectbox(
    "Fecha de Ingreso (opcional)", options=["(ninguna)"] + cols,
    index=(["(ninguna)"] + cols).index(sugerido_fing[0]) if sugerido_fing else 0
)
col_grad_flag = st.sidebar.selectbox(
    "Columna 'Graduado/Egresado' (opcional)", options=["(ninguna)"] + cols,
    index=(["(ninguna)"] + cols).index(sugerido_grad_flag[0]) if sugerido_grad_flag else 0
)
col_fecha_grad = st.sidebar.selectbox(
    "Fecha de Grado (opcional)", options=["(ninguna)"] + cols,
    index=(["(ninguna)"] + cols).index(sugerido_fgrad[0]) if sugerido_fgrad else 0
)

col_primer_sem = None if col_primer_sem == "(ninguna)" else col_primer_sem
col_fecha_ing = None if col_fecha_ing == "(ninguna)" else col_fecha_ing
col_grad_flag = None if col_grad_flag == "(ninguna)" else col_grad_flag
col_fecha_grad = None if col_fecha_grad == "(ninguna)" else col_fecha_grad

st.sidebar.header("3) Filtros")
only_mature = st.sidebar.checkbox("Solo cohortes maduras (≤ año actual − 4)", value=True)

st.subheader("Ejecución")
uplift = st.slider("Escenario de ↑ matriculados 1er semestre (%)", 0, 100, 15, 5)
st.markdown('<div class="big-cta">', unsafe_allow_html=True)
run = st.button("🚀 Analizar y proyectar egresados", help="Ajusta regresión/comparación y genera proyección por grupo")
st.markdown('</div>', unsafe_allow_html=True)

if not run:
    st.stop()

m1_flag, grad_flag = infer_flags(df, col_primer_sem, col_fecha_ing, col_grad_flag, col_fecha_grad)
work = pd.DataFrame({
    "Grupo": df[col_agrup].astype(str).str.strip(),
    "Matriculado1S": m1_flag,
    "Egresado": grad_flag
})

if only_mature and col_agrup == "Cohorte":
    current_year = datetime.now().year
    umbral = current_year - 4
    try:
        mask_maduro = pd.to_numeric(work["Grupo"], errors="coerce") <= umbral
        work = work[mask_maduro.fillna(False)]
    except Exception:
        pass

agg = work.groupby("Grupo").agg(
    matriculados_1s=("Matriculado1S", "sum"),
    egresados=("Egresado", "sum"),
    registros=("Matriculado1S", "count")
).reset_index()

agg = agg[(agg["matriculados_1s"] > 0) | (agg["egresados"] > 0)]

tasa_global = (agg["egresados"].sum() / agg["matriculados_1s"].sum()) if agg["matriculados_1s"].sum() > 0 else 0.0
k1, k2, k3 = st.columns(3)
k1.metric("Tasa global de graduación", f"{tasa_global*100:.1f}%")
k2.metric("Grupos analizados", f"{len(agg)}")
k3.metric("Matriculados 1S (total)", int(agg["matriculados_1s"].sum()))

st.subheader(f"Datos agregados por {col_agrup}")
st.dataframe(agg.sort_values(["matriculados_1s", "egresados"], ascending=False), use_container_width=True)

var_x = np.var(agg["matriculados_1s"].values) if len(agg) > 0 else 0.0
var_y = np.var(agg["egresados"].values) if len(agg) > 0 else 0.0
can_regress = (len(agg) >= 2 and var_x > 0 and var_y > 0)

if not can_regress:
    st.warning("No es posible ajustar regresión (varianza insuficiente). Se usa comparación y proyección por tasa global.")
    c1, c2 = st.columns(2)
    with c1:
        fig_b1, ax_b1 = plt.subplots()
        ax_b1.bar(agg["Grupo"], agg["matriculados_1s"])
        ax_b1.set_title(f"Matriculados 1S por {col_agrup}")
        ax_b1.set_xlabel(col_agrup); ax_b1.set_ylabel("Matriculados 1S")
        plt.setp(ax_b1.get_xticklabels(), rotation=60, ha="right")
        st.pyplot(fig_b1, use_container_width=True)
    with c2:
        fig_b2, ax_b2 = plt.subplots()
        ax_b2.bar(agg["Grupo"], agg["egresados"])
        ax_b2.set_title(f"Egresados por {col_agrup}")
        ax_b2.set_xlabel(col_agrup); ax_b2.set_ylabel("Egresados")
        plt.setp(ax_b2.get_xticklabels(), rotation=60, ha="right")
        st.pyplot(fig_b2, use_container_width=True)

    agg["m1s_escenario"] = (agg["matriculados_1s"] * (1 + uplift/100.0)).round().astype(int)
    agg["egresados_proj"] = (agg["m1s_escenario"] * tasa_global).round(0).astype(int)

    st.subheader(f"Proyección por {col_agrup} (tasa global)")
    st.dataframe(agg[["Grupo", "matriculados_1s", "egresados", "m1s_escenario", "egresados_proj"]], use_container_width=True)

    fig_c, ax_c = plt.subplots()
    x = np.arange(len(agg)); w = 0.35
    ax_c.bar(x - w/2, agg["egresados"], w, label="Egresados actuales")
    ax_c.bar(x + w/2, agg["egresados_proj"], w, label="Egresados proyectados")
    ax_c.set_xticks(x); ax_c.set_xticklabels(agg["Grupo"], rotation=60, ha="right")
    ax_c.set_title(f"Egresados actuales vs proyectados (+{uplift}%)")
    ax_c.set_xlabel(col_agrup); ax_c.set_ylabel("Egresados"); ax_c.legend()
    st.pyplot(fig_c, use_container_width=True)

    st.download_button(
        "Descargar proyección (CSV)",
        data=agg[["Grupo", "matriculados_1s", "egresados", "m1s_escenario", "egresados_proj"]].to_csv(index=False).encode("utf-8"),
        file_name="proyeccion_grupos.csv",
        mime="text/csv",
    )
else:
    X = agg["matriculados_1s"].astype(float).values
    y = agg["egresados"].astype(float).values
    slope, intercept = np.polyfit(X, y, deg=1)
    y_pred = slope * X + intercept
    r2 = R2(y, y_pred)
    rmse = RMSE(y, y_pred)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R²", f"{r2:.3f}")
    m2.metric("RMSE", f"{rmse:.3f}")
    m3.metric("Pendiente (β₁)", f"{slope:.3f}")
    m4.metric("Intercepto (β₀)", f"{intercept:.3f}")

    fig1, ax1 = plt.subplots()
    ax1.scatter(agg["matriculados_1s"], agg["egresados"])
    x_line = np.linspace(agg["matriculados_1s"].min(), agg["matriculados_1s"].max(), 100)
    y_line = slope * x_line + intercept
    ax1.plot(x_line, y_line)
    ax1.set_xlabel(f"Matriculados 1er semestre (por {col_agrup})")
    ax1.set_ylabel(f"Egresados (por {col_agrup})")
    ax1.set_title("Relación Matriculados 1S vs Egresados — Recta de regresión")
    st.pyplot(fig1, use_container_width=True)

    resid = y - y_pred
    fig2, ax2 = plt.subplots()
    ax2.scatter(y_pred, resid); ax2.axhline(0)
    ax2.set_xlabel("Egresados predichos"); ax2.set_ylabel("Residuo")
    ax2.set_title("Diagrama de residuos")
    st.pyplot(fig2, use_container_width=True)

    agg["egresados_pred_actual"] = np.clip(slope * agg["matriculados_1s"] + intercept, a_min=0, a_max=None)
    agg["gap"] = agg["egresados"] - agg["egresados_pred_actual"]

    agg["m1s_escenario"] = (agg["matriculados_1s"] * (1 + uplift/100.0)).round().astype(int)
    agg["egresados_pred_escenario"] = np.clip(slope * agg["m1s_escenario"] + intercept, a_min=0, a_max=None)

    st.subheader("Hallazgos clave")
    top_neg = agg.sort_values("gap").head(1)
    top_pos = agg.sort_values("gap", ascending=False).head(1)
    cgap1, cgap2 = st.columns(2)
    if len(top_neg):
        cgap1.metric(f"Mayor brecha negativa ({col_agrup} peor que esperado)", f"{top_neg.iloc[0]['Grupo']}", f"{top_neg.iloc[0]['gap']:.1f}")
    if len(top_pos):
        cgap2.metric(f"Mayor brecha positiva ({col_agrup} mejor que esperado)", f"{top_pos.iloc[0]['Grupo']}", f"+{top_pos.iloc[0]['gap']:.1f}")

    st.subheader(f"Gap de egresados (observado − predicho) por {col_agrup}")
    fig_gap, ax_gap = plt.subplots()
    orden = agg.sort_values("gap")
    ax_gap.bar(orden["Grupo"], orden["gap"])
    ax_gap.axhline(0)
    ax_gap.set_xlabel(col_agrup); ax_gap.set_ylabel("Gap (egresados)")
    plt.setp(ax_gap.get_xticklabels(), rotation=60, ha="right")
    st.pyplot(fig_gap, use_container_width=True)

    st.subheader(f"Proyección por {col_agrup} (escenario +{uplift}%)")
    st.dataframe(
        agg[["Grupo", "matriculados_1s", "egresados", "egresados_pred_actual", "m1s_escenario", "egresados_pred_escenario"]].round(2),
        use_container_width=True
    )

    fig3, ax3 = plt.subplots()
    x = np.arange(len(agg)); w = 0.35
    ax3.bar(x - w/2, agg["egresados"], w, label="Egresados actuales")
    ax3.bar(x + w/2, agg["egresados_pred_escenario"], w, label="Egresados proyectados")
    ax3.set_xticks(x); ax3.set_xticklabels(agg["Grupo"], rotation=60, ha="right")
    ax3.set_title(f"Egresados actuales vs proyectados (+{uplift}%)")
    ax3.set_xlabel(col_agrup); ax3.set_ylabel("Egresados"); ax3.legend()
    st.pyplot(fig3, use_container_width=True)

    st.subheader("Descargas")
    st.download_button(
        "Descargar datos agregados (CSV)",
        data=agg.to_csv(index=False).encode("utf-8"),
        file_name="agregado_grupos.csv",
        mime="text/csv"
    )
    st.download_button(
        "Descargar proyección (CSV)",
        data=agg[["Grupo","matriculados_1s","egresados","egresados_pred_actual","m1s_escenario","egresados_pred_escenario"]].to_csv(index=False).encode("utf-8"),
        file_name="proyeccion_grupos.csv",
        mime="text/csv"
    )
