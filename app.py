from pathlib import Path
import pandas as pd
import streamlit as st
from src.config import DATA_PATH, SHEET_NAME, MODEL_PATH, FEATURE_COLS, TARGET_COL
from src.predictor import load_package, predict
from src.charts import plot_class_distribution, plot_prediction_proba

st.set_page_config(
    page_title="Dashboard Klasifikasi Kacang Kering - KNN",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Muat CSS kustom
css_path = Path("assets/style.css")
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    return df.drop_duplicates().reset_index(drop=True)


@st.cache_resource
def get_package():
    return load_package(MODEL_PATH)


df = load_data()
package = get_package()

# --- SIDEBAR: INPUT 16 FITUR ---
with st.sidebar:
    st.header("Input Fitur Kacang")
    st.caption("Atur 16 fitur morfologi, lalu klik tombol prediksi di bawah.")

    with st.expander("1. Ukuran & Dimensi", expanded=True):
        area = st.number_input("Area", value=float(df["Area"].mean()), format="%.2f")
        perimeter = st.number_input("Perimeter", value=float(df["Perimeter"].mean()), format="%.2f")
        major = st.number_input("MajorAxisLength", value=float(df["MajorAxisLength"].mean()), format="%.2f")
        minor = st.number_input("MinorAxisLength", value=float(df["MinorAxisLength"].mean()), format="%.2f")
        convex = st.number_input("ConvexArea", value=float(df["ConvexArea"].mean()), format="%.2f")
        equiv = st.number_input("EquivDiameter", value=float(df["EquivDiameter"].mean()), format="%.2f")

    with st.expander("2. Bentuk & Geometri", expanded=False):
        aspect = st.number_input("AspectRation", value=float(df["AspectRation"].mean()), format="%.4f")
        ecc = st.number_input("Eccentricity", value=float(df["Eccentricity"].mean()), format="%.4f")
        extent = st.number_input("Extent", value=float(df["Extent"].mean()), format="%.4f")
        solidity = st.number_input("Solidity", value=float(df["Solidity"].mean()), format="%.4f")
        roundness = st.number_input("roundness", value=float(df["roundness"].mean()), format="%.4f")
        compactness = st.number_input("Compactness", value=float(df["Compactness"].mean()), format="%.4f")

    with st.expander("3. Shape Factors", expanded=False):
        sf1 = st.number_input("ShapeFactor1", value=float(df["ShapeFactor1"].mean()), format="%.6f")
        sf2 = st.number_input("ShapeFactor2", value=float(df["ShapeFactor2"].mean()), format="%.6f")
        sf3 = st.number_input("ShapeFactor3", value=float(df["ShapeFactor3"].mean()), format="%.6f")
        sf4 = st.number_input("ShapeFactor4", value=float(df["ShapeFactor4"].mean()), format="%.6f")

    tombol_prediksi = st.button("Prediksi Varietas", type="primary")

# --- HALAMAN UTAMA (DASHBOARD) ---
st.markdown(
    """
    <div class="dash-header">
        <h1>Dashboard Klasifikasi Kacang Kering (KNN)</h1>
        <p>Metode CRISP-DM • Z-Score Standardization (Mean) • 7 Varietas Dry Bean</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Baris KPI Utama
k1, k2, k3, k4 = st.columns(4)
k1.metric("Nilai k Terbaik", "13")
k2.metric("Test Accuracy", "91.77%")
k3.metric("Total Data Bersih", f"{len(df):,}")
k4.metric("Jumlah Varietas", df[TARGET_COL].nunique())

st.write("")

# Tab Konten Utama
tab_hasil, tab_eval, tab_eda = st.tabs(
    ["Hasil Prediksi", "Evaluasi Model", "Ringkasan & EDA"]
)

with tab_hasil:
    if tombol_prediksi:
        user_input = {
            "Area": area,
            "Perimeter": perimeter,
            "MajorAxisLength": major,
            "MinorAxisLength": minor,
            "AspectRation": aspect,
            "Eccentricity": ecc,
            "ConvexArea": convex,
            "EquivDiameter": equiv,
            "Extent": extent,
            "Solidity": solidity,
            "roundness": roundness,
            "Compactness": compactness,
            "ShapeFactor1": sf1,
            "ShapeFactor2": sf2,
            "ShapeFactor3": sf3,
            "ShapeFactor4": sf4,
        }
        kelas, proba = predict(package, user_input)

        col_a, col_b = st.columns([1, 1.35], gap="large")
        with col_a:
            st.markdown(
                f"""
                <div class="pred-panel">
                    <p class="label">Varietas Terdeteksi</p>
                    <div class="kelas">{kelas}</div>
                    <p class="conf">Keyakinan Model: <b>{proba[kelas]*100:.2f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_b:
            st.pyplot(plot_prediction_proba(proba.to_dict()))
    else:
        st.markdown(
            """
            <div class="pred-empty">
                <h3>Siap Melakukan Prediksi</h3>
                <p>Sesuaikan 16 fitur morfologi di <b>Sidebar sebelah kiri</b>, lalu klik <b>Prediksi Varietas</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_eval:
    st.subheader("Ringkasan Evaluasi per Varietas (Data Uji: 2.709 Sampel)")
    eval_df = pd.DataFrame(
        [
            {"Varietas": "BARBUNYA", "Precision": 0.9467, "Recall": 0.8717, "F1-Score": 0.9077, "Support": 265},
            {"Varietas": "BOMBAY", "Precision": 1.0000, "Recall": 1.0000, "F1-Score": 1.0000, "Support": 104},
            {"Varietas": "CALI", "Precision": 0.9017, "Recall": 0.9571, "F1-Score": 0.9286, "Support": 326},
            {"Varietas": "DERMASON", "Precision": 0.9213, "Recall": 0.9083, "F1-Score": 0.9148, "Support": 709},
            {"Varietas": "HOROZ", "Precision": 0.9640, "Recall": 0.9355, "F1-Score": 0.9495, "Support": 372},
            {"Varietas": "SEKER", "Precision": 0.9319, "Recall": 0.9433, "F1-Score": 0.9376, "Support": 406},
            {"Varietas": "SIRA", "Precision": 0.8529, "Recall": 0.8805, "F1-Score": 0.8665, "Support": 527},
        ]
    )
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

with tab_eda:
    st.subheader("Distribusi Kelas & Sampel Data")
    st.pyplot(plot_class_distribution(df, TARGET_COL))
    st.dataframe(df.head(10), use_container_width=True)