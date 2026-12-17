import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Mall Customer Segmentation | UAS Machine Learning",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet warna aplikasi
PINK = "#E83E8C"
PURPLE = "#8B3DCE"
DARK = "#171717"
CARD = "#202020"
MUTED = "#A7A7A7"
PALETTE = ["#E83E8C", "#8B5CF6", "#38BDF8", "#F59E0B", "#34D399",
           "#F472B6", "#A3E635", "#FB7185", "#22D3EE", "#C084FC"]

# =========================================================
# CSS - TAMPILAN DARK MODERN
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #151515;
    color: #F4F4F5;
}
[data-testid="stHeader"] {
    background: rgba(21,21,21,0.92);
}
.block-container {
    padding-top: 2.0rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}
section[data-testid="stSidebar"] {
    background: #1D1D1D;
    border-right: 1px solid #353535;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}
/* Semua tombol navigasi rata kiri */
section[data-testid="stSidebar"] .stButton {
    width: 100%;
}

section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    padding: 7px 12px !important;
    min-height: 38px;
    border-radius: 8px;
    background: transparent;
    color: #BFDFFF;
    border: 1px solid transparent;
}

/* Isi tombol dan tulisan rata kiri */
section[data-testid="stSidebar"] .stButton > button > div {
    width: 100%;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
}

section[data-testid="stSidebar"] .stButton > button p {
    width: 100%;
    text-align: left !important;
    margin: 0 !important;
}

/* Hover */
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #173451;
    border-color: #3987C9;
    color: white;
}

/* Menu aktif */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #174A78;
    border-color: #55A9F5;
    color: white;
    font-weight: 700;
}
.nav-section-title {
    color: #BDBDBD;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: .3px;
    margin: 9px 0 7px 2px;
}
.nav-group-gap {
    height: 13px;
}
.sidebar-brand {
    padding: 12px 12px 18px 12px;
    border-bottom: 1px solid #3A3A3A;
    margin-bottom: 18px;
}
.brand-mark {
    display: inline-flex;
    width: 42px;
    height: 42px;
    align-items: center;
    justify-content: center;
    border-radius: 13px;
    background: linear-gradient(135deg, #E83E8C, #8B3DCE);
    font-size: 22px;
    margin-right: 9px;
    vertical-align: middle;
}
.brand-name {
    display: inline-block;
    font-weight: 800;
    font-size: 17px;
    vertical-align: middle;
}
.brand-sub {
    color: #A7A7A7;
    font-size: 11px;
    margin: 8px 0 0 52px;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}
.hero {
    padding: 34px 38px;
    border-radius: 22px;
    background: linear-gradient(112deg, #D92F7B 0%, #9B36B9 55%, #7136C7 100%);
    box-shadow: 0 15px 45px rgba(125, 40, 150, 0.18);
    margin: 4px 0 28px 0;
}
.hero-kicker {
    color: rgba(255,255,255,.82);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.hero h1 {
    color: white !important;
    font-size: clamp(30px, 4vw, 48px) !important;
    line-height: 1.12 !important;
    font-weight: 800 !important;
    margin: 0 0 13px 0 !important;
}
.hero p {
    color: rgba(255,255,255,.92) !important;
    font-size: 16px;
    margin: 0 !important;
    max-width: 900px;
}
.page-heading {
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -1.1px;
    margin: 4px 0 4px 0;
    color: #F7F7F7;
}
.page-subtitle {
    color: #A7A7A7;
    font-size: 14px;
    margin-bottom: 25px;
}
.section-title {
    font-size: 20px;
    font-weight: 750;
    color: #F5F5F5;
    margin: 24px 0 12px 0;
}
.info-card {
    background: #202020;
    border: 1px solid #383838;
    border-left: 5px solid #E83E8C;
    border-radius: 15px;
    padding: 17px 19px;
    min-height: 108px;
    margin-bottom: 12px;
}
.info-card .label {
    color: #BDBDBD;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 8px;
}
.info-card .value {
    color: #FAFAFA;
    font-size: 29px;
    font-weight: 800;
    line-height: 1.2;
}
.info-card .hint {
    color: #A7A7A7;
    font-size: 12px;
    margin-top: 6px;
}
.note-card {
    background: #202020;
    border: 1px solid #383838;
    border-radius: 14px;
    padding: 17px 19px;
    height: 100%;
}
.note-card b {
    display: block;
    color: #F5F5F5;
    margin-bottom: 8px;
}
.note-card span {
    color: #C5C5C5;
    font-size: 13px;
    line-height: 1.6;
}
div[data-testid="stMetric"] {
    background: #202020;
    border: 1px solid #383838;
    border-left: 5px solid #E83E8C;
    border-radius: 15px;
    padding: 17px 19px;
}
div[data-testid="stMetricLabel"] {
    color: #BDBDBD;
    font-weight: 600;
}
div[data-testid="stMetricValue"] {
    color: #FAFAFA;
    font-weight: 800;
}
div[data-testid="stTabs"] button {
    color: #D4D4D4;
}
.stButton > button, .stDownloadButton > button {
    border: 1px solid #E83E8C;
    background: linear-gradient(100deg, #D92F7B, #8B3DCE);
    color: white;
    border-radius: 10px;
    font-weight: 700;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #F472B6;
    color: white;
    background: linear-gradient(100deg, #E83E8C, #9B55DD);
}
div[data-testid="stDataFrame"] {
    border: 1px solid #383838;
    border-radius: 12px;
    overflow: hidden;
}
hr {
    border-color: #383838 !important;
}
.small-muted {
    color: #A7A7A7;
    font-size: 12px;
}
.footer {
    color: #888;
    font-size: 12px;
    text-align: center;
    padding: 22px 0 4px 0;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# FUNGSI BANTUAN
# =========================================================
@st.cache_data
def load_default_data():
    # Dataset repository menggunakan pemisah titik koma (;)
    return pd.read_csv("Mall_Customers.csv", sep=";")

@st.cache_data
def load_uploaded_data(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")

def section_title(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)

def metric_card(label, value, hint=""):
    st.markdown(
        f'<div class="info-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="hint">{hint}</div></div>',
        unsafe_allow_html=True,
    )

def page_header(title, subtitle):
    st.markdown(f'<div class="page-heading">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def style_plot(ax, title=None):
    ax.set_facecolor("#202020")
    ax.figure.set_facecolor("#202020")
    ax.tick_params(colors="#D4D4D4", labelsize=9)
    ax.xaxis.label.set_color("#D4D4D4")
    ax.yaxis.label.set_color("#D4D4D4")
    if title:
        ax.set_title(title, color="white", fontsize=12, fontweight="bold", pad=14)
    for spine in ax.spines.values():
        spine.set_color("#555555")
    ax.grid(axis="y", alpha=0.14, color="white")
    ax.set_axisbelow(True)

def get_numeric_data(data, features):
    clean = data[features].apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna()
    return clean

# =========================================================
# SIDEBAR DAN NAVIGASI
# =========================================================
intro_pages = [
    ("Beranda", "⌂  Beranda"),
    ("Tentang Dataset", "▤  Tentang Dataset"),
    ("Eksplorasi Data (EDA)", "▥  Eksplorasi Data (EDA)"),
]
model_pages = [
    ("Preprocessing", "☷  Preprocessing"),
    ("Reduksi Dimensi (PCA)", "◎  Reduksi Dimensi (PCA)"),
    ("Clustering K-Means", "✣  Clustering K-Means"),
    ("Modelling & Evaluasi", "♧  Modelling & Evaluasi"),
]
end_pages = [
    ("Kesimpulan & Saran", "✓  Kesimpulan & Saran"),
]

if "current_page" not in st.session_state:
    st.session_state.current_page = "Beranda"

def render_nav_section(title, items):
    st.markdown(
        f'<div class="nav-section-title">{title}</div>',
        unsafe_allow_html=True,
    )
    for page_name, label in items:
        if st.button(
            label,
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if st.session_state.current_page == page_name else "secondary",
        ):
            st.session_state.current_page = page_name
            st.rerun()

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <span class="brand-mark">🛍️</span>
      <span class="brand-name">Mall Insights</span>
      <div class="brand-sub">UAS Machine Learning</div>
    </div>
    """, unsafe_allow_html=True)

    render_nav_section("PENGANTAR", intro_pages)
    st.markdown('<div class="nav-group-gap"></div>', unsafe_allow_html=True)
    render_nav_section("PENGOLAHAN & MODEL", model_pages)
    st.markdown('<div class="nav-group-gap"></div>', unsafe_allow_html=True)
    render_nav_section("PENERAPAN", end_pages)

    st.markdown("---")
    st.markdown("**TUGAS MACHINE LEARNING**")
    st.caption("Segmentasi Pelanggan Mall – Dataset Mall Customers")
    st.markdown("**Disusun oleh**")
    st.caption("1. Fanya Rizqita Nasution (241011402811)")
    st.caption("2. Nazwa Salsabina (241011400841)")
    
    st.markdown("---")
    st.markdown("**SUMBER DATA**")
    uploaded_file = st.file_uploader("Unggah file CSV (opsional)", type=["csv"])

page = st.session_state.current_page

# =========================================================
# LOAD DATASET
# =========================================================
try:
    if uploaded_file is not None:
        df = load_uploaded_data(uploaded_file.getvalue())
        source_label = "Dataset yang diunggah"
    else:
        df = load_default_data()
        source_label = "Dataset bawaan repository"
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

df.columns = df.columns.astype(str).str.strip()

required_columns = [
    "CustomerID",
    "Genre",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    st.error("Kolom dataset tidak sesuai. Kolom yang belum ditemukan: " + ", ".join(missing_columns))
    st.info("Pastikan menggunakan dataset Mall Customers dengan lima kolom standar.")
    st.stop()

numeric_columns = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# =========================================================
# HEADER BERANDA / HEADER HALAMAN
# =========================================================
if page == "Beranda":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">UAS MACHINE LEARNING • DATA SCIENCE PROJECT</div>
      <h1>🛍️ Mall Customer Segmentation</h1>
      <p>Analisis eksplorasi data dan pengelompokan pelanggan menggunakan
      algoritma K-Means Clustering untuk memahami pola belanja pelanggan.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="small-muted">UAS MACHINE LEARNING &nbsp; / &nbsp; MALL CUSTOMER SEGMENTATION</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

# =========================================================
# BERANDA
# =========================================================
if page == "Beranda":
    st.markdown("## Tentang Proyek")
    st.write(
        "Aplikasi ini digunakan untuk menganalisis karakteristik pelanggan pusat "
        "perbelanjaan berdasarkan usia, jenis kelamin, pendapatan tahunan, dan "
        "skor pengeluaran. Proses analisis meliputi EDA, preprocessing, reduksi "
        "dimensi dengan PCA, clustering K-Means, serta evaluasi kualitas cluster."
    )

    valid_numeric = df[numeric_columns].dropna()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("TOTAL PELANGGAN", f"{len(df):,}", "Jumlah baris pada dataset")
    with c2:
        metric_card("JUMLAH ATRIBUT", str(df.shape[1]), "Kolom yang tersedia")
    with c3:
        metric_card("MISSING VALUES", f"{int(df.isna().sum().sum()):,}", "Nilai kosong pada seluruh data")
    with c4:
        metric_card("FITUR NUMERIK", str(len(numeric_columns)), "Fitur untuk analisis clustering")

    section_title("Tujuan Analisis")
    cols = st.columns(3)
    with cols[0]:
        st.markdown('<div class="note-card"><b>01 • Memahami Data</b><span>Menggunakan EDA untuk melihat distribusi, statistik, dan hubungan antarfitur pelanggan.</span></div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div class="note-card"><b>02 • Membentuk Segmentasi</b><span>Menggunakan standardisasi dan K-Means untuk mengelompokkan pelanggan berdasarkan kemiripan karakteristik.</span></div>', unsafe_allow_html=True)
    with cols[2]:
        st.markdown('<div class="note-card"><b>03 • Evaluasi Model</b><span>Mengukur kualitas cluster menggunakan Silhouette Score, Davies-Bouldin, dan Calinski-Harabasz.</span></div>', unsafe_allow_html=True)

    section_title("Preview Dataset", f"Sumber data: {source_label}")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

# =========================================================
# TENTANG DATASET
# =========================================================
elif page == "Tentang Dataset":
    page_header("Tentang Dataset", "Mengenal struktur dan atribut pada dataset Mall Customers.")
    st.write(
        "Dataset Mall Customers berisi data pelanggan yang dapat digunakan untuk "
        "mempelajari karakteristik dan pola pengeluaran. Setiap baris mewakili "
        "satu pelanggan, sedangkan kolom berisi informasi demografis dan perilaku belanja."
    )
    desc = pd.DataFrame({
        "Atribut": required_columns,
        "Keterangan": [
            "Nomor identitas unik setiap pelanggan.",
            "Jenis kelamin pelanggan.",
            "Usia pelanggan dalam tahun.",
            "Pendapatan tahunan dalam ribuan dolar (k$).",
            "Skor pengeluaran pelanggan pada skala 1–100.",
        ],
        "Tipe Data": [str(df[c].dtype) for c in required_columns],
    })
    a, b, c = st.columns(3)
    metric_card("JUMLAH BARIS", f"{df.shape[0]:,}", "Jumlah observasi")
    metric_card("JUMLAH KOLOM", str(df.shape[1]), "Jumlah atribut")
    metric_card("DATA DUPLIKAT", f"{int(df.duplicated().sum()):,}", "Baris duplikat")
    section_title("Keterangan Atribut")
    st.dataframe(desc, use_container_width=True, hide_index=True)
    section_title("Data Lengkap")
    st.dataframe(df, use_container_width=True, hide_index=True)

# =========================================================
# EDA
# =========================================================
elif page == "Eksplorasi Data (EDA)":
    page_header("Eksplorasi Data (EDA)", "Melihat pola, distribusi, dan hubungan antaratribut sebelum pemodelan.")
    valid = df[numeric_columns].dropna()
    m1, m2, m3 = st.columns(3)
    m1.metric("Rata-rata usia", f"{valid['Age'].mean():.1f} tahun" if len(valid) else "-")
    m2.metric("Rata-rata pendapatan", f"{valid['Annual Income (k$)'].mean():.1f} k$")
    m3.metric("Rata-rata spending score", f"{valid['Spending Score (1-100)'].mean():.1f}")

    section_title("Statistik Deskriptif")
    st.dataframe(valid.describe().T.round(2), use_container_width=True)

    left, right = st.columns(2)
    with left:
        section_title("Komposisi Genre")
        genre_counts = df["Genre"].fillna("Tidak diketahui").value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(genre_counts.index.astype(str), genre_counts.values, color=[PINK, PURPLE, "#38BDF8"][:len(genre_counts)])
        ax.set_ylabel("Jumlah pelanggan")
        style_plot(ax, "Jumlah Pelanggan Berdasarkan Genre")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        section_title("Distribusi Usia")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(valid["Age"], bins=18, color=PURPLE, edgecolor="#202020", alpha=.95)
        ax.set_xlabel("Usia")
        ax.set_ylabel("Frekuensi")
        style_plot(ax, "Distribusi Usia Pelanggan")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    left, right = st.columns(2)
    with left:
        section_title("Pendapatan vs Spending Score")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(valid["Annual Income (k$)"], valid["Spending Score (1-100)"],
                   color=PINK, alpha=.75, edgecolors="none", s=48)
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        style_plot(ax, "Hubungan Pendapatan dan Skor Belanja")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        section_title("Korelasi Antar Fitur")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(valid.corr(), annot=True, cmap="rocket", fmt=".2f",
                    linewidths=.6, linecolor="#333333", ax=ax,
                    cbar_kws={"shrink": .8})
        ax.set_title("Correlation Heatmap", color="white", fontweight="bold", pad=12)
        ax.tick_params(colors="#D4D4D4")
        fig.patch.set_facecolor("#202020")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    section_title("Distribusi Fitur")
    selected_feature = st.selectbox("Pilih fitur numerik", numeric_columns)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.hist(valid[selected_feature], bins=22, color=PURPLE, edgecolor="#202020")
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Frekuensi")
    style_plot(ax, f"Distribusi {selected_feature}")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    section_title("Pemeriksaan Missing Values")
    missing = df.isna().sum().rename("Jumlah Missing Values").to_frame()
    st.dataframe(missing, use_container_width=True)

# =========================================================
# PREPROCESSING
# =========================================================
elif page == "Preprocessing":
    page_header("Preprocessing", "Menyiapkan data agar memiliki format dan skala yang sesuai untuk K-Means.")
    st.markdown("### Tahapan preprocessing")
    cards = st.columns(3)
    with cards[0]:
        st.markdown('<div class="note-card"><b>01 • Pemeriksaan Data</b><span>Mengecek nilai kosong, duplikasi, dan tipe data.</span></div>', unsafe_allow_html=True)
    with cards[1]:
        st.markdown('<div class="note-card"><b>02 • Pemilihan Fitur</b><span>CustomerID tidak digunakan karena hanya berfungsi sebagai identitas.</span></div>', unsafe_allow_html=True)
    with cards[2]:
        st.markdown('<div class="note-card"><b>03 • Standardisasi</b><span>StandardScaler menyamakan skala fitur numerik sebelum menghitung jarak.</span></div>', unsafe_allow_html=True)

    x1, x2, x3 = st.columns(3)
    x1.metric("Data Duplikat", f"{int(df.duplicated().sum())}")
    x2.metric("Missing Values", f"{int(df[numeric_columns].isna().sum().sum())}")
    x3.metric("Data Valid Numerik", f"{len(df[numeric_columns].dropna())}")

    clean = get_numeric_data(df, numeric_columns)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean)
    scaled_df = pd.DataFrame(scaled, columns=numeric_columns, index=clean.index)

    section_title("Data Sebelum Standardisasi")
    st.dataframe(clean.head(10), use_container_width=True)
    section_title("Data Setelah Standardisasi (StandardScaler)")
    st.dataframe(scaled_df.head(10).round(3), use_container_width=True)
    section_title("Perbandingan Skala")
    comparison = pd.DataFrame({
        "Rata-rata sebelum": clean.mean(),
        "Std sebelum": clean.std(),
        "Rata-rata sesudah": scaled_df.mean(),
        "Std sesudah": scaled_df.std(),
    }).round(3)
    st.dataframe(comparison, use_container_width=True)
    st.caption("Catatan: standardisasi dihitung dari fitur numerik yang memiliki nilai lengkap. CustomerID tidak disertakan.")

# =========================================================
# PCA
# =========================================================
elif page == "Reduksi Dimensi (PCA)":
    page_header("Reduksi Dimensi (PCA)", "Mengubah fitur numerik menjadi komponen utama untuk melihat pola data.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="note-card"><b>Scaling wajib</b><span>StandardScaler digunakan sebelum PCA karena PCA sensitif terhadap perbedaan skala.</span></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="note-card"><b>Komponen utama</b><span>PCA merangkum variasi data ke dalam komponen yang lebih sedikit.</span></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="note-card"><b>Visualisasi</b><span>Proyeksi dua dimensi membantu melihat sebaran dan pola data.</span></div>', unsafe_allow_html=True)

    pca_features = st.multiselect(
        "Pilih fitur untuk PCA",
        numeric_columns,
        default=numeric_columns,
    )
    if len(pca_features) < 2:
        st.warning("Pilih minimal dua fitur untuk menjalankan PCA.")
    else:
        pca_data = get_numeric_data(df, pca_features)
        if len(pca_data) < 2:
            st.warning("Data valid tidak cukup untuk PCA.")
        else:
            pca_scaler = StandardScaler()
            pca_scaled = pca_scaler.fit_transform(pca_data)
            pca_model = PCA()
            transformed = pca_model.fit_transform(pca_scaled)
            ratios = pca_model.explained_variance_ratio_
            cumulative = np.cumsum(ratios)
            target = st.slider("Target varians yang dipertahankan", 0.70, 0.99, 0.95, 0.01)
            n_components = int(np.searchsorted(cumulative, target) + 1)
            n_components = min(n_components, len(pca_features))

            p1, p2, p3 = st.columns(3)
            p1.metric("Fitur Asli", str(len(pca_features)))
            p2.metric("Komponen untuk target", str(n_components))
            p3.metric("Varians dengan komponen terpilih", f"{cumulative[n_components-1]*100:.2f}%")

            left, right = st.columns(2)
            with left:
                section_title("Scree Plot")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(range(1, len(ratios)+1), ratios*100, marker="o", color=PINK, linewidth=2)
                ax.set_xlabel("Komponen Utama")
                ax.set_ylabel("Varians Dijelaskan (%)")
                style_plot(ax, "Varians Setiap Komponen")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with right:
                section_title("Varians Kumulatif")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(range(1, len(cumulative)+1), cumulative*100, marker="o", color=PURPLE, linewidth=2)
                ax.axhline(target*100, color="#F59E0B", linestyle="--", label=f"Target {target:.0%}")
                ax.set_xlabel("Jumlah Komponen")
                ax.set_ylabel("Varians Kumulatif (%)")
                ax.legend(facecolor="#202020", labelcolor="white")
                style_plot(ax, "Varians Kumulatif PCA")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            section_title("Proyeksi PCA 2 Dimensi")
            if transformed.shape[1] >= 2:
                fig, ax = plt.subplots(figsize=(10, 4.5))
                ax.scatter(transformed[:, 0], transformed[:, 1], color=PINK, alpha=.7, s=40)
                ax.set_xlabel(f"PC1 ({ratios[0]*100:.1f}%)")
                ax.set_ylabel(f"PC2 ({ratios[1]*100:.1f}%)")
                style_plot(ax, "Proyeksi Data pada Komponen Utama")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            variance_table = pd.DataFrame({
                "Komponen": [f"PC{i+1}" for i in range(len(ratios))],
                "Varians Dijelaskan (%)": np.round(ratios*100, 3),
                "Varians Kumulatif (%)": np.round(cumulative*100, 3),
            })
            section_title("Tabel Varians PCA")
            st.dataframe(variance_table, use_container_width=True, hide_index=True)

# =========================================================
# CLUSTERING K-MEANS
# =========================================================
elif page == "Clustering K-Means":
    page_header("Clustering K-Means", "Mengelompokkan pelanggan berdasarkan kemiripan karakteristik belanja.")
    cluster_features = st.multiselect(
        "Pilih fitur untuk clustering",
        numeric_columns,
        default=["Annual Income (k$)", "Spending Score (1-100)"],
        key="cluster_features",
    )
    k_value = st.slider("Jumlah cluster (K)", 2, 10, 5, key="cluster_k")

    if len(cluster_features) < 2:
        st.warning("Pilih minimal dua fitur untuk menjalankan clustering.")
    else:
        cluster_data = get_numeric_data(df, cluster_features)
        if len(cluster_data) <= k_value:
            st.error("Jumlah data valid harus lebih banyak daripada jumlah cluster.")
        else:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(cluster_data)
            model = KMeans(n_clusters=k_value, random_state=42, n_init=10)
            labels = model.fit_predict(X_scaled)
            result = df.loc[cluster_data.index].copy()
            result["Cluster"] = labels
            st.success(f"Clustering berhasil: {len(result)} pelanggan dibagi ke dalam {k_value} cluster.")

            q1, q2, q3 = st.columns(3)
            q1.metric("Jumlah Cluster", str(k_value))
            q2.metric("Data Dianalisis", f"{len(result):,}")
            q3.metric("Fitur Digunakan", str(len(cluster_features)))

            section_title("Visualisasi Hasil Clustering")
            x_feature, y_feature = cluster_features[0], cluster_features[1]
            fig, ax = plt.subplots(figsize=(10, 5))
            for cluster_id in sorted(result["Cluster"].unique()):
                subset = result[result["Cluster"] == cluster_id]
                ax.scatter(subset[x_feature], subset[y_feature], s=55, alpha=.82,
                           color=PALETTE[cluster_id % len(PALETTE)],
                           label=f"Cluster {cluster_id}")
            ax.set_xlabel(x_feature)
            ax.set_ylabel(y_feature)
            ax.legend(facecolor="#202020", labelcolor="white", frameon=True)
            style_plot(ax, "Peta Segmentasi Pelanggan")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            counts = result["Cluster"].value_counts().sort_index()
            left, right = st.columns(2)
            with left:
                section_title("Jumlah Anggota Setiap Cluster")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.bar([f"C{i}" for i in counts.index], counts.values,
                       color=[PALETTE[i % len(PALETTE)] for i in counts.index])
                ax.set_ylabel("Jumlah pelanggan")
                style_plot(ax, "Distribusi Anggota Cluster")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with right:
                section_title("Profil Rata-rata Cluster")
                profile = result.groupby("Cluster")[cluster_features].mean().round(2)
                st.dataframe(profile, use_container_width=True)

            section_title("Hasil Pengelompokan Data")
            st.dataframe(result, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download hasil clustering (CSV)",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="mall_customers_clustered.csv",
                mime="text/csv",
            )

# =========================================================
# MODELLING DAN EVALUASI
# =========================================================
elif page == "Modelling & Evaluasi":
    page_header("Modelling & Evaluasi", "Mengukur kualitas hasil clustering menggunakan tiga metrik evaluasi.")
    eval_features = st.multiselect(
        "Pilih fitur evaluasi",
        numeric_columns,
        default=["Annual Income (k$)", "Spending Score (1-100)"],
        key="eval_features",
    )
    eval_k = st.slider("Jumlah cluster untuk evaluasi", 2, 10, 5, key="eval_k")

    if len(eval_features) < 2:
        st.warning("Pilih minimal dua fitur untuk evaluasi.")
    else:
        eval_data = get_numeric_data(df, eval_features)
        if len(eval_data) <= eval_k:
            st.error("Jumlah data valid harus lebih banyak daripada jumlah cluster.")
        else:
            eval_scaled = StandardScaler().fit_transform(eval_data)
            eval_model = KMeans(n_clusters=eval_k, random_state=42, n_init=10)
            eval_labels = eval_model.fit_predict(eval_scaled)
            if len(np.unique(eval_labels)) > 1:
                sil = silhouette_score(eval_scaled, eval_labels)
                dbi = davies_bouldin_score(eval_scaled, eval_labels)
                chi = calinski_harabasz_score(eval_scaled, eval_labels)

                a, b, c = st.columns(3)
                a.metric("Silhouette Score", f"{sil:.4f}", help="Semakin mendekati 1 umumnya semakin baik.")
                b.metric("Davies-Bouldin Index", f"{dbi:.4f}", help="Semakin kecil umumnya semakin baik.")
                c.metric("Calinski-Harabasz", f"{chi:.2f}", help="Semakin besar umumnya semakin baik.")

                section_title("Cara Membaca Metrik")
                expl = st.columns(3)
                with expl[0]:
                    st.markdown('<div class="note-card"><b>Silhouette Score</b><span>Mengukur seberapa dekat data dengan cluster sendiri dibanding cluster lain. Nilai mendekati 1 menunjukkan pemisahan lebih baik.</span></div>', unsafe_allow_html=True)
                with expl[1]:
                    st.markdown('<div class="note-card"><b>Davies-Bouldin Index</b><span>Mengukur kemiripan antarcluster. Nilai yang lebih rendah menunjukkan cluster cenderung lebih kompak dan terpisah.</span></div>', unsafe_allow_html=True)
                with expl[2]:
                    st.markdown('<div class="note-card"><b>Calinski-Harabasz</b><span>Membandingkan variasi antarcluster dan dalam cluster. Nilai lebih tinggi umumnya menunjukkan pemisahan lebih baik.</span></div>', unsafe_allow_html=True)

                profile_df = eval_data.copy()
                profile_df["Cluster"] = eval_labels
                profile = profile_df.groupby("Cluster")[eval_features].mean().round(2)
                section_title("Profil Rata-rata Setiap Cluster")
                st.dataframe(profile, use_container_width=True)

                count_df = pd.Series(eval_labels).value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah Pelanggan")
                section_title("Jumlah Anggota Cluster")
                fig, ax = plt.subplots(figsize=(9, 3.8))
                ax.bar(count_df["Cluster"].astype(str), count_df["Jumlah Pelanggan"],
                       color=[PALETTE[i % len(PALETTE)] for i in count_df["Cluster"]])
                ax.set_xlabel("Cluster")
                ax.set_ylabel("Jumlah pelanggan")
                style_plot(ax, "Perbandingan Jumlah Anggota Cluster")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.warning("Metrik tidak dapat dihitung karena model hanya menghasilkan satu cluster.")

# =========================================================
# KESIMPULAN DAN SARAN
# =========================================================
elif page == "Kesimpulan & Saran":
    page_header("Kesimpulan & Saran", "Ringkasan proses analisis dan pengembangan yang dapat dilakukan selanjutnya.")
    st.markdown("""
    <div class="note-card">
      <b>Kesimpulan</b>
      <span>Dataset Mall Customers dapat digunakan untuk memahami karakteristik pelanggan
      berdasarkan usia, pendapatan tahunan, dan spending score. EDA membantu melihat
      pola dan hubungan antarfitur. StandardScaler menyamakan skala fitur sebelum
      K-Means dijalankan, sedangkan K-Means mengelompokkan pelanggan berdasarkan
      kemiripan karakteristiknya.</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="note-card">
      <b>Saran</b>
      <span>Pengujian sebaiknya dilakukan dengan beberapa pilihan jumlah cluster dan
      dibandingkan menggunakan metrik evaluasi. Hasil segmentasi dapat dikembangkan
      menjadi strategi pemasaran yang berbeda untuk setiap kelompok pelanggan.
      Analisis juga dapat diperluas dengan menambahkan data transaksi agar hasil
      segmentasi lebih menggambarkan perilaku pelanggan.</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.info("Catatan: hasil segmentasi dipengaruhi oleh fitur dan jumlah cluster yang dipilih. Interpretasi akhir perlu disesuaikan dengan profil cluster dan nilai metrik yang muncul.")

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.markdown(
    '<div class="footer">MALL CUSTOMER SEGMENTATION &nbsp; • &nbsp; UAS MACHINE LEARNING'
    '<br>Built with Streamlit, Pandas, Matplotlib, Seaborn & Scikit-learn</div>',
    unsafe_allow_html=True,
)
