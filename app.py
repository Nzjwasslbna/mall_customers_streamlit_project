import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")

st.title("🛍️ Mall Customer Segmentation")
st.markdown("Aplikasi EDA dan clustering pelanggan menggunakan dataset **Mall Customers**.")
st.sidebar.header("Pengaturan Analisis")
uploaded = st.sidebar.file_uploader("Unggah file CSV (opsional)", type=["csv"])
k = st.sidebar.slider("Jumlah cluster (K)", min_value=2, max_value=10, value=5)
use_features = st.sidebar.multiselect(
    "Pilih fitur untuk clustering",
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
    default=["Annual Income (k$)", "Spending Score (1-100)"]
)

@st.cache_data
def load_data(file):
    if file is None:
        data = pd.read_csv("Mall_Customers.csv", sep=None, engine="python")
    else:
        data = pd.read_csv(file, sep=None, engine="python")
    data.columns = data.columns.str.strip()
    return data

try:
    df = load_data(uploaded)
except Exception as e:
    st.error(f"File tidak dapat dibaca: {e}")
    st.stop()

required = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error("Kolom wajib tidak ditemukan: " + ", ".join(missing))
    st.info("Pastikan CSV memiliki kolom Age, Annual Income (k$), dan Spending Score (1-100).")
    st.stop()

st.subheader("1. Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah baris", f"{len(df):,}")
c2.metric("Jumlah kolom", f"{df.shape[1]}")
c3.metric("Missing values", f"{int(df.isna().sum().sum())}")
with st.expander("Lihat data", expanded=True):
    st.dataframe(df, use_container_width=True)
st.caption("Preview lima baris pertama")
st.dataframe(df.head(), use_container_width=True)

st.subheader("2. Exploratory Data Analysis (EDA)")
left, right = st.columns(2)
with left:
    st.markdown("**Statistik deskriptif**")
    st.dataframe(df.describe(include="all").T, use_container_width=True)
with right:
    st.markdown("**Informasi missing values**")
    miss = df.isna().sum().rename("Jumlah Missing").to_frame()
    st.dataframe(miss, use_container_width=True)

numeric = df.select_dtypes(include=np.number)
if not numeric.empty:
    st.markdown("**Distribusi fitur numerik**")
    chosen = st.selectbox("Pilih kolom untuk melihat distribusi", numeric.columns.tolist())
    fig, ax = plt.subplots()
    sns.histplot(df[chosen].dropna(), kde=True, ax=ax)
    ax.set_title(f"Distribusi {chosen}")
    st.pyplot(fig)
    plt.close(fig)

st.markdown("**Korelasi antar fitur numerik**")
if numeric.shape[1] >= 2:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.subheader("3. Persiapan Data dan Clustering")
if not use_features:
    st.warning("Pilih minimal satu fitur.")
    st.stop()
if df[use_features].isna().any().any():
    st.warning("Baris yang memiliki nilai kosong pada fitur terpilih akan dihapus untuk proses clustering.")
model_data = df[use_features].dropna()
if len(model_data) <= k:
    st.error("Jumlah data valid harus lebih besar dari jumlah cluster.")
    st.stop()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(model_data)
model = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = model.fit_predict(X_scaled)
result = df.loc[model_data.index].copy()
result["Cluster"] = labels
st.write(f"Data yang digunakan: **{len(result)}** baris. Fitur distandardisasi menggunakan StandardScaler sebelum K-Means.")

st.subheader("4. Visualisasi Hasil Cluster")
if len(use_features) >= 2:
    xcol = use_features[0]
    ycol = use_features[1]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=result, x=xcol, y=ycol, hue="Cluster", palette="tab10", s=75, ax=ax)
    ax.set_title("Hasil Segmentasi Pelanggan")
    st.pyplot(fig)
    plt.close(fig)
else:
    pca = PCA(n_components=1)
    result["Komponen"] = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots()
    sns.stripplot(data=result, x="Cluster", y="Komponen", hue="Cluster", palette="tab10", legend=False, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.markdown("**Jumlah pelanggan per cluster**")
counts = result["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah Pelanggan")
st.dataframe(counts, use_container_width=True)
fig, ax = plt.subplots()
sns.barplot(data=counts, x="Cluster", y="Jumlah Pelanggan", hue="Cluster", palette="tab10", legend=False, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("5. Evaluasi Model (Metrics)")
if len(set(labels)) > 1 and len(set(labels)) < len(labels):
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    chi = calinski_harabasz_score(X_scaled, labels)
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Score", f"{sil:.3f}")
    m2.metric("Davies-Bouldin Index", f"{dbi:.3f}")
    m3.metric("Calinski-Harabasz", f"{chi:.2f}")
    st.caption("Silhouette semakin mendekati 1 umumnya semakin baik. Davies-Bouldin semakin kecil umumnya semakin baik. Calinski-Harabasz semakin besar umumnya semakin baik.")
else:
    st.warning("Metrik evaluasi tidak dapat dihitung untuk hasil cluster ini.")

st.subheader("6. Ringkasan Profil Cluster")
profile = result.groupby("Cluster")[use_features].mean().round(2)
st.dataframe(profile, use_container_width=True)
st.subheader("7. Unduh Hasil")
csv = result.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download hasil clustering (CSV)", csv, "mall_customers_clustered.csv", "text/csv")

st.divider()
st.caption("Dibuat dengan Python, Streamlit, Pandas, Seaborn, dan Scikit-learn.")
