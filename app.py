import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# =========================================================
# 1. PENGATURAN HALAMAN DAN TAMPILAN
# =========================================================
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.markdown("""
<style>
    .main-title {
        padding: 28px 30px;
        border-radius: 18px;
        color: white;
        background: linear-gradient(110deg, #d63384, #7627b8);
        margin-bottom: 22px;
    }
    .main-title h1 { color: white; margin-bottom: 8px; }
    .main-title p { color: #fff; font-size: 17px; margin-bottom: 0; }
    .small-note { color: #9a9a9a; font-size: 13px; }
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 15px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 2. FUNGSI MEMBACA DATA
# =========================================================
@st.cache_data
def load_default_data():
    # Dataset bawaan repository GitHub menggunakan delimiter titik koma (;)
    return pd.read_csv("Mall_Customers.csv", sep=";")

@st.cache_data
def load_uploaded_data(file_bytes):
    # Otomatis membaca delimiter CSV yang diunggah
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")

# =========================================================
# 3. SIDEBAR DAN NAVIGASI
# =========================================================
st.sidebar.title("🛍️ Mall Customer")
st.sidebar.caption("UAS Machine Learning")
st.sidebar.markdown("---")

menu_group = {
    "Pengantar": [
        "Beranda",
        "Tentang Dataset",
        "Eksplorasi Data (EDA)"
    ],
    "Pengolahan & Model": [
        "Preprocessing",
        "Reduksi Dimensi (PCA)",
        "Clustering K-Means",
        "Modelling & Evaluasi"
    ],
    "Penutup": [
        "Kesimpulan & Saran"
    ]
}

menu_options = []
for group_name, pages in menu_group.items():
    st.sidebar.markdown(f"**{group_name}**")
    for page in pages:
        menu_options.append(page)

menu = st.sidebar.radio(
    "Pilih halaman",
    menu_options,
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**UAS Machine Learning**")
st.sidebar.caption("Analisis Segmentasi Pelanggan – Dataset Mall Customers")
st.sidebar.markdown("**Disusun oleh:**")
st.sidebar.write("1. Fanya Riqzita Nasution (241011402811)")
st.sidebar.write("2. Nazwa Salsabina (241011400841)")

# =========================================================
# 4. SUMBER DATA
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Unggah file CSV (opsional)",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = load_uploaded_data(uploaded_file.getvalue())
    else:
        df = load_default_data()
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

df.columns = df.columns.str.strip()

required_columns = [
    "CustomerID",
    "Genre",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    st.error(
        "Kolom dataset tidak sesuai. Kolom yang belum ditemukan: "
        + ", ".join(missing_columns)
    )
    st.info("Gunakan dataset Mall Customers dengan kolom CustomerID, Genre, Age, Annual Income (k$), dan Spending Score (1-100).")
    st.stop()

numeric_columns = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

# =========================================================
# 5. HEADER UMUM
# =========================================================
st.markdown("""
<div class="main-title">
    <h1>🛍️ Mall Customer Segmentation</h1>
    <p>UAS Machine Learning – Eksplorasi Data dan Segmentasi Pelanggan
    menggunakan algoritma K-Means Clustering.</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 6. HALAMAN BERANDA
# =========================================================
if menu == "Beranda":
    st.subheader("Selamat Datang")
    st.write(
        "Website ini dibuat untuk menganalisis data pelanggan pusat "
        "perbelanjaan dan mengelompokkan pelanggan berdasarkan kemiripan "
        "karakteristiknya. Proses analisis menggunakan EDA, standardisasi "
        "data, PCA, dan algoritma K-Means."
    )

    st.markdown("### Informasi Dataset")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah pelanggan", f"{len(df):,}")
    col2.metric("Jumlah atribut", f"{df.shape[1]}")
    col3.metric("Missing values", f"{int(df.isna().sum().sum())}")
    col4.metric("Fitur numerik", f"{len(numeric_columns)}")

    st.markdown("### Tujuan Project")
    st.markdown("""
    - Memahami karakteristik pelanggan melalui proses EDA.
    - Melakukan preprocessing dan standardisasi fitur numerik.
    - Mengelompokkan pelanggan menggunakan K-Means.
    - Mengevaluasi kualitas cluster menggunakan metrik clustering.
    - Menampilkan profil setiap kelompok pelanggan sebagai bahan analisis.
    """)

    st.markdown("### Identitas Kelompok")
    st.info(
        "Silakan ganti Nama Anggota 1, Nama Anggota 2, dan NIM pada bagian "
        "sidebar di kode app.py sesuai identitas kelompok."
    )

    st.markdown("### Preview Dataset")
    st.dataframe(df.head(10), use_container_width=True)

# =========================================================
# 7. HALAMAN TENTANG DATASET
# =========================================================
elif menu == "Tentang Dataset":
    st.subheader("Tentang Dataset Mall Customers")
    st.write(
        "Dataset Mall Customers berisi informasi pelanggan, seperti usia, "
        "jenis kelamin, pendapatan tahunan, dan spending score. Data ini "
        "dapat digunakan untuk melihat pola perilaku belanja dan melakukan "
        "segmentasi pelanggan."
    )

    description = pd.DataFrame({
        "Nama Kolom": required_columns,
        "Keterangan": [
            "Nomor identitas unik pelanggan.",
            "Jenis kelamin pelanggan.",
            "Usia pelanggan dalam tahun.",
            "Pendapatan tahunan dalam ribuan dolar (k$).",
            "Skor pengeluaran pelanggan pada skala 1–100."
        ],
        "Tipe Data": [str(df[col].dtype) for col in required_columns]
    })
    st.markdown("### Keterangan Atribut")
    st.dataframe(description, use_container_width=True)

    st.markdown("### Informasi Dataset")
    st.write(f"- Jumlah baris: **{df.shape[0]}**")
    st.write(f"- Jumlah kolom: **{df.shape[1]}**")
    st.write(f"- Jumlah data duplikat: **{int(df.duplicated().sum())}**")
    st.write(f"- Total missing values: **{int(df.isna().sum().sum())}**")
    st.markdown("### Data Lengkap")
    st.dataframe(df, use_container_width=True)

# =========================================================
# 8. HALAMAN EDA
# =========================================================
elif menu == "Eksplorasi Data (EDA)":
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("EDA dilakukan untuk memahami isi, sebaran, dan hubungan antaratribut pada dataset.")

    st.markdown("### Statistik Deskriptif")
    st.dataframe(df[numeric_columns].describe().T, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("### Distribusi Genre")
        genre_count = df["Genre"].value_counts()
        fig, ax = plt.subplots()
        ax.bar(genre_count.index.astype(str), genre_count.values)
        ax.set_xlabel("Genre")
        ax.set_ylabel("Jumlah pelanggan")
        ax.set_title("Jumlah Pelanggan Berdasarkan Genre")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Rata-rata Fitur Numerik")
        mean_values = df[numeric_columns].mean()
        fig, ax = plt.subplots()
        ax.bar(mean_values.index, mean_values.values)
        ax.set_ylabel("Nilai rata-rata")
        ax.set_title("Rata-rata Atribut Numerik")
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Distribusi Setiap Fitur")
    selected_eda = st.selectbox("Pilih fitur", numeric_columns)
    fig, ax = plt.subplots()
    ax.hist(df[selected_eda].dropna(), bins=20, edgecolor="black")
    ax.set_xlabel(selected_eda)
    ax.set_ylabel("Frekuensi")
    ax.set_title(f"Distribusi {selected_eda}")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Korelasi Antar Fitur")
    corr = df[numeric_columns].corr()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Pemeriksaan Missing Values")
    missing_table = df.isna().sum().rename("Jumlah Missing Values").to_frame()
    st.dataframe(missing_table, use_container_width=True)

# =========================================================
# 9. HALAMAN PREPROCESSING
# =========================================================
elif menu == "Preprocessing":
    st.subheader("Preprocessing Data")
    st.write(
        "Preprocessing dilakukan sebelum clustering agar data siap digunakan "
        "oleh algoritma. CustomerID tidak digunakan sebagai fitur karena "
        "hanya berfungsi sebagai identitas pelanggan."
    )

    st.markdown("### Pemeriksaan Data")
    check1, check2, check3 = st.columns(3)
    check1.metric("Data duplikat", int(df.duplicated().sum()))
    check2.metric("Missing values", int(df.isna().sum().sum()))
    check3.metric("Jumlah data", len(df))

    st.markdown("### Pemilihan Fitur Numerik")
    st.write("Fitur yang dapat digunakan untuk analisis:")
    st.dataframe(df[numeric_columns].head(10), use_container_width=True)

    st.markdown("### Standardisasi dengan StandardScaler")
    clean_numeric = df[numeric_columns].dropna()
    scaler_preview = StandardScaler()
    scaled_preview = scaler_preview.fit_transform(clean_numeric)
    scaled_df = pd.DataFrame(
        scaled_preview,
        columns=numeric_columns,
        index=clean_numeric.index
    )
    st.write(
        "StandardScaler mengubah skala fitur agar memiliki rata-rata mendekati "
        "0 dan standar deviasi mendekati 1. Hal ini penting karena K-Means "
        "menggunakan jarak untuk menentukan kelompok."
    )
    st.dataframe(scaled_df.head(10), use_container_width=True)
    st.markdown("### Statistik Setelah Standardisasi")
    st.dataframe(scaled_df.describe().T, use_container_width=True)

# =========================================================
# 10. HALAMAN PCA
# =========================================================
elif menu == "Reduksi Dimensi (PCA)":
    st.subheader("Reduksi Dimensi dengan PCA")
    st.write(
        "Principal Component Analysis (PCA) digunakan untuk mereduksi fitur "
        "numerik menjadi dua komponen utama agar pola data lebih mudah "
        "divisualisasikan."
    )

    pca_features = st.multiselect(
        "Pilih fitur numerik untuk PCA",
        numeric_columns,
        default=["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    )

    if len(pca_features) < 2:
        st.warning("Pilih minimal dua fitur untuk menjalankan PCA.")
    else:
        pca_data = df[pca_features].dropna()
        pca_scaler = StandardScaler()
        pca_scaled = pca_scaler.fit_transform(pca_data)

        pca_model = PCA(n_components=2)
        pca_result = pca_model.fit_transform(pca_scaled)

        pca_df = pd.DataFrame(
            pca_result,
            columns=["PC1", "PC2"],
            index=pca_data.index
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(pca_df["PC1"], pca_df["PC2"], alpha=0.7)
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.set_title("Visualisasi PCA 2 Dimensi")
        st.pyplot(fig)
        plt.close(fig)

        pca_info = pd.DataFrame({
            "Komponen": ["PC1", "PC2"],
            "Variansi Dijelaskan": pca_model.explained_variance_ratio_
        })
        st.markdown("### Informasi Variansi PCA")
        st.dataframe(pca_info, use_container_width=True)
        st.metric(
            "Total Variansi Dijelaskan",
            f"{pca_model.explained_variance_ratio_.sum() * 100:.2f}%"
        )

# =========================================================
# 11. HALAMAN CLUSTERING K-MEANS
# =========================================================
elif menu == "Clustering K-Means":
    st.subheader("Clustering Menggunakan K-Means")
    st.write(
        "K-Means mengelompokkan pelanggan berdasarkan kemiripan nilai fitur "
        "yang dipilih. Jumlah cluster dapat diatur sesuai kebutuhan analisis."
    )

    cluster_features = st.multiselect(
        "Pilih fitur untuk clustering",
        numeric_columns,
        default=["Annual Income (k$)", "Spending Score (1-100)"]
    )
    k_value = st.slider("Jumlah cluster (K)", min_value=2, max_value=10, value=5)

    if len(cluster_features) < 2:
        st.warning("Pilih minimal dua fitur agar hasil cluster mudah divisualisasikan.")
    else:
        cluster_data = df[cluster_features].dropna()

        if len(cluster_data) <= k_value:
            st.error("Jumlah data valid harus lebih banyak daripada jumlah cluster.")
        else:
            cluster_scaler = StandardScaler()
            X_scaled = cluster_scaler.fit_transform(cluster_data)

            kmeans = KMeans(
                n_clusters=k_value,
                random_state=42,
                n_init=10
            )
            labels = kmeans.fit_predict(X_scaled)

            clustered_df = df.loc[cluster_data.index].copy()
            clustered_df["Cluster"] = labels

            st.success(
                f"Clustering berhasil dilakukan dengan {k_value} cluster "
                f"dan {len(clustered_df)} data pelanggan."
            )

            x_feature = cluster_features[0]
            y_feature = cluster_features[1]

            fig, ax = plt.subplots(figsize=(9, 5))
            scatter = ax.scatter(
                clustered_df[x_feature],
                clustered_df[y_feature],
                c=clustered_df["Cluster"],
                cmap="tab10",
                s=65,
                alpha=0.8
            )
            ax.set_xlabel(x_feature)
            ax.set_ylabel(y_feature)
            ax.set_title("Hasil Segmentasi Pelanggan dengan K-Means")
            legend = ax.legend(*scatter.legend_elements(), title="Cluster")
            ax.add_artist(legend)
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Jumlah Pelanggan per Cluster")
            counts = (
                clustered_df["Cluster"]
                .value_counts()
                .sort_index()
                .rename_axis("Cluster")
                .reset_index(name="Jumlah Pelanggan")
            )
            st.dataframe(counts, use_container_width=True)

            fig, ax = plt.subplots()
            ax.bar(counts["Cluster"].astype(str), counts["Jumlah Pelanggan"])
            ax.set_xlabel("Cluster")
            ax.set_ylabel("Jumlah pelanggan")
            ax.set_title("Jumlah Anggota Setiap Cluster")
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Hasil Data Clustering")
            st.dataframe(clustered_df, use_container_width=True)

            csv_result = clustered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download hasil clustering CSV",
                data=csv_result,
                file_name="mall_customers_clustered.csv",
                mime="text/csv"
            )

# =========================================================
# 12. HALAMAN MODELLING & EVALUASI
# =========================================================
elif menu == "Modelling & Evaluasi":
    st.subheader("Modelling dan Evaluasi K-Means")

    eval_features = st.multiselect(
        "Pilih fitur evaluasi",
        numeric_columns,
        default=["Annual Income (k$)", "Spending Score (1-100)"]
    )
    eval_k = st.slider(
        "Jumlah cluster untuk evaluasi",
        min_value=2,
        max_value=10,
        value=5,
        key="eval_k"
    )

    if len(eval_features) < 2:
        st.warning("Pilih minimal dua fitur untuk evaluasi.")
    else:
        eval_data = df[eval_features].dropna()

        if len(eval_data) <= eval_k:
            st.error("Jumlah data valid harus lebih banyak daripada jumlah cluster.")
        else:
            eval_scaler = StandardScaler()
            eval_scaled = eval_scaler.fit_transform(eval_data)

            eval_model = KMeans(
                n_clusters=eval_k,
                random_state=42,
                n_init=10
            )
            eval_labels = eval_model.fit_predict(eval_scaled)

            if len(np.unique(eval_labels)) > 1:
                sil = silhouette_score(eval_scaled, eval_labels)
                dbi = davies_bouldin_score(eval_scaled, eval_labels)
                chi = calinski_harabasz_score(eval_scaled, eval_labels)

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Silhouette Score", f"{sil:.4f}")
                metric2.metric("Davies-Bouldin Index", f"{dbi:.4f}")
                metric3.metric("Calinski-Harabasz", f"{chi:.2f}")

                st.markdown("### Interpretasi Metrik")
                st.write(
                    "- **Silhouette Score:** semakin mendekati 1, pemisahan cluster umumnya semakin baik."
                )
                st.write(
                    "- **Davies-Bouldin Index:** semakin kecil nilainya, cluster umumnya semakin kompak dan terpisah."
                )
                st.write(
                    "- **Calinski-Harabasz:** semakin besar nilainya, pemisahan antarcluster relatif semakin baik."
                )

                st.markdown("### Profil Rata-rata Setiap Cluster")
                profile_df = eval_data.copy()
                profile_df["Cluster"] = eval_labels
                profile = profile_df.groupby("Cluster")[eval_features].mean().round(2)
                st.dataframe(profile, use_container_width=True)

                st.markdown("### Perbandingan Jumlah Anggota Cluster")
                cluster_counts = (
                    pd.Series(eval_labels)
                    .value_counts()
                    .sort_index()
                    .rename_axis("Cluster")
                    .reset_index(name="Jumlah Pelanggan")
                )
                st.dataframe(cluster_counts, use_container_width=True)
            else:
                st.warning("Metrik tidak dapat dihitung karena hasil hanya membentuk satu cluster.")

# =========================================================
# 13. HALAMAN KESIMPULAN
# =========================================================
elif menu == "Kesimpulan & Saran":
    st.subheader("Kesimpulan dan Saran")

    st.markdown("### Kesimpulan")
    st.write(
        "Dataset Mall Customers dapat digunakan untuk memahami karakteristik "
        "pelanggan berdasarkan usia, pendapatan tahunan, dan spending score. "
        "Melalui EDA, pola dan hubungan antarfitur dapat diamati. StandardScaler "
        "membantu menyamakan skala fitur sebelum proses K-Means dilakukan. "
        "K-Means kemudian membagi pelanggan ke dalam beberapa cluster berdasarkan "
        "kemiripan karakteristik."
    )

    st.markdown("### Saran")
    st.write(
        "Jumlah cluster sebaiknya dibandingkan menggunakan beberapa nilai K "
        "dan dievaluasi dengan metrik clustering. Hasil segmentasi juga dapat "
        "digunakan sebagai bahan pertimbangan dalam menyusun strategi pemasaran "
        "yang berbeda untuk setiap kelompok pelanggan."
    )

    st.info(
        "Catatan: hasil segmentasi bergantung pada fitur dan jumlah cluster "
        "yang dipilih. Interpretasi akhir perlu disesuaikan dengan hasil metrik "
        "dan profil cluster yang muncul pada aplikasi."
    )

# =========================================================
# 14. FOOTER
# =========================================================
st.markdown("---")
st.caption("Mall Customer Segmentation | UAS Machine Learning | Dibangun menggunakan Streamlit, Pandas, Matplotlib, Seaborn, dan Scikit-learn.")
