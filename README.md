# Mall Customer Segmentation — Streamlit

Aplikasi EDA dan clustering K-Means dari dataset Mall Customers.

## Fitur
- Upload CSV atau memakai dataset bawaan.
- EDA: preview, statistik deskriptif, missing values, distribusi, korelasi.
- StandardScaler untuk standardisasi fitur.
- K-Means clustering dengan pilihan jumlah cluster.
- Visualisasi hasil, profil cluster, dan metrik Silhouette, Davies-Bouldin, Calinski-Harabasz.
- Download hasil clustering dalam CSV.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis ke Streamlit Community Cloud
1. Buat repository baru di GitHub.
2. Upload `app.py`, `requirements.txt`, `Mall_Customers.csv`, dan `README.md`.
3. Buka https://share.streamlit.io/ lalu masuk dengan akun GitHub.
4. Pilih **Create app**, pilih repository, branch `main`, dan file utama `app.py`.
5. Klik **Deploy**. Setelah proses selesai, Streamlit memberikan URL aplikasi publik.

Dataset bawaan dipisahkan dengan delimiter titik koma (`;`), dan aplikasi membaca delimiter secara otomatis.
