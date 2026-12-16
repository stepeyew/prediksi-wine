# 🍷 Aplikasi Prediksi Kualitas Red Wine

Aplikasi web berbasis Streamlit untuk memprediksi skor kualitas *red wine* menggunakan model *Multiple Linear Regression* dan *StandardScaler*.

## Fitur Aplikasi
- Input 5 parameter kimiawi utama (*Alcohol, Volatile Acidity, Sulphates, Citric Acid, Density*).
- Validasi rentang data latih dan penanganan error otomatis.
- Visualisasi perbandingan parameter input terhadap rata-rata dataset.

## Cara Menjalankan Secara Lokal
1. Instal pustaka yang dibutuhkan: `pip install -r requirements.txt`
2. Jalankan aplikasi: `streamlit run wine_app.py`
