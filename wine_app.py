import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Kualitas Wine", page_icon="🍷", layout="centered"
)

MODEL_PATH = "model_wine_pipeline.pkl"
FITUR = [
    "alcohol",
    "volatile acidity",
    "sulphates",
    "citric acid",
    "density",
]

# Rentang wajar berdasarkan dataset latih
RENTANG_LATIH = {
    "alcohol": (8.4, 14.9),
    "volatile acidity": (0.12, 1.58),
    "sulphates": (0.33, 2.00),
    "citric acid": (0.00, 1.00),
    "density": (0.9900, 1.0040),
}


@st.cache_resource
def muat_model(path):
  return joblib.load(path)


def kategori_kualitas(skor):
  if skor < 5.0:
    return "Rendah (Below Average)"
  elif skor < 6.5:
    return "Sedang (Average)"
  return "Tinggi (Premium Quality)"


# Penanganan error pemuatan model
try:
  model = muat_model(MODEL_PATH)
except FileNotFoundError:
  st.error(
      f"File model '{MODEL_PATH}' tidak ditemukan. Pastikan berada satu folder"
      " dengan aplikasi."
  )
  st.stop()
except Exception as e:
  st.error(f"Gagal memuat model: {e}")
  st.stop()

st.title("🍷 Prediksi Kualitas Red Wine")
st.write(
    "Masukkan 5 parameter kimiawi wine untuk memprediksi skor kualitas (skala"
    " 0–10)."
)

# Sidebar informasi singkat model
# Sidebar informasi singkat model
with st.sidebar:
  st.header("ℹ️ Informasi Model")
  st.markdown("""
    - **Algoritma:** Multiple Linear Regression + StandardScaler
    - **Dataset:** Red Wine Quality (1.599 baris)
    - **Jumlah Fitur:** 5 Atribut Kimia
    - **Target:** Quality (Skor 3–8)
    - **Metrik Evaluasi:**
      - **MAE:** 0.5191
      - **RMSE:** 0.6329
      - **R²:** 0.3870
    """)

# 5 Input Numerik
col1, col2 = st.columns(2)
with col1:
  alcohol_input = st.text_input("Alcohol (%)", value="10.5")
  volatile_acidity = st.number_input(
      "Volatile Acidity (g/dm³)",
      min_value=0.0,
      max_value=2.0,
      value=0.50,
      step=0.01,
  )
  sulphates = st.number_input(
      "Sulphates (g/dm³)", min_value=0.0, max_value=3.0, value=0.65, step=0.01
  )
with col2:
  citric_acid = st.number_input(
      "Citric Acid (g/dm³)",
      min_value=0.0,
      max_value=1.5,
      value=0.25,
      step=0.01,
  )
  density = st.number_input(
      "Density (g/cm³)",
      min_value=0.9000,
      max_value=1.1000,
      value=0.9967,
      step=0.0001,
      format="%.4f",
  )

if st.button("Prediksi Kualitas Wine", type="primary"):
  # Mengubah input teks alcohol menjadi angka (menangkap error jika diisi huruf)
  try:
    alcohol = float(alcohol_input.replace(",", "."))
  except ValueError:
    st.error(
        "Gagal memproses input: Nilai Alcohol harus berupa angka, bukan"
        " huruf/teks."
    )
    st.stop()

  nilai = {
      "alcohol": alcohol,
      "volatile acidity": volatile_acidity,
      "sulphates": sulphates,
      "citric acid": citric_acid,
      "density": density,
  }

  # Validasi input nol semua
  if alcohol == 0 and volatile_acidity == 0 and sulphates == 0:
    st.error("Parameter utama bernilai 0. Masukkan karakteristik wine yang valid.")
  else:
    # Peringatan jika input di luar rentang latih
    luar = [
        f
        for f, (bawah, atas) in RENTANG_LATIH.items()
        if not bawah <= nilai[f] <= atas
    ]
    if luar:
      st.warning(
          f"Input **{', '.join(luar)}** berada di luar rentang data latih."
          " Hasil prediksi mungkin kurang akurat."
      )

    # Inferensi dengan penanganan error
    try:
      df_input = pd.DataFrame([nilai], columns=FITUR)
      hasil = float(model.predict(df_input)[0])
    except Exception as e:
      st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")
    else:
      hasil = min(max(hasil, 0.0), 10.0)
      st.subheader("Hasil Prediksi")
      st.metric("Skor Kualitas Wine", f"{hasil:.2f} / 10")
      st.success(f"Kategori: **{kategori_kualitas(hasil)}**")

      # Visualisasi perbandingan input terhadap nilai rata-rata dataset (semua 5 parameter)
      rata_rata = [10.42, 0.53, 0.66, 0.27, 0.9967]
      grafik = pd.DataFrame(
          {
              "Input Pengguna": [
                  alcohol,
                  volatile_acidity,
                  sulphates,
                  citric_acid,
                  density,
              ],
              "Rata-rata Dataset": rata_rata,
          },
          index=[
              "Alcohol",
              "Volatile Acidity",
              "Sulphates",
              "Citric Acid",
              "Density",
          ],
      )
      st.write("**Perbandingan Parameter dengan Rata-Rata Dataset:**")
      st.bar_chart(grafik)
