import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. Fungsi Bantuan untuk Pembersihan Data ---

def clean_semester(text):
    """Mengubah semester dari teks ke angka."""
    text = str(text).lower().strip()
    word_to_num = {
        'satu': 1, 'dua': 2, 'tiga': 3, 'empat': 4,
        'lima': 5, 'enam': 6, 'tujuh': 7, 'delapan': 8
    }
    return word_to_num.get(text, np.nan)

def clean_jumlah_buku(text):
    """Mengambil angka dari kolom jumlah buku."""
    text = str(text).lower()
    if 'jarang' in text:
        return 0
    # Menggunakan regex untuk menemukan angka pertama dalam string
    numbers = re.findall(r'\d+', text)
    return int(numbers[0]) if numbers else 0

def clean_durasi_membaca(text):
    """Mengonversi semua durasi ke menit."""
    text = str(text).lower().strip()
    if 'jam' in text:
        # Mengambil angka (bisa desimal) dan dikali 60
        numbers = re.findall(r'[\d\.]+', text)
        return float(numbers[0]) * 60 if numbers else 0
    elif 'menit' in text:
        numbers = re.findall(r'\d+', text)
        return int(numbers[0]) if numbers else 0
    return 0

def clean_target(text):
    """Mengubah target skala menjadi nilai rata-rata."""
    text = str(text).lower().strip()
    if 'skala 1-3' in text:
        return 2
    elif 'skala 4-6' in text:
        return 5
    elif 'skala 7-9' in text:
        return 8
    elif 'skala 10' in text:
        return 10
    else:
        return np.nan

# --- 2. Memuat dan Membersihkan Data ---

# Ganti 'dataset3.csv' dengan path file Anda jika perlu
file_path = 'dataset3.csv'
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: File tidak ditemukan di '{file_path}'. Pastikan file berada di direktori yang benar.")
    exit()

# Mengganti nama kolom agar lebih mudah diakses
df.columns = [
    'Nama', 'Jenis Kelamin', 'Nama PT', 'Jurusan', 'Semester',
    'Genre', 'Jumlah Buku', 'Alasan', 'Tempat', 'Durasi', 'Target'
]

# Terapkan fungsi pembersihan
df['Semester'] = df['Semester'].apply(clean_semester)
df['Jumlah Buku'] = df['Jumlah Buku'].apply(clean_jumlah_buku)
df['Durasi'] = df['Durasi'].apply(clean_durasi_membaca)
df['Target'] = df['Target'].apply(clean_target)

# Hapus baris yang memiliki nilai kosong setelah pembersihan
df.dropna(inplace=True)

# Hapus kolom yang tidak relevan untuk pemodelan
# Nama, PT, dan Jurusan terlalu unik dan bisa menyebabkan overfitting
df_model = df.drop(['Nama', 'Nama PT', 'Jurusan'], axis=1)


# --- 3. Pra-pemrosesan & Persiapan Model ---

# Pisahkan fitur (X) dan target (y)
X = df_model.drop('Target', axis=1)
y = df_model['Target']

# Identifikasi kolom numerik dan kategorikal
fitur_numerik = X.select_dtypes(include=np.number).columns.tolist()
fitur_kategorikal = X.select_dtypes(exclude=np.number).columns.tolist()

print("Fitur Numerik:", fitur_numerik)
print("Fitur Kategorikal:", fitur_kategorikal)

# Bagi data menjadi set latih (80%) dan set uji (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Buat pipeline pra-pemrosesan
# Untuk fitur numerik: lakukan penskalaan (StandardScaler)
# Untuk fitur kategorikal: lakukan encoding (OneHotEncoder)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), fitur_numerik),
        ('cat', OneHotEncoder(handle_unknown='ignore'), fitur_kategorikal)
    ])

# Buat pipeline model lengkap: pra-pemrosesan lalu model regresi
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', SGDRegressor(max_iter=1000, tol=1e-3, random_state=42, eta0=0.01))
])


# --- 4. Melatih Model ---

print("\n--- Memulai Pelatihan Model ---")
model_pipeline.fit(X_train, y_train)
print("--- Pelatihan Selesai ---")


# --- 5. Evaluasi Model ---

print("\n--- Mengevaluasi Model pada Data Uji ---")
# Lakukan prediksi pada data uji
y_pred = model_pipeline.predict(X_test)

# Hitung metrik performa
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R²): {r2:.2f}")

print("\n--- Analisis Performa ---")
if r2 < 0:
    print("Performa model sangat buruk (R² negatif). Model lebih buruk daripada hanya menebak rata-rata.")
elif r2 < 0.3:
    print(f"Performa model rendah (R² = {r2*100:.1f}%). Hanya sedikit variasi data yang bisa dijelaskan model.")
elif r2 < 0.6:
    print(f"Performa model cukup (R² = {r2*100:.1f}%). Model dapat menjelaskan sebagian variasi data.")
else:
    print(f"Performa model baik (R² = {r2*100:.1f}%). Model dapat menjelaskan mayoritas variasi data.")

# Menampilkan beberapa contoh prediksi vs nilai aktual
print("\n--- Contoh Prediksi vs Aktual ---")
comparison_df = pd.DataFrame({'Nilai Aktual': y_test, 'Hasil Prediksi': y_pred.round(2)})
print(comparison_df.head())