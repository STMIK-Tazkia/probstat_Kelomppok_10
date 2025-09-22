import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

# --- 1. Memuat Data dari File CSV ---
try:
    # Nama file harus sesuai persis, termasuk kapitalisasinya.
    df = pd.read_csv('dataset3.csv')
    print("✅ File 'dataset3.csv' berhasil dimuat.\n")
except FileNotFoundError:
    print("❌ Error: File 'dataset3.csv' tidak ditemukan.")
    print("Pastikan file CSV berada di folder yang sama dengan script Python ini.")
    exit()

# --- 2. Pembersihan dan Transformasi Data (Data Cleaning) ---
print("🧹 Memulai proses pembersihan data...")

# Salin dataframe untuk menjaga data asli
df_cleaned = df.copy()

# Kamus untuk konversi semester dari teks ke angka
semester_map = {
    'satu': 1, 'dua': 2, 'tiga': 3, 'empat': 4,
    'lima': 5, 'enam': 6, 'tujuh': 7, 'delapan': 8
}
# Menggunakan .str.lower() untuk mengatasi perbedaan kapitalisasi dan .map() untuk konversi
df_cleaned['Semester_Angka'] = df_cleaned['Semester'].str.lower().map(semester_map)

# Membersihkan kolom 'Jumlah Buku yang dibaca dalam 1 bulan'
def bersihkan_jumlah_buku(teks):
    if isinstance(teks, str):
        # Menggunakan regex untuk menemukan angka pertama dalam string
        angka = re.findall(r'\d+', teks)
        if angka:
            return int(angka[0])
    # Mengembalikan 0 jika "Jarang membaca" atau tidak ada angka
    return 0
df_cleaned['Jumlah_Buku_per_Bulan'] = df_cleaned['Jumlah Buku yang dibaca dalam 1 bulan'].apply(bersihkan_jumlah_buku)

# Membersihkan kolom 'Durasi Membaca Buku Perhari' dan konversi ke menit
def durasi_ke_menit(durasi):
    if isinstance(durasi, str):
        durasi = durasi.lower()
        total_menit = 0
        angka = [int(s) for s in re.findall(r'\d+', durasi)]
        if not angka:
            return None

        if 'jam' in durasi:
            total_menit += angka[0] * 60
        if 'menit' in durasi:
            total_menit += angka[0] if 'jam' not in durasi else (angka[1] if len(angka) > 1 else 0)

        if 'lebih dari' in durasi and 'jam' in durasi:
            return angka[0] * 60

        return total_menit
    return None

df_cleaned['Durasi_Membaca_Menit'] = df_cleaned['Durasi Membaca Buku Perhari'].apply(durasi_ke_menit)

# Membersihkan kolom 'Tingkat Kegemaran Baca Buku'
df_cleaned['Skala_Kegemaran'] = df_cleaned['Tingkat Kegemaran Baca Buku.( Pilih Skalanya)'].str.replace('skala ', '').str.strip()

# Menyeragamkan kapitalisasi pada kolom teks
df_cleaned['Nama Perguruan Tinggi'] = df_cleaned['Nama Perguruan Tinggi'].str.title()
df_cleaned['Genre Buku Yang Sering Dibaca'] = df_cleaned['Genre Buku Yang Sering Dibaca'].str.title()

print("✅ Proses pembersihan data selesai.\n")


# --- 3. Analisis Data Sederhana (Eksplorasi) ---
print("📊 Melakukan analisis deskriptif...\n")

# Menampilkan 5 baris pertama dari data yang sudah dibersihkan
print("--- 5 Baris Pertama Data Bersih ---")
print(df_cleaned[['Nama', 'Nama Perguruan Tinggi', 'Semester_Angka', 'Jumlah_Buku_per_Bulan', 'Durasi_Membaca_Menit', 'Skala_Kegemaran']].head())
print("\n" + "="*40 + "\n")

# Menghitung genre buku yang paling populer
genre_populer = df_cleaned['Genre Buku Yang Sering Dibaca'].value_counts()
print("--- Genre Buku Paling Populer ---")
print(genre_populer)
print("\n" + "="*40 + "\n")


# --- 4. Visualisasi Data ---
print("🎨 Membuat visualisasi data...")

# Mengatur style plot
sns.set_style("whitegrid")
plt.figure(figsize=(20, 6)) # Membuat figure lebih lebar

# Plot 1: Distribusi Mahasiswa Berdasarkan Perguruan Tinggi
plt.subplot(1, 3, 1)
sns.countplot(y='Nama Perguruan Tinggi', data=df_cleaned, order=df_cleaned['Nama Perguruan Tinggi'].value_counts().index, palette='viridis')
plt.title('Jumlah Mahasiswa per Perguruan Tinggi')
plt.xlabel('Jumlah Mahasiswa')
plt.ylabel('')

# Plot 2: Genre Buku yang Paling Sering Dibaca
plt.subplot(1, 3, 2)
sns.countplot(y='Genre Buku Yang Sering Dibaca', data=df_cleaned, order=genre_populer.index, palette='plasma')
plt.title('Genre Buku Paling Populer')
plt.xlabel('Jumlah')
plt.ylabel('')

# Plot 3: Distribusi Durasi Membaca per Hari (dalam Menit)
plt.subplot(1, 3, 3)
sns.histplot(df_cleaned['Durasi_Membaca_Menit'].dropna(), bins=15, kde=True, color='coral')
plt.title('Distribusi Durasi Membaca per Hari')
plt.xlabel('Durasi (Menit)')
plt.ylabel('Frekuensi')

# Menyesuaikan layout dan menampilkan plot
plt.tight_layout()
plt.show()

print("\nVisualisasi berhasil ditampilkan.")