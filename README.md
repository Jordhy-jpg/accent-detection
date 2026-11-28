# TESTING 1 2 3
# Accent Detection

Aplikasi ini memprediksi aksen dari rekaman seseorang yang berbicara dalam bahasa Inggris. Pengguna dapat membaca paragraf melalui mikrofon atau mengunggah file MP3/WAV. Frontend menggunakan React dan Vite. Backend menggunakan FastAPI, wav2vec 2.0 untuk mengekstrak fitur suara, dan SVM Linear untuk memilih satu dari 13 label berdasarkan bahasa ibu penutur dalam data latih.

## Menjalankan aplikasi

Jika aplikasi sudah pernah berjalan di laptop ini, langsung buka **dua terminal PowerShell** di VS Code. Untuk komputer baru, ikuti bagian instalasi pertama di bawah terlebih dahulu. Mulai masing-masing dari folder utama `accent-detection`.

### Terminal 1 — Backend

```powershell
cd backend
python -m uvicorn main:app --port 8000
```

Tunggu hingga muncul `Application startup complete`. Untuk mencoba API langsung, buka [Swagger UI](http://127.0.0.1:8000/docs). Pilih **POST /predict → Try it out**, pilih file audio pada kolom **file**, lalu klik **Execute**.

### Terminal 2 — Frontend

```powershell
cd frontend
npm run dev
```

Buka [aplikasi di localhost:5173](http://localhost:5173). Biarkan kedua terminal berjalan selama aplikasi digunakan. Untuk menghentikan aplikasi, tekan `Ctrl+C` di masing-masing terminal. Pada sesi berikutnya, cukup ulangi perintah di **Terminal 1** dan **Terminal 2**.

## Instalasi pertama di komputer baru (Windows)

Siapkan Git, Python 3.12, serta Node.js dengan npm. Kalau proyek sudah ada di laptop, langsung buka folder `accent-detection` di VS Code. Untuk anggota tim yang baru bergabung, gunakan akun GitHub yang memiliki akses ke repositori lalu jalankan di PowerShell:

```powershell
git clone https://github.com/MicroGeng/accent-detection.git
cd accent-detection
```

Dari folder utama proyek, pasang paket yang diperlukan oleh backend dan frontend satu kali.

```powershell
cd backend
python -m pip install fastapi uvicorn python-multipart scikit-learn==1.6.1 joblib librosa soundfile numpy torch transformers
cd ..\frontend
npm ci
cd ..
```

Versi scikit-learn disamakan dengan versi yang digunakan untuk menyimpan model. Backend memuat classifier dari `backend/accent_best_13_tuned.joblib`. Saat pertama dijalankan, backend juga memerlukan koneksi internet untuk mengunduh bobot `facebook/wav2vec2-base`.

## Mencoba prediksi

- **Unggah audio.** Pilih rekaman MP3 atau WAV berisi ucapan bahasa Inggris, lalu jalankan prediksi. Hasil yang ditampilkan adalah label pilihan model, misalnya `arabic` atau `english`.
- **Gunakan mikrofon.** Izinkan akses mikrofon pada browser, mulai rekaman, baca paragraf bahasa Inggris dengan jelas, lalu hentikan rekaman untuk memproses hasilnya. Penyorotan kata saat membaca menggunakan model terpisah di `frontend/public/reading-en.tar.gz`.

Model wav2vec + SVM Linear memperoleh akurasi **57,65%** pada 196 rekaman uji. Aplikasi selalu memilih salah satu dari 13 label yang dipelajari, termasuk saat menerima aksen di luar kelas latih.

### Menyorot kata saat membaca

Aktifkan **Highlight spoken words**, izinkan akses mikrofon, lalu mulai rekaman dan baca paragraf dari kata pertama. Vosk mengenali ucapan bahasa Inggris langsung di browser. Kata yang sudah dikenali akan berubah warna.

Fitur ini memakai paket `vosk-browser` dan model `frontend/public/reading-en.tar.gz`. Paket dipasang melalui `npm ci` jika sudah tercatat di `package.json`, sedangkan file model sudah disertakan di repositori.

Jika file model hilang, jalankan perintah ini dari folder `frontend` untuk mengunduhnya kembali:

```powershell
curl.exe -fL "https://ccoreilly.github.io/vosk-browser/models/vosk-model-small-en-us-0.15.tar.gz" -o ".\public\reading-en.tar.gz"
```
