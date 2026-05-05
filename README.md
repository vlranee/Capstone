# 🛡️ SMS Phishing Detector (Smishing)

Aplikasi Streamlit untuk mendeteksi SMS phishing menggunakan model **TextCNN** + **Google Gemini API**.

---

## 📁 Struktur Folder

```
smishing-detector/
├── app.py                  ← Aplikasi Streamlit utama
├── config.py               ← Konfigurasi path & hyperparameter
├── check_maxlen.py         ← Skrip bantu menentukan MAX_LEN
├── requirements.txt
├── .env.example            ← Template environment variables
├── .env                    ← File API key (jangan di-commit ke Git!)
└── models/
    ├── textcnn_model.keras ← Model TextCNN yang sudah dilatih
    └── tokenizer.pkl       ← Tokenizer Keras
```

---

## ⚙️ Setup & Instalasi

### 1. Clone / copy project

```bash
cd smishing-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Siapkan model & tokenizer

Letakkan file-file ini di folder `models/`:

```
models/textcnn_model.keras
models/tokenizer.pkl
```

### 4. Setup API Key Gemini

```bash
cp .env.example .env
```

Edit `.env` dan isi:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Dapatkan API key gratis di: https://aistudio.google.com/app/apikey

### 5. Sesuaikan config.py

Buka `config.py` dan pastikan nilai-nilai ini sesuai dengan training Anda:

```python
MAX_LEN   = 100   # ← Sesuaikan! (lihat cara cek di bawah)
THRESHOLD = 0.4   # ← Sesuaikan jika perlu
```

---

## 🔍 Cara Menentukan MAX_LEN

Jika tidak ingat MAX_LEN yang digunakan saat training:

```bash
# Gunakan skrip bantu (edit dulu TEXTS_LIST atau gunakan CSV)
python check_maxlen.py --data dataset.csv --col sms_text
```

Atau jalankan langsung di Python:

```python
import pickle, numpy as np
with open("models/tokenizer.pkl", "rb") as f:
    tok = pickle.load(f)

seqs = tok.texts_to_sequences(train_texts)
lengths = [len(s) for s in seqs]
print(f"95th percentile: {np.percentile(lengths, 95):.0f}")
```

Gunakan nilai **95th percentile** sebagai `MAX_LEN`.

---

## 🚀 Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser: `http://localhost:8501`

---

## ⚠️ Potensi Error & Solusi

| Error | Penyebab | Solusi |
|---|---|---|
| `Shape mismatch` | `MAX_LEN` di config berbeda dengan training | Cek dengan `check_maxlen.py` |
| `Model not found` | File `.keras` tidak ada | Letakkan di `models/` |
| `Tokenizer not found` | File `.pkl` tidak ada | Letakkan di `models/` |
| `Gemini API error` | API key salah / tidak ada kuota | Cek `.env` dan akun Google AI Studio |
| Prediksi selalu 0 atau 1 | Model tidak ter-load dengan benar | Pastikan format `.keras` |

---

## 🌐 Deployment

### Streamlit Community Cloud (Gratis)

1. Push project ke GitHub (pastikan `.env` ada di `.gitignore`)
2. Buka https://share.streamlit.io
3. Connect ke repo GitHub Anda
4. Di bagian **Secrets**, tambahkan:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
5. Pastikan `models/` di-include di repo (atau gunakan cloud storage)

### Alternatif: Hugging Face Spaces

1. Buat Space baru dengan SDK = Streamlit
2. Upload semua file termasuk folder `models/`
3. Tambahkan `GEMINI_API_KEY` di Settings → Repository secrets

### Catatan untuk deployment

Jika ukuran model `.keras` besar (>100 MB), pertimbangkan:
- **Git LFS** untuk file besar di GitHub
- **Google Cloud Storage** atau **AWS S3** untuk menyimpan model, lalu download saat startup

---

## 📝 Lisensi

MIT
