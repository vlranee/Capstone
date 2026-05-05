"""
config.py — Konfigurasi sentral aplikasi SMS Phishing Detector

Ubah nilai di sini sesuai dengan setup training Anda.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────

# Direktori root project (lokasi file ini)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path ke model .keras
MODEL_PATH = os.path.join(BASE_DIR, "models", "textcnn_model.keras")

# Path ke tokenizer .pkl
TOKENIZER_PATH = os.path.join(BASE_DIR, "models", "tokenizer.pkl")


# ─── Preprocessing ────────────────────────────────────────────────────────────

# MAX_LEN: panjang sequence setelah padding
# ⚠️  PENTING: nilai ini HARUS SAMA dengan yang digunakan saat training.
#
# Cara mengetahui MAX_LEN jika tidak ingat:
#   1. Cek kode training Anda (biasanya ada di baris pad_sequences(..., maxlen=N))
#   2. Atau jalankan skrip berikut menggunakan dataset training Anda:
#
#      import numpy as np
#      lengths = [len(seq) for seq in tokenizer.texts_to_sequences(train_texts)]
#      print(f"Max : {np.max(lengths)}")
#      print(f"Mean: {np.mean(lengths):.0f}")
#      print(f"95th percentile: {np.percentile(lengths, 95):.0f}")
#
#   Umumnya MAX_LEN = 95th percentile atau nilai max dari training data.
#   Nilai umum untuk SMS: antara 50–200.

MAX_LEN = 100  # ← Ganti dengan nilai MAX_LEN dari training Anda


# ─── Prediksi ─────────────────────────────────────────────────────────────────

# THRESHOLD: nilai di atas ini dianggap PHISHING
# Output model adalah probabilitas (sigmoid), range 0.0–1.0
# Default 0.5, bisa diturunkan ke 0.4 untuk lebih sensitif terhadap phishing

THRESHOLD = 0.4  # ← Sesuaikan dengan kebutuhan Anda
