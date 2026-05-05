"""
check_maxlen.py — Skrip bantu untuk menentukan MAX_LEN yang tepat

Jalankan dengan dataset training Anda untuk mendapatkan rekomendasi MAX_LEN.
Pastikan tokenizer.pkl ada di folder models/ sebelum menjalankan ini.

Cara pakai:
    python check_maxlen.py --data path/ke/dataset.csv --col teks_sms

Atau edit langsung variabel TEXTS_LIST di bawah.
"""

import pickle
import numpy as np
import os
import sys

# ─── Konfigurasi ──────────────────────────────────────────────────────────────

TOKENIZER_PATH = os.path.join("models", "tokenizer.pkl")

# Ganti ini dengan list teks SMS dari training set Anda
# atau gunakan argumen --data dan --col (lihat di bawah)
TEXTS_LIST = [
    # "Contoh SMS 1",
    # "Contoh SMS 2",
]


def analyze_lengths(texts, tokenizer):
    sequences = tokenizer.texts_to_sequences(texts)
    lengths = [len(seq) for seq in sequences]
    lengths = np.array(lengths)

    print("\n── Statistik Panjang Sequence ──────────────────────────")
    print(f"  Jumlah sampel  : {len(lengths):,}")
    print(f"  Min            : {np.min(lengths)}")
    print(f"  Max            : {np.max(lengths)}")
    print(f"  Mean           : {np.mean(lengths):.1f}")
    print(f"  Median         : {np.median(lengths):.1f}")
    print(f"  75th percentile: {np.percentile(lengths, 75):.0f}")
    print(f"  90th percentile: {np.percentile(lengths, 90):.0f}")
    print(f"  95th percentile: {np.percentile(lengths, 95):.0f}")
    print(f"  99th percentile: {np.percentile(lengths, 99):.0f}")
    print("────────────────────────────────────────────────────────")

    rec = int(np.percentile(lengths, 95))
    print(f"\n✅  Rekomendasi MAX_LEN: {rec}  (95th percentile)")
    print(f"   Set nilai ini di config.py → MAX_LEN = {rec}\n")


def main():
    # Load tokenizer
    if not os.path.exists(TOKENIZER_PATH):
        print(f"ERROR: Tokenizer tidak ditemukan di {TOKENIZER_PATH}")
        sys.exit(1)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    print(f"✓ Tokenizer berhasil dimuat. Vocab size: {len(tokenizer.word_index):,}")

    texts = TEXTS_LIST

    # Opsional: baca dari CSV
    if len(sys.argv) >= 5 and sys.argv[1] == "--data":
        import pandas as pd
        csv_path = sys.argv[2]
        col_name = sys.argv[4] if sys.argv[3] == "--col" else sys.argv[2]
        df = pd.read_csv(csv_path)
        texts = df[col_name].astype(str).tolist()
        print(f"✓ Dataset dimuat: {len(texts):,} baris dari kolom '{col_name}'")

    if not texts:
        print("ERROR: Tidak ada teks untuk dianalisis.")
        print("Edit TEXTS_LIST di script ini, atau gunakan: python check_maxlen.py --data data.csv --col sms_text")
        sys.exit(1)

    analyze_lengths(texts, tokenizer)


if __name__ == "__main__":
    main()
