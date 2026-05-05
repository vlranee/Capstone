"""
SMS Phishing (Smishing) Detector
Menggunakan TextCNN model + Google Gemini API untuk analisis
"""

import os
import pickle
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# ─── Load environment variables ───────────────────────────────────────────────
load_dotenv()

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMS Phishing Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

/* ── Reset & Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0a0a0f !important;
    color: #e8e8f0;
    font-family: 'Syne', sans-serif;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: #0d0d14 !important; }

/* ── Header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    position: relative;
}
.hero-header .badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #00ffc8;
    border: 1px solid #00ffc840;
    padding: 0.3rem 0.9rem;
    border-radius: 2px;
    margin-bottom: 1rem;
    background: #00ffc808;
}
.hero-header h1 {
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, #a0a0c8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-header p {
    color: #6666aa;
    font-size: 0.95rem;
    margin-top: 0.6rem;
    font-family: 'Space Mono', monospace;
}

/* ── Card ── */
.card {
    background: #11111c;
    border: 1px solid #22224a;
    border-radius: 8px;
    padding: 1.8rem;
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
}
.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00ffc840, transparent);
}

/* ── Result cards ── */
.result-phishing {
    background: #1a0a0a;
    border: 1px solid #ff4d4d40;
    border-radius: 8px;
    padding: 1.8rem;
    margin: 1rem 0;
}
.result-phishing::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #ff4d4d80, transparent);
}
.result-safe {
    background: #0a1a0f;
    border: 1px solid #00c85040;
    border-radius: 8px;
    padding: 1.8rem;
    margin: 1rem 0;
}

/* ── Label display ── */
.label-phishing {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.4rem;
    font-weight: 800;
    color: #ff4d4d;
    letter-spacing: 0.05em;
}
.label-safe {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.4rem;
    font-weight: 800;
    color: #00c850;
    letter-spacing: 0.05em;
}

/* ── Confidence bar ── */
.conf-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #6666aa;
    margin-bottom: 0.4rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.conf-bar-bg {
    background: #1e1e32;
    border-radius: 2px;
    height: 8px;
    overflow: hidden;
}
.conf-bar-fill-danger {
    height: 100%;
    border-radius: 2px;
    background: linear-gradient(90deg, #ff6b6b, #ff0000);
    transition: width 0.8s ease;
}
.conf-bar-fill-safe {
    height: 100%;
    border-radius: 2px;
    background: linear-gradient(90deg, #00c850, #00ff88);
    transition: width 0.8s ease;
}
.conf-value {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    margin-top: 0.3rem;
    text-align: right;
}

/* ── Gemini section ── */
.gemini-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1rem;
}
.gemini-badge {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #9980fa;
    border: 1px solid #9980fa40;
    padding: 0.2rem 0.6rem;
    border-radius: 2px;
    background: #9980fa08;
}
.explanation-box {
    background: #0d0d1a;
    border-left: 3px solid #9980fa60;
    padding: 1rem 1.2rem;
    border-radius: 0 4px 4px 0;
    font-size: 0.9rem;
    line-height: 1.7;
    color: #c8c8e8;
    white-space: pre-wrap;
    font-family: 'Space Mono', monospace;
}

/* ── Textarea ── */
.stTextArea textarea {
    background: #0d0d18 !important;
    border: 1px solid #22224a !important;
    border-radius: 6px !important;
    color: #e8e8f0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.9rem !important;
    resize: vertical !important;
}
.stTextArea textarea:focus {
    border-color: #00ffc860 !important;
    box-shadow: 0 0 0 2px #00ffc810 !important;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #00ffc8, #00c8ff) !important;
    color: #000 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.08em !important;
    border: none !important;
    padding: 0.7rem 2rem !important;
    border-radius: 4px !important;
    width: 100% !important;
    transition: opacity 0.2s ease !important;
    text-transform: uppercase !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Info / warning ── */
.stAlert { border-radius: 4px !important; font-family: 'Space Mono', monospace !important; }

/* ── Divider ── */
hr { border-color: #22224a !important; margin: 1.5rem 0 !important; }

/* ── Footer ── */
.footer {
    text-align: center;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #33335a;
    margin-top: 3rem;
    padding-bottom: 2rem;
    letter-spacing: 0.1em;
}
</style>
""", unsafe_allow_html=True)


# ─── Constants ────────────────────────────────────────────────────────────────
from config import MODEL_PATH, TOKENIZER_PATH, MAX_LEN, THRESHOLD


# ─── Load Model & Tokenizer (cached) ──────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load model TextCNN dari file .keras"""
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(MODEL_PATH)
        return model, None
    except FileNotFoundError:
        return None, f"File model tidak ditemukan: `{MODEL_PATH}`"
    except Exception as e:
        return None, f"Gagal load model: {str(e)}"


@st.cache_resource(show_spinner=False)
def load_tokenizer():
    """Load tokenizer Keras dari file .pkl"""
    try:
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        return tokenizer, None
    except FileNotFoundError:
        return None, f"File tokenizer tidak ditemukan: `{TOKENIZER_PATH}`"
    except Exception as e:
        return None, f"Gagal load tokenizer: {str(e)}"


# ─── Preprocessing ────────────────────────────────────────────────────────────
def preprocess_text(text: str, tokenizer, max_len: int) -> np.ndarray:
    """
    Konversi teks SMS menjadi padded sequence.

    Pastikan preprocessing ini IDENTIK dengan saat training:
    - texts_to_sequences  → mengubah token ke integer index
    - pad_sequences       → padding/truncate ke panjang tetap
    """
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
    return padded  # shape: (1, max_len)


# ─── Prediksi ─────────────────────────────────────────────────────────────────
def predict(text: str, model, tokenizer) -> dict:
    """
    Menjalankan prediksi dan mengembalikan label + confidence score.

    Returns:
        {
            "label": "PHISHING" | "AMAN",
            "confidence": float (0-1),
            "raw_score": float  ← probabilitas mentah dari model
        }
    """
    padded = preprocess_text(text, tokenizer, MAX_LEN)
    raw_score = float(model.predict(padded, verbose=0)[0][0])

    is_phishing = raw_score >= THRESHOLD
    label = "PHISHING" if is_phishing else "AMAN"

    # Confidence = seberapa yakin model terhadap prediksinya
    confidence = raw_score if is_phishing else (1.0 - raw_score)

    return {
        "label": label,
        "confidence": confidence,
        "raw_score": raw_score,
    }


# ─── Gemini API ───────────────────────────────────────────────────────────────
def get_gemini_explanation(sms_text: str, result: dict) -> str:
    """
    Meminta Gemini untuk menjelaskan hasil prediksi model.

    Gemini TIDAK menentukan ulang label — hanya menjelaskan
    mengapa model mengklasifikasikan SMS sebagai phishing/aman
    berdasarkan karakteristik teks.
    """
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "⚠️  GEMINI_API_KEY tidak ditemukan. Tambahkan ke file .env Anda."

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model_gemini = genai.GenerativeModel("gemini-2.0-flash")

        label = result["label"]
        confidence_pct = f"{result['confidence'] * 100:.1f}%"

        prompt = f"""Anda adalah asisten keamanan siber yang membantu menjelaskan hasil deteksi SMS phishing (smishing).

Model machine learning telah mengklasifikasikan SMS berikut sebagai: **{label}**
Confidence score model: {confidence_pct}

Teks SMS:
\"\"\"
{sms_text}
\"\"\"

Tugas Anda:
1. Jelaskan secara singkat dan jelas mengapa SMS ini diklasifikasikan sebagai {label}, berdasarkan karakteristik linguistik, konteks, atau pola yang terlihat dalam teks.
2. Berikan rekomendasi tindakan konkret untuk pengguna.

PENTING:
- Jangan menentukan ulang label. Gunakan label dari model ({label}) sebagai kebenaran.
- Jangan mengarang fakta. Analisis hanya berdasarkan teks yang diberikan.
- Gunakan Bahasa Indonesia yang mudah dipahami.
- Format output WAJIB seperti ini (gunakan header persis seperti ini):

Penjelasan:
[penjelasan di sini]

Rekomendasi:
[rekomendasi di sini]"""

        response = model_gemini.generate_content(prompt)
        return response.text.strip()

    except ImportError:
        return "⚠️  Library `google-generativeai` belum terinstall. Jalankan: pip install google-generativeai"
    except Exception as e:
        return f"⚠️  Gagal menghubungi Gemini API: {str(e)}"


# ─── UI ───────────────────────────────────────────────────────────────────────
def render_confidence_bar(confidence: float, is_phishing: bool):
    pct = int(confidence * 100)
    bar_class = "conf-bar-fill-danger" if is_phishing else "conf-bar-fill-safe"
    color = "#ff4d4d" if is_phishing else "#00c850"
    st.markdown(f"""
    <div class="conf-label">Confidence Score</div>
    <div class="conf-bar-bg">
        <div class="{bar_class}" style="width:{pct}%"></div>
    </div>
    <div class="conf-value" style="color:{color}">{pct}%</div>
    """, unsafe_allow_html=True)


def main():
    # ── Header ──
    st.markdown("""
    <div class="hero-header">
        <div class="badge">⚡ AI-Powered Security</div>
        <h1>SMS Phishing<br>Detector</h1>
        <p>Powered by TextCNN + Google Gemini</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load resources ──
    with st.spinner("Memuat model..."):
        model, model_err = load_model()
        tokenizer, tok_err = load_tokenizer()

    if model_err:
        st.error(f"🔴 **Model Error**: {model_err}")
        st.info("Pastikan file model `.keras` ada di path yang benar (lihat `config.py`)")
        st.stop()

    if tok_err:
        st.error(f"🔴 **Tokenizer Error**: {tok_err}")
        st.info("Pastikan file `tokenizer.pkl` ada di path yang benar (lihat `config.py`)")
        st.stop()

    # ── Input section ──
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**Masukkan teks SMS yang ingin dianalisis:**")

    sms_input = st.text_area(
        label="SMS Text",
        placeholder="Contoh: Selamat! Anda memenangkan hadiah Rp 10.000.000. Klik link berikut untuk klaim: http://bit.ly/claim-now",
        height=130,
        label_visibility="collapsed",
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_btn = st.button("🔍 Analisis SMS", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Analisis ──
    if analyze_btn:
        if not sms_input or not sms_input.strip():
            st.warning("⚠️  Masukkan teks SMS terlebih dahulu.")
            st.stop()

        sms_clean = sms_input.strip()

        with st.spinner("Menganalisis SMS..."):
            try:
                result = predict(sms_clean, model, tokenizer)
            except ValueError as e:
                st.error(f"🔴 **Shape Mismatch Error**: {str(e)}\n\nPastikan `MAX_LEN` di `config.py` sama dengan saat training.")
                st.stop()
            except Exception as e:
                st.error(f"🔴 **Prediction Error**: {str(e)}")
                st.stop()

        is_phishing = result["label"] == "PHISHING"

        # ── Result card ──
        card_class = "result-phishing" if is_phishing else "result-safe"
        icon = "🚨" if is_phishing else "✅"
        label_class = "label-phishing" if is_phishing else "label-safe"

        st.markdown(f'<div class="{card_class}" style="position:relative">', unsafe_allow_html=True)
        st.markdown(f'<div class="{label_class}">{icon} {result["label"]}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        render_confidence_bar(result["confidence"], is_phishing)

        with st.expander("📊 Detail skor mentah model"):
            st.markdown(f"""
            <div style="font-family:'Space Mono',monospace; font-size:0.8rem; color:#6666aa; line-height:2">
            Raw Score (output model) : <span style="color:#e8e8f0">{result['raw_score']:.6f}</span><br>
            Threshold yang digunakan : <span style="color:#e8e8f0">{THRESHOLD}</span><br>
            MAX_LEN sequence         : <span style="color:#e8e8f0">{MAX_LEN}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Gemini explanation ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("""
        <div class="gemini-header">
            <span style="font-weight:700;font-size:1rem">Analisis AI</span>
            <span class="gemini-badge">Gemini 2.0 Flash</span>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Meminta analisis dari Gemini..."):
            explanation = get_gemini_explanation(sms_clean, result)

        st.markdown(f'<div class="explanation-box">{explanation}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Footer ──
    st.markdown('<div class="footer">SMS PHISHING DETECTOR · TEXTCNN + GEMINI · v1.0.0</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
