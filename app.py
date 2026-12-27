"""
Aplikasi Web Interaktif Streamlit
Judul: KLASIFIKASI ORIENTASI JALUR KARIER MAHASISWA MENGGUNAKAN ALGORITMA DECISION TREE
       BERDASARKAN ASESMEN KOMPETENSI DAN GAYA KERJA DI PT VINIX SEVEN AURUM
"""

import json
from pathlib import Path

# pyrefly: ignore[missing-import]
import joblib
import pandas as pd
# pyrefly: ignore[missing-import]
import plotly.graph_objects as go
# pyrefly: ignore[missing-import]
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics_summary.json"
MODEL_BALANCED_PATH = ARTIFACTS_DIR / "model_dt_balanced.joblib"
MODEL_STANDARD_PATH = ARTIFACTS_DIR / "model_dt_standard.joblib"
RULES_PATH = ARTIFACTS_DIR / "decision_tree_rules.txt"

st.set_page_config(
    page_title="Klasifikasi Orientasi Jalur Karier | PT Vinix Seven Aurum",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CAREER_DESCRIPTIONS = {
    "expand": {
        "title": "EXPAND — Ekspansi & Pengembangan Lintas Peran",
        "color": "#0F766E",
        "bg": "#CCFBF1",
        "desc": (
            "Mahasiswa memiliki fondasi kompetensi dan kesiapan kerja yang kuat untuk memperluas "
            "jangkauan karier ke peran yang lebih strategis, multidisiplin, atau lintas industri."
        ),
        "advice": "Fokus pada proyek berdampak tinggi, kepemimpinan tim, dan perluasan jejaring industri.",
    },
    "stay": {
        "title": "STAY — Pendalaman Jalur Linier",
        "color": "#1D4ED8",
        "bg": "#DBEAFE",
        "desc": (
            "Mahasiswa cocok untuk tetap mendalami jalur karier yang selaras langsung dengan "
            "latar belakang program studi serta kompetensi inti yang sudah dibangun."
        ),
        "advice": "Perdalam spesialisasi teknis, sertifikasi profesi, dan portofolio spesifik bidang studi.",
    },
    "switch": {
        "title": "SWITCH — Transisi Jalur Karier",
        "color": "#B45309",
        "bg": "#FEF3C7",
        "desc": (
            "Mahasiswa menunjukkan ketertarikan, nilai kerja, dan gaya kognitif yang lebih selaras "
            "dengan bidang baru di luar jalur utama akademiknya saat ini."
        ),
        "advice": "Ikuti bootcamp/magang terarah di bidang target dan bangun portofolio transisi yang relevan.",
    },
    "unsure": {
        "title": "UNSURE — Eksplorasi & Konseling Karier",
        "color": "#6D28D9",
        "bg": "#EDE9FE",
        "desc": (
            "Mahasiswa masih berada pada fase eksplorasi atau memiliki preferensi yang belum mengerucut "
            "sehingga membutuhkan pemetaan minat dan pendampingan karier lebih lanjut."
        ),
        "advice": "Lakukan sesi konsultasi karier, coba proyek magang singkat, dan evaluasi kembali minat kerja.",
    },
}


def ensure_compatible_artifacts() -> None:
    """Melatih ulang model secara otomatis jika artefak belum ada atau tidak kompatibel dengan versi scikit-learn server."""
    import train_model

    train_model.main()
    load_metadata.clear()


@st.cache_resource
def load_models():
    try:
        model_bal = joblib.load(MODEL_BALANCED_PATH)
        model_std = joblib.load(MODEL_STANDARD_PATH)
        return model_bal, model_std
    except Exception:
        # Fallback jika versi scikit-learn/Python di Streamlit Cloud berbeda dengan saat training lokal
        ensure_compatible_artifacts()
        model_bal = joblib.load(MODEL_BALANCED_PATH)
        model_std = joblib.load(MODEL_STANDARD_PATH)
        return model_bal, model_std


@st.cache_data
def load_metadata():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def pick_option(options: list[str], preferred: list[str]) -> str:
    """Memilih opsi yang tersedia dari daftar kategori unik."""
    for pref in preferred:
        if pref in options:
            return pref
        for opt in options:
            if opt.lower() == pref.lower():
                return opt
    return options[0] if options else "Unknown"


ORDINAL_LABELS = {
    "Semester": {
        1: "1 · Semester 1–2",
        2: "2 · Semester 3–4",
        3: "3 · Semester 5–6",
        4: "4 · Semester 7–8",
        5: "5 · > Semester 8 / Lulus",
    },
    "IPK": {
        1: "1 · < 2.50",
        2: "2 · 2.50 – 2.99",
        3: "3 · 3.00 – 3.49",
        4: "4 · 3.50 – 4.00",
    },
    "Level Bahasa Inggris": {
        1: "1 · Dasar",
        2: "2 · Menengah",
        3: "3 · Lanjutan",
        4: "4 · Mahir / Fasih",
    },
    "Frekuensi Belajar": {
        1: "1 · Jarang",
        2: "2 · Kadang-kadang",
        3: "3 · Rutin",
        4: "4 · Sangat Rutin",
    },
    "Kesiapan Interview": {
        1: "1 · Belum Siap",
        2: "2 · Kurang Siap",
        3: "3 · Cukup Siap",
        4: "4 · Siap",
        5: "5 · Sangat Siap",
    },
    "Ekspektasi Gaji": {
        1: "1 · Entry / UMR",
        2: "2 · Standar Fresh Grad",
        3: "3 · Menengah",
        4: "4 · Di Atas Rata-rata",
        5: "5 · Sangat Tinggi",
    },
    "Minat Wirausaha": {
        1: "1 · Tidak Berminat",
        2: "2 · Sedikit Berminat",
        3: "3 · Cukup Berminat",
        4: "4 · Berminat",
        5: "5 · Sangat Berminat",
    },
    "Rencana S2/Sertifikasi": {
        1: "1 · Belum Ada",
        2: "2 · Masih Mempertimbangkan",
        3: "3 · Sudah Terencana",
        4: "4 · Prioritas Utama",
    },
}

CATEGORICAL_LABELS = {
    "Ikut Program VINIX7?": {
        "ya": "Ya, Mengikuti Program",
        "tidak": "Tidak Mengikuti",
        "Unknown": "Tidak Diketahui",
    },
    "Work Style": {
        "solo": "Mandiri (Solo)",
        "small": "Tim Kecil",
        "big": "Tim Besar",
        "flex": "Fleksibel",
        "Unknown": "Lainnya / Belum Memilih",
    },
    "Cognitive Style": {
        "analytical": "Analitis & Logis",
        "creative": "Kreatif & Inovatif",
        "social": "Sosial & Interpersonal",
        "strategic": "Strategis & Konseptual",
        "Unknown": "Lainnya / Belum Memilih",
    },
    "Motivasi": {
        "money": "Penghasilan / Finansial",
        "growth": "Pengembangan Diri",
        "impact": "Dampak Sosial",
        "freedom": "Kebebasan / Fleksibilitas",
        "prestige": "Prestise / Reputasi",
        "Unknown": "Lainnya / Belum Memilih",
    },
    "Ukuran Perusahaan": {
        "startup": "Startup / Rintisan",
        "mid": "Perusahaan Menengah",
        "big": "Korporasi Besar",
        "flex": "Fleksibel",
        "Unknown": "Lainnya / Belum Memilih",
    },
    "Kultur Kerja": {
        "agile": "Agile / Dinamis",
        "collab": "Kolaboratif",
        "formal": "Formal & Terstruktur",
        "result": "Berorientasi Hasil",
        "Unknown": "Lainnya / Belum Memilih",
    },
    "Preferensi Lokasi": {
        "onsite": "Onsite (WFO)",
        "hybrid": "Hybrid",
        "remote": "Remote (WFH)",
        "any": "Fleksibel (Di Mana Saja)",
        "Unknown": "Lainnya / Belum Memilih",
    },
}

MODULE_FRIENDLY_NAMES = [
    ("Skor M1 (Background)", "M1 · Latar Belakang & Pengalaman"),
    ("Skor M2 (Skills)", "M2 · Keterampilan Teknis & Soft Skills"),
    ("Skor M3 (Industry)", "M3 · Pemahaman Industri"),
    ("Skor M4 (Interest)", "M4 · Minat & Antusiasme Karier"),
    ("Skor M5 (Compass)", "M5 · Kejelasan Arah Karier"),
    ("Skor M6 (Company)", "M6 · Pemahaman Dunia Perusahaan"),
    ("Skor M7 (Branding)", "M7 · Personal Branding & CV"),
    ("Skor M8 (Ambisi)", "M8 · Ambisi & Target Karier"),
    ("Skor M9 (Resiliensi)", "M9 · Ketahanan & Adaptabilitas"),
]


def format_ordinal(col_name: str, val: int) -> str:
    return ORDINAL_LABELS.get(col_name, {}).get(val, str(val))


def format_categorical(col_name: str, val: str) -> str:
    return CATEGORICAL_LABELS.get(col_name, {}).get(val, val)


def build_default_values(meta: dict) -> dict:
    """Nilai default berbasis median numerik dan kategori pertama/umum."""
    defaults = {}
    for col, stats in meta["numeric_stats"].items():
        defaults[col] = int(round(stats["median"]))
    for col, opts in meta["categorical_options"].items():
        defaults[col] = pick_option(opts, ["ya", "flex", "analytical", "salary", "hybrid", "mid", "collab"])
    return defaults


def apply_preset(preset_name: str, meta: dict) -> None:
    """Mengisi session_state sesuai preset simulasi cepat."""
    defaults = build_default_values(meta)
    cat_opts = meta["categorical_options"]

    if preset_name == "it_expand":
        values = {
            **defaults,
            "Semester": 4,
            "IPK": 4,
            "Skor M1 (Background)": 8,
            "Skor M2 (Skills)": 13,
            "Skor M3 (Industry)": 9,
            "Skor M4 (Interest)": 14,
            "Skor M5 (Compass)": 10,
            "Skor M6 (Company)": 10,
            "Skor M7 (Branding)": 9,
            "Skor M8 (Ambisi)": 8,
            "Skor M9 (Resiliensi)": 9,
            "Ekspektasi Gaji": 4,
            "Minat Wirausaha": 5,
            "Rencana S2/Sertifikasi": 3,
            "Frekuensi Belajar": 4,
            "Kesiapan Interview": 5,
            "Level Bahasa Inggris": 3,
            "Ikut Program VINIX7?": pick_option(cat_opts["Ikut Program VINIX7?"], ["ya"]),
            "Program Studi": pick_option(cat_opts["Program Studi"], ["Teknik Informatika", "Informatika", "Sistem Informasi"]),
            "Bidang Minat": pick_option(cat_opts["Bidang Minat"], ["tech, biz, creative", "tech, finance, biz", "tech"]),
            "Work Values": pick_option(cat_opts["Work Values"], ["salary, wlb, growth", "wlb, learning, salary"]),
            "Work Style": pick_option(cat_opts["Work Style"], ["flex", "small"]),
            "Cognitive Style": pick_option(cat_opts["Cognitive Style"], ["analytical", "strategic"]),
            "Motivasi": pick_option(cat_opts["Motivasi"], ["growth", "impact"]),
            "Ukuran Perusahaan": pick_option(cat_opts["Ukuran Perusahaan"], ["big", "flex"]),
            "Kultur Kerja": pick_option(cat_opts["Kultur Kerja"], ["agile", "collab"]),
            "Preferensi Lokasi": pick_option(cat_opts["Preferensi Lokasi"], ["hybrid", "remote"]),
        }
    elif preset_name == "switch_path":
        values = {
            **defaults,
            "Semester": 4,
            "IPK": 3,
            "Skor M1 (Background)": 5,
            "Skor M2 (Skills)": 8,
            "Skor M3 (Industry)": 7,
            "Skor M4 (Interest)": 11,
            "Skor M5 (Compass)": 9,
            "Skor M6 (Company)": 10,
            "Skor M7 (Branding)": 6,
            "Skor M8 (Ambisi)": 7,
            "Skor M9 (Resiliensi)": 8,
            "Ekspektasi Gaji": 3,
            "Minat Wirausaha": 5,
            "Rencana S2/Sertifikasi": 2,
            "Frekuensi Belajar": 3,
            "Kesiapan Interview": 4,
            "Level Bahasa Inggris": 2,
            "Ikut Program VINIX7?": pick_option(cat_opts["Ikut Program VINIX7?"], ["ya", "tidak"]),
            "Program Studi": pick_option(cat_opts["Program Studi"], ["Ilmu Komunikasi", "Manajemen", "Psikologi"]),
            "Bidang Minat": pick_option(cat_opts["Bidang Minat"], ["creative, biz, tech", "tech, creative", "creative"]),
            "Work Values": pick_option(cat_opts["Work Values"], ["wlb, creative, flex", "salary, wlb, creative"]),
            "Work Style": pick_option(cat_opts["Work Style"], ["solo", "flex"]),
            "Cognitive Style": pick_option(cat_opts["Cognitive Style"], ["creative", "social"]),
            "Motivasi": pick_option(cat_opts["Motivasi"], ["freedom", "impact", "money"]),
            "Ukuran Perusahaan": pick_option(cat_opts["Ukuran Perusahaan"], ["startup", "flex"]),
            "Kultur Kerja": pick_option(cat_opts["Kultur Kerja"], ["result", "agile"]),
            "Preferensi Lokasi": pick_option(cat_opts["Preferensi Lokasi"], ["remote", "hybrid"]),
        }
    else:
        values = defaults

    for k, v in values.items():
        st.session_state[f"input_{k}"] = v


def init_session_state(meta: dict) -> None:
    defaults = build_default_values(meta)
    for k, v in defaults.items():
        key = f"input_{k}"
        if key not in st.session_state:
            st.session_state[key] = v


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            font-size: 1.55rem;
            margin: 0 0 0.35rem 0;
            font-weight: 700;
            line-height: 1.3;
        }
        .main-header p {
            margin: 0;
            color: #CBD5E1;
            font-size: 0.95rem;
        }
        .pred-card {
            padding: 1.35rem 1.5rem;
            border-radius: 14px;
            border-left: 6px solid;
            margin-bottom: 1rem;
        }
        .pred-badge {
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .pred-title {
            font-size: 1.45rem;
            font-weight: 800;
            margin: 0.15rem 0 0.5rem 0;
        }
        .pred-conf {
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()

    if not METRICS_PATH.exists() or not MODEL_BALANCED_PATH.exists() or not MODEL_STANDARD_PATH.exists():
        with st.spinner("Menyiapkan model untuk lingkungan server..."):
            ensure_compatible_artifacts()

    model_bal, model_std = load_models()
    meta = load_metadata()
    init_session_state(meta)

    st.markdown(
        """
        <div class="main-header">
            <h1>🧭 Klasifikasi Orientasi Jalur Karier Mahasiswa</h1>
            <p>Algoritma Decision Tree Berdasarkan Asesmen Kompetensi &amp; Gaya Kerja — PT Vinix Seven Aurum</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ======================== SIDEBAR ========================
    with st.sidebar:
        st.header("⚙️ Pengaturan Model")
        model_choice = st.radio(
            "Pilih Mode Model:",
            options=[
                "Decision Tree Balanced (Direkomendasikan)",
                "Decision Tree Standard",
            ],
            index=0,
        )

        is_balanced = "Balanced" in model_choice
        active_model = model_bal if is_balanced else model_std
        active_metrics = meta["models"]["balanced"] if is_balanced else meta["models"]["standard"]

        st.subheader("📊 Performa Model (Data Uji)")
        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Accuracy", f"{active_metrics['accuracy'] * 100:.2f}%")
        col_m2.metric("Macro F1", f"{active_metrics['macro_f1']:.4f}")
        st.caption(
            f"Weighted F1: **{active_metrics['weighted_f1']:.4f}** | "
            f"Data Latih: **{meta['train_rows']}** | Data Uji: **{meta['test_rows']}**"
        )

        st.divider()
        st.subheader("⚡ Preset Simulasi Cepat")
        if st.button("🚀 Profil Mahasiswa IT Siap Ekspansi", use_container_width=True):
            apply_preset("it_expand", meta)
            st.rerun()
        if st.button("🔄 Profil Mahasiswa Ingin Pindah Jalur", use_container_width=True):
            apply_preset("switch_path", meta)
            st.rerun()
        if st.button("↺ Reset ke Nilai Median", use_container_width=True):
            apply_preset("reset", meta)
            st.rerun()

    # ======================== LAYOUT 2 KOLOM ========================
    col_left, col_right = st.columns([1.2, 1.0], gap="large", vertical_alignment="top")

    with col_left:
        with st.container(border=True):
            st.subheader("📝 Form Input Profil Mahasiswa")
            st.caption("Isi profil singkat di bawah ini (nilai default otomatis terisi dari median data). Hasil prediksi di sebelah kanan akan langsung diperbarui.")

            num_stats = meta["numeric_stats"]
            cat_opts = meta["categorical_options"]

            tab1, tab2 = st.tabs(
                [
                    "1️⃣ Profil & Gaya Kerja",
                    "2️⃣ Skor Asesmen (M1–M9)",
                ]
            )

            with tab1:
                st.markdown("**A. Informasi Akademik**")
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    st.selectbox(
                        "Program Studi",
                        options=cat_opts["Program Studi"],
                        key="input_Program Studi",
                        help="Ketik untuk mencari nama program studi Anda.",
                    )
                    st.selectbox(
                        "Semester",
                        options=[1, 2, 3, 4, 5],
                        format_func=lambda x: format_ordinal("Semester", x),
                        key="input_Semester",
                    )
                with r1c2:
                    st.selectbox(
                        "Program VINIX7",
                        options=cat_opts["Ikut Program VINIX7?"],
                        format_func=lambda x: format_categorical("Ikut Program VINIX7?", x),
                        key="input_Ikut Program VINIX7?",
                    )
                    st.selectbox(
                        "Kategori IPK",
                        options=[1, 2, 3, 4],
                        format_func=lambda x: format_ordinal("IPK", x),
                        key="input_IPK",
                    )

                st.markdown("**B. Minat & Gaya Kerja Utama**")
                r2c1, r2c2 = st.columns(2)
                with r2c1:
                    st.selectbox(
                        "Bidang Minat",
                        options=cat_opts["Bidang Minat"],
                        key="input_Bidang Minat",
                        help="Ketik untuk mencari kombinasi bidang minat (misal: tech, finance, creative).",
                    )
                    st.selectbox(
                        "Gaya Kerja (Work Style)",
                        options=cat_opts["Work Style"],
                        format_func=lambda x: format_categorical("Work Style", x),
                        key="input_Work Style",
                    )
                    st.selectbox(
                        "Motivasi Utama",
                        options=cat_opts["Motivasi"],
                        format_func=lambda x: format_categorical("Motivasi", x),
                        key="input_Motivasi",
                    )
                with r2c2:
                    st.selectbox(
                        "Nilai Kerja (Work Values)",
                        options=cat_opts["Work Values"],
                        key="input_Work Values",
                        help="Nilai kerja yang paling diprioritaskan (misal: salary, wlb, growth).",
                    )
                    st.selectbox(
                        "Pola Pikir (Cognitive Style)",
                        options=cat_opts["Cognitive Style"],
                        format_func=lambda x: format_categorical("Cognitive Style", x),
                        key="input_Cognitive Style",
                    )
                    st.selectbox(
                        "Preferensi Lokasi Kerja",
                        options=cat_opts["Preferensi Lokasi"],
                        format_func=lambda x: format_categorical("Preferensi Lokasi", x),
                        key="input_Preferensi Lokasi",
                    )

                with st.expander("⚙️ Pengaturan Tambahan: Kesiapan & Lingkungan Perusahaan (Opsional)"):
                    st.caption("Bagian ini sudah terisi nilai standar/median. Ubah jika ingin simulasi lebih spesifik.")
                    adv1, adv2 = st.columns(2)
                    with adv1:
                        st.selectbox(
                            "Ukuran Perusahaan",
                            options=cat_opts["Ukuran Perusahaan"],
                            format_func=lambda x: format_categorical("Ukuran Perusahaan", x),
                            key="input_Ukuran Perusahaan",
                        )
                        st.selectbox(
                            "Kesiapan Interview",
                            options=[1, 2, 3, 4, 5],
                            format_func=lambda x: format_ordinal("Kesiapan Interview", x),
                            key="input_Kesiapan Interview",
                        )
                        st.selectbox(
                            "Frekuensi Belajar Mandiri",
                            options=[1, 2, 3, 4],
                            format_func=lambda x: format_ordinal("Frekuensi Belajar", x),
                            key="input_Frekuensi Belajar",
                        )
                        st.selectbox(
                            "Minat Wirausaha",
                            options=[1, 2, 3, 4, 5],
                            format_func=lambda x: format_ordinal("Minat Wirausaha", x),
                            key="input_Minat Wirausaha",
                        )
                    with adv2:
                        st.selectbox(
                            "Kultur Kerja",
                            options=cat_opts["Kultur Kerja"],
                            format_func=lambda x: format_categorical("Kultur Kerja", x),
                            key="input_Kultur Kerja",
                        )
                        st.selectbox(
                            "Kemampuan Bahasa Inggris",
                            options=[1, 2, 3, 4],
                            format_func=lambda x: format_ordinal("Level Bahasa Inggris", x),
                            key="input_Level Bahasa Inggris",
                        )
                        st.selectbox(
                            "Ekspektasi Gaji",
                            options=[1, 2, 3, 4, 5],
                            format_func=lambda x: format_ordinal("Ekspektasi Gaji", x),
                            key="input_Ekspektasi Gaji",
                        )
                        st.selectbox(
                            "Rencana S2 / Sertifikasi",
                            options=[1, 2, 3, 4],
                            format_func=lambda x: format_ordinal("Rencana S2/Sertifikasi", x),
                            key="input_Rencana S2/Sertifikasi",
                        )

            with tab2:
                st.caption("Geser slider sesuai skor asesmen kompetensi modul M1 hingga M9.")
                c1, c2 = st.columns(2)
                for idx, (col_name, friendly_label) in enumerate(MODULE_FRIENDLY_NAMES):
                    stats = num_stats[col_name]
                    min_v = int(stats["min"])
                    max_v = max(int(stats["max"]), min_v + 1)
                    target_col = c1 if idx % 2 == 0 else c2
                    with target_col:
                        st.slider(
                            friendly_label,
                            min_value=min_v,
                            max_value=max_v,
                            key=f"input_{col_name}",
                        )

    # Susun DataFrame 1 baris sesuai urutan fitur model
    all_features = meta["numeric_features"] + meta["categorical_features"]
    input_row = {col: st.session_state[f"input_{col}"] for col in all_features}
    input_df = pd.DataFrame([input_row], columns=all_features)

    # Prediksi
    pred_class = str(active_model.predict(input_df)[0]).lower()
    proba_values = active_model.predict_proba(input_df)[0]
    model_classes = [str(c).lower() for c in active_model.named_steps["classifier"].classes_]
    proba_map = {cls: float(prob) for cls, prob in zip(model_classes, proba_values)}
    confidence = proba_map.get(pred_class, 0.0) * 100.0

    info = CAREER_DESCRIPTIONS.get(pred_class, CAREER_DESCRIPTIONS["unsure"])

    with col_right:
        with st.container(border=True):
            st.subheader("🎯 Hasil Prediksi Model")

            st.markdown(
                f"""
                <div class="pred-card" style="background-color: {info['bg']}; border-left-color: {info['color']}; color: #0F172A;">
                    <div class="pred-badge" style="color: {info['color']};">Orientasi Jalur Karier Utama</div>
                    <div class="pred-title">{info['title']}</div>
                    <div class="pred-conf">Tingkat Keyakinan Model: <span>{confidence:.1f}%</span></div>
                    <p style="margin: 0 0 0.5rem 0; font-size: 0.94rem;">{info['desc']}</p>
                    <p style="margin: 0; font-size: 0.9rem;"><strong>Saran Aksi:</strong> {info['advice']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Grafik Probabilitas Horizontal Interaktif (Plotly)
            ordered_classes = ["expand", "stay", "switch", "unsure"]
            probs_pct = [proba_map.get(c, 0.0) * 100.0 for c in ordered_classes]
            labels_upper = [c.upper() for c in ordered_classes]
            bar_colors = [CAREER_DESCRIPTIONS[c]["color"] for c in ordered_classes]

            fig = go.Figure(
                go.Bar(
                    x=probs_pct,
                    y=labels_upper,
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{p:.1f}%" for p in probs_pct],
                    textposition="outside",
                    hovertemplate="Kelas %{y}: %{x:.2f}%<extra></extra>",
                )
            )
            fig.update_layout(
                title="Distribusi Probabilitas Orientasi Jalur Karier (%)",
                xaxis=dict(title="Probabilitas (%)", range=[0, 112]),
                yaxis=dict(autorange="reversed"),
                height=280,
                margin=dict(l=10, r=20, t=42, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

    # ======================== PANEL INTERPRETABILITAS (FULL WIDTH) ========================
    st.divider()
    st.subheader("📊 Evaluasi & Interpretabilitas Model")

    with st.expander("📈 Lihat Evaluasi Model (Confusion Matrix & Feature Importance)"):
        cm_img = ARTIFACTS_DIR / "confusion_matrix.png"
        fi_img = ARTIFACTS_DIR / "feature_importance.png"
        if cm_img.exists():
            st.image(str(cm_img), caption="Perbandingan Confusion Matrix (Standard vs Balanced)", use_container_width=True)
        if fi_img.exists():
            st.image(str(fi_img), caption="Top 10 Fitur Paling Berpengaruh", use_container_width=True)

    with st.expander("🌳 Visualisasi Struktur Pohon Keputusan (Depth ≤ 3)"):
        tree_img = ARTIFACTS_DIR / "decision_tree_plot.png"
        if tree_img.exists():
            st.image(str(tree_img), caption="Struktur Pohon Keputusan Decision Tree Balanced", use_container_width=True)

    with st.expander("📜 Aturan Keputusan IF-THEN (Decision Tree Rules)"):
        if RULES_PATH.exists():
            st.code(RULES_PATH.read_text(encoding="utf-8"), language="text")


if __name__ == "__main__":
    main()

