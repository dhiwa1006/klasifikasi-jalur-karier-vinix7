# Klasifikasi Orientasi Jalur Karier Mahasiswa Menggunakan Algoritma Decision Tree Berdasarkan Asesmen Kompetensi dan Gaya Kerja di PT Vinix Seven Aurum

Proyek akhir magang ini membangun pipeline *machine learning* berbasis **Decision Tree** (`criterion="entropy"`) untuk mengklasifikasikan orientasi jalur karier mahasiswa ke dalam 4 kelas (`expand`, `stay`, `switch`, `unsure`) serta menyajikannya melalui aplikasi web interaktif berbasis **Streamlit**.

## Struktur Proyek

```text
.
├── Konsultasi Karir.xlsx       # Dataset utama (sheet pertama)
├── train_model.py              # Script preprocessing, training, evaluasi & export artefak
├── app.py                      # Aplikasi web interaktif Streamlit
├── requirements.txt            # Daftar dependensi Python
├── README.md                   # Dokumentasi proyek
└── artifacts/                  # Artefak hasil training (otomatis dibuat oleh train_model.py)
    ├── model_dt_standard.joblib
    ├── model_dt_balanced.joblib
    ├── metrics_summary.json
    ├── decision_tree_rules.txt
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── decision_tree_plot.png
```

## Metodologi & Pencegahan Data Leakage

1. **Pencegahan Data Leakage & Noise**:
   - Membuang kolom non-prediktor dan kolom turunan target sebelum pelatihan: `Timestamp`, `Nama Lengkap`, `Perguruan Tinggi`, `Kode Referensi`, `Tempat Magang`, `Dream Job`, `EMAIL INFO PROGRAM`, `Jalur Karir`, `Rekomendasi Industri 1`, `Rekomendasi Industri 2`, `Verdict Kesiapan`, `Archetype`, `Total Score`.
   - Menggunakan 27 fitur prediktor (17 numerik + 10 kategorikal).
2. **Pipeline Scikit-Learn**:
   - Stratified Train-Test Split 80:20 (`random_state=42`, `stratify=y`).
   - Imputasi dan encoding (`SimpleImputer` + `OrdinalEncoder`) dibungkus di dalam `ColumnTransformer` + `Pipeline` sehingga statistik imputasi dan kategori hanya dipelajari dari data latih.
3. **Pemodelan Decision Tree**:
   - Membandingkan `DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=15, random_state=42)` dengan `class_weight=None` (Standard) dan `class_weight="balanced"` (Balanced).

## Cara Menjalankan

1. **Instal dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Latih model & generate artefak:**
   ```bash
   python train_model.py
   ```
3. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

