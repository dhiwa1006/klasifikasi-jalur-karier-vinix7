"""
Training & Evaluasi Model Decision Tree
Judul: KLASIFIKASI ORIENTASI JALUR KARIER MAHASISWA MENGGUNAKAN ALGORITMA DECISION TREE
       BERDASARKAN ASESMEN KOMPETENSI DAN GAYA KERJA DI PT VINIX SEVEN AURUM
"""

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# Konfigurasi path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Konsultasi Karir.xlsx"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

TARGET_COL = "Jalur Karir"

DROP_COLS = [
    "Timestamp",
    "Nama Lengkap",
    "Perguruan Tinggi",
    "Kode Referensi",
    "Tempat Magang",
    "Dream Job",
    "EMAIL INFO PROGRAM",
    "Jalur Karir",
    "Rekomendasi Industri 1",
    "Rekomendasi Industri 2",
    "Verdict Kesiapan",
    "Archetype",
    "Total Score",
]

NUMERIC_FEATURES = [
    "Semester",
    "IPK",
    "Skor M1 (Background)",
    "Skor M2 (Skills)",
    "Skor M3 (Industry)",
    "Skor M4 (Interest)",
    "Skor M5 (Compass)",
    "Skor M6 (Company)",
    "Skor M7 (Branding)",
    "Skor M8 (Ambisi)",
    "Skor M9 (Resiliensi)",
    "Ekspektasi Gaji",
    "Minat Wirausaha",
    "Rencana S2/Sertifikasi",
    "Frekuensi Belajar",
    "Kesiapan Interview",
    "Level Bahasa Inggris",
]

CATEGORICAL_FEATURES = [
    "Ikut Program VINIX7?",
    "Program Studi",
    "Bidang Minat",
    "Work Values",
    "Work Style",
    "Cognitive Style",
    "Motivasi",
    "Ukuran Perusahaan",
    "Kultur Kerja",
    "Preferensi Lokasi",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CLASS_NAMES = ["expand", "stay", "switch", "unsure"]


def build_preprocessor() -> ColumnTransformer:
    """Membangun ColumnTransformer bebas data leakage untuk fitur numerik dan kategorikal."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(class_weight=None) -> Pipeline:
    """Membuat Pipeline lengkap Preprocessing + DecisionTreeClassifier."""
    preprocessor = build_preprocessor()
    classifier = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=5,
        min_samples_leaf=15,
        class_weight=class_weight,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_label: str) -> dict:
    """Mengevaluasi model pada data uji dan mencetak metrik ke terminal."""
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report_dict = classification_report(y_test, y_pred, labels=CLASS_NAMES, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, y_pred, labels=CLASS_NAMES, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_NAMES)

    clf = model.named_steps["classifier"]
    importances = clf.feature_importances_
    fi_df = (
        pd.DataFrame({"feature": ALL_FEATURES, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    top10_fi = fi_df.head(10)

    print("=" * 72)
    print(f"HASIL EVALUASI: {model_label}")
    print("=" * 72)
    print(f"Accuracy         : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro F1-Score   : {macro_f1:.4f}")
    print(f"Weighted F1-Score: {weighted_f1:.4f}\n")
    print("Classification Report:")
    print(report_text)
    print("Confusion Matrix (rows=actual, cols=pred):", CLASS_NAMES)
    print(cm)
    print("\nTop 10 Feature Importance:")
    for idx, row in top10_fi.iterrows():
        print(f"  {idx + 1:2d}. {row['feature']:<28s} : {row['importance']:.4f}")
    print()

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "top10_feature_importance": top10_fi.to_dict(orient="records"),
    }


def save_confusion_matrix_plot(cm_std: np.ndarray, cm_bal: np.ndarray, output_path: Path) -> None:
    """Menyimpan visualisasi heatmap Confusion Matrix untuk kedua model."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.heatmap(
        cm_std,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title("Confusion Matrix - Decision Tree Standard", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")

    sns.heatmap(
        cm_bal,
        annot=True,
        fmt="d",
        cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[1],
        cbar=False,
    )
    axes[1].set_title("Confusion Matrix - Decision Tree Balanced", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Prediksi")
    axes[1].set_ylabel("Aktual")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(fi_bal: list[dict], output_path: Path) -> None:
    """Menyimpan grafik batang Top 10 fitur paling berpengaruh (Model Balanced)."""
    df_fi = pd.DataFrame(fi_bal).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", n_colors=len(df_fi))
    bars = ax.barh(df_fi["feature"], df_fi["importance"], color=colors)
    ax.set_title("Top 10 Feature Importance (Decision Tree Balanced)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score (Entropy Reduction)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.003, bar.get_y() + bar.get_height() / 2, f"{width:.4f}", va="center", fontsize=9)

    ax.set_xlim(0, max(df_fi["importance"].max() * 1.18, 0.05))
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_tree_plot(model: Pipeline, output_path: Path) -> None:
    """Menyimpan visualisasi struktur pohon keputusan (kedalaman maksimal 3)."""
    clf = model.named_steps["classifier"]
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        clf,
        feature_names=ALL_FEATURES,
        class_names=clf.classes_.tolist(),
        max_depth=3,
        filled=True,
        rounded=True,
        fontsize=9,
        impurity=True,
        proportion=False,
        ax=ax,
    )
    ax.set_title("Struktur Pohon Keputusan - Decision Tree Balanced (Max Depth Display = 3)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di: {DATA_PATH}. "
            "Pastikan file 'Konsultasi Karir.xlsx' berada di folder workspace ini."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Membaca dataset dari: {DATA_PATH}")
    df = pd.read_excel(DATA_PATH, sheet_name=0)
    print(f"Ukuran dataset awal: {df.shape[0]} baris, {df.shape[1]} kolom")

    # Bersihkan target dan pastikan hanya 4 kelas valid
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()
    df = df[df[TARGET_COL].isin(CLASS_NAMES)].copy()
    print(f"Ukuran dataset setelah validasi target: {df.shape[0]} baris")
    print("Distribusi kelas target:")
    print(df[TARGET_COL].value_counts())
    print()

    y = df[TARGET_COL]
    X = df.drop(columns=[col for col in DROP_COLS if col in df.columns]).copy()

    # Pastikan tipe data numerik dan kategorikal konsisten
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].where(X[col].notna(), np.nan)
        mask_notna = X[col].notna()
        X.loc[mask_notna, col] = X.loc[mask_notna, col].astype(str).str.strip()

    # Stratified Train-Test Split 80:20
    X_train, X_test, y_train, y_test = train_test_split(
        X[ALL_FEATURES],
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}\n")

    # 1. Model Standar
    model_std = build_pipeline(class_weight=None)
    model_std.fit(X_train, y_train)
    metrics_std = evaluate_model(model_std, X_test, y_test, "Decision Tree Standard (class_weight=None)")

    # 2. Model Balanced
    model_bal = build_pipeline(class_weight="balanced")
    model_bal.fit(X_train, y_train)
    metrics_bal = evaluate_model(model_bal, X_test, y_test, "Decision Tree Balanced (class_weight='balanced')")

    # Simpan model
    joblib.dump(model_std, ARTIFACTS_DIR / "model_dt_standard.joblib")
    joblib.dump(model_bal, ARTIFACTS_DIR / "model_dt_balanced.joblib")

    # Simpan aturan IF-THEN (export_text)
    rules_std = export_text(model_std.named_steps["classifier"], feature_names=ALL_FEATURES)
    rules_bal = export_text(model_bal.named_steps["classifier"], feature_names=ALL_FEATURES)
    rules_content = (
        "=== ATURAN KEPUTUSAN: DECISION TREE BALANCED (DIREKOMENDASIKAN) ===\n"
        + rules_bal
        + "\n\n=== ATURAN KEPUTUSAN: DECISION TREE STANDARD ===\n"
        + rules_std
    )
    (ARTIFACTS_DIR / "decision_tree_rules.txt").write_text(rules_content, encoding="utf-8")

    # Simpan visualisasi
    save_confusion_matrix_plot(
        np.array(metrics_std["confusion_matrix"]),
        np.array(metrics_bal["confusion_matrix"]),
        ARTIFACTS_DIR / "confusion_matrix.png",
    )
    save_feature_importance_plot(
        metrics_bal["top10_feature_importance"],
        ARTIFACTS_DIR / "feature_importance.png",
    )
    save_tree_plot(model_bal, ARTIFACTS_DIR / "decision_tree_plot.png")

    # Metadata untuk UI Streamlit (kategori unik + median/min/max numerik)
    categorical_options = {}
    for col in CATEGORICAL_FEATURES:
        vals = sorted({str(v).strip() for v in X[col].dropna().tolist() if str(v).strip() != ""})
        if "Unknown" not in vals:
            vals.append("Unknown")
        categorical_options[col] = vals

    numeric_stats = {}
    for col in NUMERIC_FEATURES:
        series = X[col].dropna()
        numeric_stats[col] = {
            "median": float(series.median()) if not series.empty else 0.0,
            "min": float(series.min()) if not series.empty else 0.0,
            "max": float(series.max()) if not series.empty else 10.0,
        }

    summary = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_names": CLASS_NAMES,
        "class_distribution": {k: int(v) for k, v in y.value_counts().to_dict().items()},
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_stats": numeric_stats,
        "categorical_options": categorical_options,
        "models": {
            "balanced": metrics_bal,
            "standard": metrics_std,
        },
    }

    (ARTIFACTS_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Semua artefak berhasil disimpan ke: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

