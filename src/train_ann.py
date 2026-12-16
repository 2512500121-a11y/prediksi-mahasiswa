"""
Tahap Training Model ANN Baseline - Prediksi Risiko Akademik Mahasiswa.

Melatih MLPClassifier (Artificial Neural Network) sebagai model baseline
pada data yang sudah diproses tanpa data leakage, menyimpan model dengan joblib,
serta menampilkan metrik evaluasi (accuracy, precision, recall, F1 per kelas,
dan confusion matrix).
"""

from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.neural_network import MLPClassifier

# Pastikan direktori root proyek ada di sys.path agar import src.preprocess selalu berhasil
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocess import MODELS_DIR, preprocess_and_save


def train_baseline_ann(models_dir: Path = MODELS_DIR):
    """Melatih model MLPClassifier baseline, mengevaluasi pada data uji, dan menyimpan model."""
    # 1. Jalankan preprocessing (fit hanya pada data latih)
    data = preprocess_and_save(models_dir=models_dir, verbose=True)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    label_encoder = data["label_encoder"]
    class_names = list(label_encoder.classes_)

    # 2. Bangun model ANN baseline sesuai spesifikasi:
    #    - 2 hidden layer: 64 neuron dan 32 neuron
    #    - max_iter=300 epoch maksimum
    #    - random_state=42 agar hasil eksperimen dapat direproduksi
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=300,
        random_state=42,
    )

    print("\n=== Pelatihan ANN Baseline (MLPClassifier) ===")
    model.fit(X_train, y_train)
    print(f"Jumlah iterasi selesai : {model.n_iter_} / {model.max_iter}")
    print(f"Loss terakhir          : {model.loss_:.4f}")

    # 3. Simpan model baseline menggunakan joblib
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "ann_baseline.joblib"
    joblib.dump(model, model_path)
    print(f"Model disimpan ke      : {model_path}")

    # 4. Prediksi dan evaluasi pada data uji (20%)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== Hasil Evaluasi Data Uji (20%) ===")
    print(f"Accuracy : {acc:.4f} ({acc * 100:.2f}%)")

    # Precision, Recall, F1-score per kelas secara terstruktur
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=range(len(class_names)),
        average=None,
        zero_division=0,
    )
    metrics_df = pd.DataFrame(
        {
            "Kelas": class_names,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support,
        }
    )
    print("\nMetrik per Kelas:")
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nClassification Report Lengkap:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    # Confusion Matrix dengan label baris (Aktual) dan kolom (Prediksi)
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Aktual_{c}" for c in class_names],
        columns=[f"Pred_{c}" for c in class_names],
    )
    print("Confusion Matrix:")
    print(cm_df)

    return model, acc, metrics_df, cm_df


if __name__ == "__main__":
    train_baseline_ann()
