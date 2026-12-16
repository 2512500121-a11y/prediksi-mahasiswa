"""
Tahap Preprocessing Data - Prediksi Risiko Akademik Mahasiswa.

Modul ini menyiapkan data mentah dari data/student_success.csv agar siap
digunakan oleh model Artificial Neural Network (MLPClassifier) tanpa data leakage.
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# Path default relatif terhadap root proyek
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "student_success.csv"
MODELS_DIR = ROOT_DIR / "models"

TARGET_COL = "Target"

# Daftar 9 kolom kategorikal nominal yang di dataset tersimpan sebagai kode angka.
# Kolom-kolom ini TIDAK boleh diperlakukan sebagai angka biasa (kontinu/ordinal),
# karena angkanya hanya label/ID kategori tanpa makna urutan atau besar-kecil.
# Contoh: Course bernilai 33 s.d. 9991 -> prodi kode 9991 tidak "lebih besar" dari 33.
CATEGORICAL_CODE_COLS = [
    "Marital Status",          # Kode status perkawinan (1..6)
    "Application mode",        # Kode jalur pendaftaran (1..57)
    "Course",                  # Kode program studi (33..9991)
    "Previous qualification",  # Kode jenis pendidikan sebelumnya (1..43)
    "Nacionality",             # Kode kewarganegaraan (1..109; ejaan asli dataset)
    "Mother's qualification",  # Kode jenjang pendidikan ibu (1..44)
    "Father's qualification",  # Kode jenjang pendidikan ayah (1..44)
    "Mother's occupation",     # Kode jenis pekerjaan ibu (0..194)
    "Father's occupation",     # Kode jenis pekerjaan ayah (0..195)
]

# Catatan kolom angka lain yang TIDAK dimasukkan ke one-hot encoding:
# - Application order: bersifat ordinal (urutan pilihan ke-1, ke-2, dst.)
# - 8 kolom biner (0/1): Daytime/evening attendance, Displaced, Educational special needs,
#   Debtor, Tuition fees up to date, Gender, Scholarship holder, International.
#   Nilainya sudah 0/1 sehingga cukup ditangani sebagai fitur numerik.
# - 18 kolom numerik lain (nilai, usia, jumlah SKS/unit, pengangguran, inflasi, PDB).


def load_and_split_data(data_path: Path = DATA_PATH):
    """Memuat dataset, memisahkan fitur/target, melakukan label encoding, dan split 80/20."""
    df = pd.read_csv(data_path)

    # 1. Pisahkan fitur (X) dan target (y) terlebih dahulu sebelum transformasi apa pun
    X = df.drop(columns=[TARGET_COL])
    y_raw = df[TARGET_COL]

    # 2. Split stratified 80% data latih dan 20% data uji dengan random_state=42
    #    Dilakukan SEBELUM fitting encoder dan scaler agar tidak terjadi data leakage!
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X,
        y_raw,
        test_size=0.20,
        random_state=42,
        stratify=y_raw,
    )

    # 3. Label-encode target (fit hanya di data latih):
    #    Dropout -> 0, Enrolled -> 1, Graduate -> 2
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)

    return X_train, X_test, y_train, y_test, label_encoder


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Membangun ColumnTransformer untuk one-hot encoding kategorikal & scaling numerik."""
    numeric_cols = [col for col in feature_columns if col not in CATEGORICAL_CODE_COLS]

    preprocessor = ColumnTransformer(
        transformers=[
            # One-hot encoding untuk kolom kategori berkode angka;
            # handle_unknown="ignore" mencegah error jika ada kode baru di data uji/prediksi
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_CODE_COLS,
            ),
            # StandardScaler menstandarkan fitur numerik (mean=0, std=1) agar ANN cepat konvergen
            ("num", StandardScaler(), numeric_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def preprocess_and_save(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
    verbose: bool = True,
):
    """Menjalankan seluruh pipeline preprocessing (fit HANYA di data latih) dan menyimpan artefak."""
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train_raw, X_test_raw, y_train, y_test, label_encoder = load_and_split_data(data_path)
    feature_columns = list(X_train_raw.columns)
    numeric_cols = [col for col in feature_columns if col not in CATEGORICAL_CODE_COLS]

    # Bangun dan FIT preprocessor HANYA pada data latih (X_train_raw)
    preprocessor = build_preprocessor(feature_columns)
    X_train = preprocessor.fit_transform(X_train_raw)

    # Data uji HANYA di-transform memakai parameter (rata-rata, std, kategori) dari data latih
    X_test = preprocessor.transform(X_test_raw)

    # Ambil objek StandardScaler yang sudah di-fit pada data latih
    scaler = preprocessor.named_transformers_["num"]

    # Simpan artefak preprocessing dengan joblib agar bisa dipakai ulang saat evaluasi & aplikasi
    scaler_path = models_dir / "scaler.joblib"
    preprocessor_path = models_dir / "preprocessor.joblib"
    label_encoder_path = models_dir / "label_encoder.joblib"

    joblib.dump(scaler, scaler_path)
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(label_encoder, label_encoder_path)

    feature_names = list(preprocessor.get_feature_names_out())

    if verbose:
        print("=== Ringkasan Preprocessing (Tanpa Data Leakage) ===")
        print(f"Total sampel         : {len(X_train_raw) + len(X_test_raw)}")
        print(f"Data latih (80%)     : {X_train_raw.shape[0]} baris")
        print(f"Data uji (20%)       : {X_test_raw.shape[0]} baris")
        print(f"Fitur awal           : {len(feature_columns)} kolom")
        print(f"  - Kategorikal kode : {len(CATEGORICAL_CODE_COLS)} kolom (OneHotEncoder)")
        print(f"  - Numerik & biner  : {len(numeric_cols)} kolom (StandardScaler)")
        print(f"Fitur setelah OHE    : {X_train.shape[1]} kolom")
        mapping = {cls: int(idx) for idx, cls in enumerate(label_encoder.classes_)}
        print(f"Mapping target       : {mapping}")
        print(f"Scaler disimpan ke   : {scaler_path}")
        print(f"Preprocessor disimpan: {preprocessor_path}")
        print(f"LabelEncoder disimpan: {label_encoder_path}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "label_encoder": label_encoder,
        "preprocessor": preprocessor,
        "scaler": scaler,
    }


if __name__ == "__main__":
    preprocess_and_save(verbose=True)
