"""
Tahap Sistem Logika Fuzzy (Mamdani) - Rekomendasi Pendampingan Mahasiswa.

Modul ini menggabungkan keluaran probabilitas risiko dari model ANN (MLPClassifier)
dengan indikator performa akademik mahasiswa (nilai rata-rata semester 1-2 dan
rasio mata kuliah lulus terhadap yang diambil) menggunakan scikit-fuzzy.
"""

from pathlib import Path
import sys
import joblib
import matplotlib
matplotlib.use("Agg")  # Backend non-GUI agar aman dijalankan di terminal/server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Pastikan root proyek ada di sys.path agar import modul lokal berjalan lancar
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocess import DATA_PATH, MODELS_DIR, TARGET_COL

REPORTS_DIR = ROOT_DIR / "reports"

# Tabel definisi variabel fuzzy (untuk dokumentasi & materi presentasi/PPT)
FUZZY_VARIABLES_TABLE = [
    {
        "Peran": "Input 1",
        "Variabel": "skor_risiko",
        "Sumber": "Probabilitas kelas Dropout dari ANN",
        "Rentang": "0.0 - 1.0",
        "Rendah": "trapmf [0.00, 0.00, 0.25, 0.45]",
        "Sedang": "trimf [0.30, 0.50, 0.70]",
        "Tinggi": "trapmf [0.55, 0.75, 1.00, 1.00]",
    },
    {
        "Peran": "Input 2",
        "Variabel": "nilai_akademik",
        "Sumber": "Rata-rata grade sem 1 & 2 (skala 0-20)",
        "Rentang": "0.0 - 20.0",
        "Rendah": "trapmf [0.0, 0.0, 8.0, 11.0]",
        "Sedang": "trimf [9.5, 12.0, 14.5]",
        "Tinggi": "trapmf [13.0, 15.0, 20.0, 20.0]",
    },
    {
        "Peran": "Input 3",
        "Variabel": "rasio_kelulusan",
        "Sumber": "(approved_1+2) / (enrolled_1+2)",
        "Rentang": "0.0 - 1.0",
        "Rendah": "trapmf [0.00, 0.00, 0.35, 0.55]",
        "Sedang": "trimf [0.45, 0.70, 0.90]",
        "Tinggi": "trapmf [0.80, 0.92, 1.00, 1.00]",
    },
    {
        "Peran": "Output",
        "Variabel": "urgensi_pendampingan",
        "Sumber": "Defuzzifikasi Centroid",
        "Rentang": "0 - 100",
        "Rendah": "trapmf [0, 0, 25, 45]",
        "Sedang": "trimf [30, 50, 70]",
        "Tinggi": "trapmf [55, 75, 100, 100]",
    },
]

# Definisi 12 rule fuzzy Mamdani yang mencakup seluruh kombinasi input (tanpa celah)
FUZZY_RULES_SPEC = [
    {
        "id": "R1",
        "kondisi": "skor_risiko=Tinggi AND rasio_kelulusan=Rendah",
        "output": "Tinggi",
        "alasan": "Risiko ANN tinggi disertai banyak mata kuliah tidak lulus.",
    },
    {
        "id": "R2",
        "kondisi": "skor_risiko=Tinggi AND nilai_akademik=Rendah",
        "output": "Tinggi",
        "alasan": "Risiko ANN tinggi disertai nilai rata-rata di bawah standar.",
    },
    {
        "id": "R3",
        "kondisi": "skor_risiko=Tinggi AND nilai_akademik=Sedang AND rasio_kelulusan=Sedang",
        "output": "Tinggi",
        "alasan": "Risiko ANN tinggi dan performa akademik belum aman.",
    },
    {
        "id": "R4",
        "kondisi": "skor_risiko=Tinggi AND nilai_akademik=Tinggi AND rasio_kelulusan=Sedang",
        "output": "Sedang",
        "alasan": "Risiko ANN tinggi tetapi nilai baik; perlu pendampingan terarah.",
    },
    {
        "id": "R5",
        "kondisi": "skor_risiko=Tinggi AND (nilai_akademik=Sedang OR Tinggi) AND rasio_kelulusan=Tinggi",
        "output": "Sedang",
        "alasan": "Risiko ANN tinggi meski kelulusan baik (indikasi faktor non-nilai).",
    },
    {
        "id": "R6",
        "kondisi": "skor_risiko=Sedang AND rasio_kelulusan=Rendah",
        "output": "Tinggi",
        "alasan": "Risiko moderat tetapi rasio kelulusan rendah; rawan tertinggal SKS.",
    },
    {
        "id": "R7",
        "kondisi": "skor_risiko=Sedang AND nilai_akademik=Rendah AND (rasio_kelulusan=Sedang OR Tinggi)",
        "output": "Sedang",
        "alasan": "Risiko moderat dengan nilai rendah; perlu mentoring belajar.",
    },
    {
        "id": "R8",
        "kondisi": "skor_risiko=Sedang AND (nilai_akademik=Sedang OR Tinggi) AND rasio_kelulusan=Sedang",
        "output": "Sedang",
        "alasan": "Risiko dan rasio kelulusan berada di tingkat menengah.",
    },
    {
        "id": "R9",
        "kondisi": "skor_risiko=Sedang AND nilai_akademik=Sedang AND rasio_kelulusan=Tinggi",
        "output": "Sedang",
        "alasan": "Kelulusan tinggi tetapi risiko ANN dan nilai masih menengah.",
    },
    {
        "id": "R10",
        "kondisi": "skor_risiko=Sedang AND nilai_akademik=Tinggi AND rasio_kelulusan=Tinggi",
        "output": "Rendah",
        "alasan": "Nilai dan kelulusan sangat baik sehingga cukup pemantauan berkala.",
    },
    {
        "id": "R11",
        "kondisi": "skor_risiko=Rendah AND (nilai_akademik=Rendah OR rasio_kelulusan=Rendah)",
        "output": "Sedang",
        "alasan": "ANN memprediksi aman, namun nilai/rasio lulus rendah tetap perlu mentoring.",
    },
    {
        "id": "R12",
        "kondisi": "skor_risiko=Rendah AND (nilai_akademik=Sedang OR Tinggi) AND (rasio_kelulusan=Sedang OR Tinggi)",
        "output": "Rendah",
        "alasan": "Risiko rendah serta nilai dan rasio kelulusan memadai.",
    },
]


def build_fuzzy_system():
    """Membangun variabel Antecedent/Consequent, membership functions, dan ControlSystem."""
    # Universe (domain nilai) tiap variabel
    skor_risiko = ctrl.Antecedent(np.linspace(0.0, 1.0, 101), "skor_risiko")
    nilai_akademik = ctrl.Antecedent(np.linspace(0.0, 20.0, 201), "nilai_akademik")
    rasio_kelulusan = ctrl.Antecedent(np.linspace(0.0, 1.0, 101), "rasio_kelulusan")
    urgensi = ctrl.Consequent(np.linspace(0.0, 100.0, 101), "urgensi_pendampingan", defuzzify_method="centroid")

    # Membership functions Input 1: Skor Risiko ANN (0 - 1)
    skor_risiko["rendah"] = fuzz.trapmf(skor_risiko.universe, [0.0, 0.0, 0.25, 0.45])
    skor_risiko["sedang"] = fuzz.trimf(skor_risiko.universe, [0.30, 0.50, 0.70])
    skor_risiko["tinggi"] = fuzz.trapmf(skor_risiko.universe, [0.55, 0.75, 1.0, 1.0])

    # Membership functions Input 2: Nilai Rata-rata Semester 1 & 2 (0 - 20)
    nilai_akademik["rendah"] = fuzz.trapmf(nilai_akademik.universe, [0.0, 0.0, 8.0, 11.0])
    nilai_akademik["sedang"] = fuzz.trimf(nilai_akademik.universe, [9.5, 12.0, 14.5])
    nilai_akademik["tinggi"] = fuzz.trapmf(nilai_akademik.universe, [13.0, 15.0, 20.0, 20.0])

    # Membership functions Input 3: Rasio Mata Kuliah Lulus (0 - 1)
    rasio_kelulusan["rendah"] = fuzz.trapmf(rasio_kelulusan.universe, [0.0, 0.0, 0.35, 0.55])
    rasio_kelulusan["sedang"] = fuzz.trimf(rasio_kelulusan.universe, [0.45, 0.70, 0.90])
    rasio_kelulusan["tinggi"] = fuzz.trapmf(rasio_kelulusan.universe, [0.80, 0.92, 1.0, 1.0])

    # Membership functions Output: Tingkat Urgensi Pendampingan (0 - 100)
    urgensi["rendah"] = fuzz.trapmf(urgensi.universe, [0.0, 0.0, 25.0, 45.0])
    urgensi["sedang"] = fuzz.trimf(urgensi.universe, [30.0, 50.0, 70.0])
    urgensi["tinggi"] = fuzz.trapmf(urgensi.universe, [55.0, 75.0, 100.0, 100.0])

    # Definisi 12 rule Mamdani sesuai FUZZY_RULES_SPEC
    rules = [
        ctrl.Rule(skor_risiko["tinggi"] & rasio_kelulusan["rendah"], urgensi["tinggi"], label="R1"),
        ctrl.Rule(skor_risiko["tinggi"] & nilai_akademik["rendah"], urgensi["tinggi"], label="R2"),
        ctrl.Rule(
            skor_risiko["tinggi"] & nilai_akademik["sedang"] & rasio_kelulusan["sedang"],
            urgensi["tinggi"],
            label="R3",
        ),
        ctrl.Rule(
            skor_risiko["tinggi"] & nilai_akademik["tinggi"] & rasio_kelulusan["sedang"],
            urgensi["sedang"],
            label="R4",
        ),
        ctrl.Rule(
            skor_risiko["tinggi"]
            & (nilai_akademik["sedang"] | nilai_akademik["tinggi"])
            & rasio_kelulusan["tinggi"],
            urgensi["sedang"],
            label="R5",
        ),
        ctrl.Rule(skor_risiko["sedang"] & rasio_kelulusan["rendah"], urgensi["tinggi"], label="R6"),
        ctrl.Rule(
            skor_risiko["sedang"]
            & nilai_akademik["rendah"]
            & (rasio_kelulusan["sedang"] | rasio_kelulusan["tinggi"]),
            urgensi["sedang"],
            label="R7",
        ),
        ctrl.Rule(
            skor_risiko["sedang"]
            & (nilai_akademik["sedang"] | nilai_akademik["tinggi"])
            & rasio_kelulusan["sedang"],
            urgensi["sedang"],
            label="R8",
        ),
        ctrl.Rule(
            skor_risiko["sedang"] & nilai_akademik["sedang"] & rasio_kelulusan["tinggi"],
            urgensi["sedang"],
            label="R9",
        ),
        ctrl.Rule(
            skor_risiko["sedang"] & nilai_akademik["tinggi"] & rasio_kelulusan["tinggi"],
            urgensi["rendah"],
            label="R10",
        ),
        ctrl.Rule(
            skor_risiko["rendah"] & (nilai_akademik["rendah"] | rasio_kelulusan["rendah"]),
            urgensi["sedang"],
            label="R11",
        ),
        ctrl.Rule(
            skor_risiko["rendah"]
            & (nilai_akademik["sedang"] | nilai_akademik["tinggi"])
            & (rasio_kelulusan["sedang"] | rasio_kelulusan["tinggi"]),
            urgensi["rendah"],
            label="R12",
        ),
    ]

    control_system = ctrl.ControlSystem(rules)
    return {
        "control_system": control_system,
        "skor_risiko": skor_risiko,
        "nilai_akademik": nilai_akademik,
        "rasio_kelulusan": rasio_kelulusan,
        "urgensi": urgensi,
        "rules": rules,
    }


def _compute_membership_degrees(fuzzy_objs: dict, risk_val: float, grade_val: float, ratio_val: float) -> dict:
    """Menghitung derajat keanggotaan crisp input pada tiap himpunan fuzzy."""
    sr = fuzzy_objs["skor_risiko"]
    na = fuzzy_objs["nilai_akademik"]
    rk = fuzzy_objs["rasio_kelulusan"]

    return {
        "skor_risiko": {
            label: float(fuzz.interp_membership(sr.universe, sr[label].mf, risk_val))
            for label in ("rendah", "sedang", "tinggi")
        },
        "nilai_akademik": {
            label: float(fuzz.interp_membership(na.universe, na[label].mf, grade_val))
            for label in ("rendah", "sedang", "tinggi")
        },
        "rasio_kelulusan": {
            label: float(fuzz.interp_membership(rk.universe, rk[label].mf, ratio_val))
            for label in ("rendah", "sedang", "tinggi")
        },
    }


def _evaluate_active_rules(deg: dict) -> list[dict]:
    """Menghitung firing strength tiap rule (min untuk AND, max untuk OR) dan mengembalikan yang aktif."""
    sr = deg["skor_risiko"]
    na = deg["nilai_akademik"]
    rk = deg["rasio_kelulusan"]

    strengths = {
        "R1": min(sr["tinggi"], rk["rendah"]),
        "R2": min(sr["tinggi"], na["rendah"]),
        "R3": min(sr["tinggi"], na["sedang"], rk["sedang"]),
        "R4": min(sr["tinggi"], na["tinggi"], rk["sedang"]),
        "R5": min(sr["tinggi"], max(na["sedang"], na["tinggi"]), rk["tinggi"]),
        "R6": min(sr["sedang"], rk["rendah"]),
        "R7": min(sr["sedang"], na["rendah"], max(rk["sedang"], rk["tinggi"])),
        "R8": min(sr["sedang"], max(na["sedang"], na["tinggi"]), rk["sedang"]),
        "R9": min(sr["sedang"], na["sedang"], rk["tinggi"]),
        "R10": min(sr["sedang"], na["tinggi"], rk["tinggi"]),
        "R11": min(sr["rendah"], max(na["rendah"], rk["rendah"])),
        "R12": min(sr["rendah"], max(na["sedang"], na["tinggi"]), max(rk["sedang"], rk["tinggi"])),
    }

    active = []
    for spec in FUZZY_RULES_SPEC:
        w = strengths[spec["id"]]
        if w > 1e-6:
            active.append(
                {
                    "id_rule": spec["id"],
                    "kondisi": spec["kondisi"],
                    "output": spec["output"],
                    "derajat_aktif": round(float(w), 4),
                    "alasan": spec["alasan"],
                }
            )

    # Urutkan dari rule dengan derajat aktif terbesar agar mudah dibaca
    active.sort(key=lambda r: r["derajat_aktif"], reverse=True)
    return active


def map_urgency_to_recommendation(skor_urgensi: float) -> tuple[str, str]:
    """Memetakan skor urgensi fuzzy (0-100) ke level risiko dan rekomendasi pendampingan."""
    if skor_urgensi < 40.0:
        return "Rendah", "Pantau berkala"
    if skor_urgensi < 70.0:
        return "Sedang", "Mentoring"
    return "Tinggi", "Konseling akademik intensif"


def evaluate_fuzzy(skor_risiko: float, nilai_akademik: float, rasio_kelulusan: float, fuzzy_objs=None) -> dict:
    """Menjalankan inferensi fuzzy dari 3 nilai input crisp menjadi level risiko & rekomendasi."""
    if fuzzy_objs is None:
        fuzzy_objs = build_fuzzy_system()

    # Pastikan input berada pada batas domain universe
    risk_val = float(np.clip(skor_risiko, 0.0, 1.0))
    grade_val = float(np.clip(nilai_akademik, 0.0, 20.0))
    ratio_val = float(np.clip(rasio_kelulusan, 0.0, 1.0))

    sim = ctrl.ControlSystemSimulation(fuzzy_objs["control_system"])
    sim.input["skor_risiko"] = risk_val
    sim.input["nilai_akademik"] = grade_val
    sim.input["rasio_kelulusan"] = ratio_val
    sim.compute()

    skor_urgensi = float(sim.output["urgensi_pendampingan"])
    level_risiko, rekomendasi = map_urgency_to_recommendation(skor_urgensi)
    derajat_keanggotaan = _compute_membership_degrees(fuzzy_objs, risk_val, grade_val, ratio_val)
    rule_aktif = _evaluate_active_rules(derajat_keanggotaan)

    return {
        "skor_urgensi": round(skor_urgensi, 2),
        "level_risiko": level_risiko,
        "rekomendasi": rekomendasi,
        "derajat_keanggotaan": derajat_keanggotaan,
        "rule_aktif": rule_aktif,
    }


def extract_fuzzy_academic_indicators(student_row: pd.Series | dict) -> tuple[float, float]:
    """Menghitung (nilai_akademik rata-rata sem 1-2, rasio_kelulusan sem 1-2) dari data mahasiswa."""
    g1 = float(student_row["Curricular units 1st sem (grade)"])
    g2 = float(student_row["Curricular units 2nd sem (grade)"])
    nilai_akademik = float(np.clip((g1 + g2) / 2.0, 0.0, 20.0))

    enrolled = float(student_row["Curricular units 1st sem (enrolled)"]) + float(
        student_row["Curricular units 2nd sem (enrolled)"]
    )
    approved = float(student_row["Curricular units 1st sem (approved)"]) + float(
        student_row["Curricular units 2nd sem (approved)"]
    )
    rasio_kelulusan = float(np.clip(approved / enrolled, 0.0, 1.0)) if enrolled > 0 else 0.0

    return nilai_akademik, rasio_kelulusan


def predict_student_risk(
    student_data: dict | pd.Series | pd.DataFrame,
    model=None,
    preprocessor=None,
    label_encoder=None,
    fuzzy_objs=None,
    model_path: Path = MODELS_DIR / "ann_baseline.joblib",
) -> dict:
    """
    Memprediksi risiko satu mahasiswa: memanggil ANN lalu sistem fuzzy.

    Mengembalikan probabilitas tiap kelas, skor risiko ANN, level risiko,
    rekomendasi pendampingan, dan daftar rule fuzzy yang aktif.
    """
    if preprocessor is None:
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    if label_encoder is None:
        label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    if model is None:
        model = joblib.load(model_path)
    if fuzzy_objs is None:
        fuzzy_objs = build_fuzzy_system()

    # Normalisasi input menjadi DataFrame 1 baris dan Series 1 baris
    if isinstance(student_data, pd.DataFrame):
        if len(student_data) != 1:
            raise ValueError("student_data DataFrame harus berisi tepat 1 baris mahasiswa.")
        df_row = student_data.copy()
    elif isinstance(student_data, pd.Series):
        df_row = student_data.to_frame().T
    elif isinstance(student_data, dict):
        df_row = pd.DataFrame([student_data])
    else:
        raise TypeError("student_data harus berupa dict, pandas Series, atau DataFrame 1 baris.")

    if TARGET_COL in df_row.columns:
        df_row = df_row.drop(columns=[TARGET_COL])

    # 1. Prediksi probabilitas kelas menggunakan ANN (pipeline preprocessor -> model)
    X_proc = preprocessor.transform(df_row)
    probs = model.predict_proba(X_proc)[0]
    class_names = list(label_encoder.classes_)
    probabilitas_kelas = {cls: round(float(p), 4) for cls, p in zip(class_names, probs)}

    pred_idx = int(np.argmax(probs))
    prediksi_kelas_ann = class_names[pred_idx]
    skor_risiko = float(probabilitas_kelas["Dropout"])

    # 2. Hitung indikator akademik untuk input fuzzy
    row_series = df_row.iloc[0]
    nilai_akademik, rasio_kelulusan = extract_fuzzy_academic_indicators(row_series)

    # 3. Inferensi fuzzy
    fuzzy_res = evaluate_fuzzy(
        skor_risiko=skor_risiko,
        nilai_akademik=nilai_akademik,
        rasio_kelulusan=rasio_kelulusan,
        fuzzy_objs=fuzzy_objs,
    )

    return {
        "prediksi_kelas_ann": prediksi_kelas_ann,
        "probabilitas_kelas": probabilitas_kelas,
        "skor_risiko": round(skor_risiko, 4),
        "nilai_akademik": round(nilai_akademik, 2),
        "rasio_kelulusan": round(rasio_kelulusan, 4),
        "skor_urgensi": fuzzy_res["skor_urgensi"],
        "level_risiko": fuzzy_res["level_risiko"],
        "rekomendasi": fuzzy_res["rekomendasi"],
        "derajat_keanggotaan": fuzzy_res["derajat_keanggotaan"],
        "rule_aktif": fuzzy_res["rule_aktif"],
    }


def save_membership_plots(output_path: Path = REPORTS_DIR / "fuzzy_membership_functions.png", fuzzy_objs=None):
    """Menyimpan plot membership function seluruh variabel input & output ke reports/."""
    if fuzzy_objs is None:
        fuzzy_objs = build_fuzzy_system()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    colors = {"rendah": "#2ca02c", "sedang": "#ff7f0e", "tinggi": "#d62728"}
    out_colors = {"rendah": "#2ca02c", "sedang": "#ff7f0e", "tinggi": "#d62728"}

    panels = [
        (axes[0, 0], fuzzy_objs["skor_risiko"], "Input 1: Skor Risiko ANN (Probabilitas Dropout)", "Probabilitas (0 - 1)", colors),
        (axes[0, 1], fuzzy_objs["nilai_akademik"], "Input 2: Rata-rata Nilai Semester 1-2", "Nilai (0 - 20)", colors),
        (axes[1, 0], fuzzy_objs["rasio_kelulusan"], "Input 3: Rasio Mata Kuliah Lulus (Sem 1-2)", "Rasio Lulus / Diambil (0 - 1)", colors),
        (axes[1, 1], fuzzy_objs["urgensi"], "Output: Tingkat Urgensi Pendampingan", "Skor Urgensi (0 - 100)", out_colors),
    ]

    for ax, var, title, xlabel, cmap in panels:
        for term in ("rendah", "sedang", "tinggi"):
            ax.plot(var.universe, var[term].mf, label=term.capitalize(), color=cmap[term], linewidth=2.2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Derajat Keanggotaan", fontsize=9.5)
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=True)

    # Tandai batas keputusan rekomendasi pada plot output
    axes[1, 1].set_ylim(-0.05, 1.22)
    axes[1, 1].axvline(40, color="gray", linestyle=":", linewidth=1.4)
    axes[1, 1].axvline(70, color="gray", linestyle=":", linewidth=1.4)
    axes[1, 1].text(20, 1.07, "Pantau berkala (<40)", ha="center", fontsize=8, color="#1f6f1f", fontweight="bold")
    axes[1, 1].text(55, 1.07, "Mentoring (40-70)", ha="center", fontsize=8, color="#a85500", fontweight="bold")
    axes[1, 1].text(85, 1.07, "Konseling (>=70)", ha="center", fontsize=8, color="#9e1b1b", fontweight="bold")

    fig.suptitle("Fungsi Keanggotaan Sistem Fuzzy (Mamdani - Centroid)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def print_tables_for_ppt():
    """Mencetak tabel variabel dan tabel rule fuzzy agar mudah disalin ke PPT."""
    print("=== TABEL VARIABEL & MEMBERSHIP FUNCTIONS (UNTUK PPT) ===")
    var_df = pd.DataFrame(FUZZY_VARIABLES_TABLE)
    print(var_df.to_string(index=False))

    print("\n=== TABEL 12 RULE FUZZY MAMDANI (UNTUK PPT) ===")
    rule_df = pd.DataFrame(
        [
            {
                "Rule": r["id"],
                "Kondisi (IF)": r["kondisi"],
                "Urgensi (THEN)": r["output"],
                "Alasan Singkat": r["alasan"],
            }
            for r in FUZZY_RULES_SPEC
        ]
    )
    print(rule_df.to_string(index=False))


def predict_batch_risk(
    df: pd.DataFrame,
    model=None,
    preprocessor=None,
    label_encoder=None,
    fuzzy_objs=None,
    model_path: Path = MODELS_DIR / "ann_baseline.joblib",
) -> pd.DataFrame:
    """Memprediksi risiko & rekomendasi untuk banyak baris mahasiswa (batch CSV)."""
    if preprocessor is None:
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    if label_encoder is None:
        label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    if model is None:
        model = joblib.load(model_path)
    if fuzzy_objs is None:
        fuzzy_objs = build_fuzzy_system()

    df_feat = df.drop(columns=[TARGET_COL]) if TARGET_COL in df.columns else df.copy()
    X_proc = preprocessor.transform(df_feat)
    probs = model.predict_proba(X_proc)
    class_names = list(label_encoder.classes_)
    dropout_idx = class_names.index("Dropout")

    rows = []
    for i in range(len(df_feat)):
        row_series = df_feat.iloc[i]
        row_probs = probs[i]
        pred_cls = class_names[int(np.argmax(row_probs))]
        skor_risiko = float(row_probs[dropout_idx])
        nilai_akademik, rasio_kelulusan = extract_fuzzy_academic_indicators(row_series)
        fuzzy_res = evaluate_fuzzy(
            skor_risiko=skor_risiko,
            nilai_akademik=nilai_akademik,
            rasio_kelulusan=rasio_kelulusan,
            fuzzy_objs=fuzzy_objs,
        )
        rows.append(
            {
                "Prediksi_ANN": pred_cls,
                "Prob_Dropout": round(skor_risiko, 4),
                "Prob_Enrolled": round(float(row_probs[class_names.index("Enrolled")]), 4),
                "Prob_Graduate": round(float(row_probs[class_names.index("Graduate")]), 4),
                "Nilai_Rata2_Sem1_2": round(nilai_akademik, 2),
                "Rasio_Lulus_Sem1_2": round(rasio_kelulusan, 4),
                "Skor_Urgensi_Fuzzy": fuzzy_res["skor_urgensi"],
                "Level_Risiko": fuzzy_res["level_risiko"],
                "Rekomendasi": fuzzy_res["rekomendasi"],
            }
        )
    return pd.DataFrame(rows)


def demo_conflict_cases(fuzzy_objs=None):
    """Menguji 2 kasus konflik antara skor ANN dan indikator akademik (nilai + rasio lulus)."""
    if fuzzy_objs is None:
        fuzzy_objs = build_fuzzy_system()

    print("\n=== ATURAN BATAS SKOR URGENSI -> REKOMENDASI ===")
    print("  - Skor Urgensi < 40.0         -> Level Risiko: Rendah | Rekomendasi: Pantau berkala")
    print("  - 40.0 <= Skor Urgensi < 70.0 -> Level Risiko: Sedang | Rekomendasi: Mentoring")
    print("  - Skor Urgensi >= 70.0        -> Level Risiko: Tinggi | Rekomendasi: Konseling akademik intensif")

    cases = [
        (
            "Kasus Konflik (a): Skor ANN Tinggi, tetapi Nilai & Rasio Lulus Bagus",
            {"skor_risiko": 0.85, "nilai_akademik": 16.0, "rasio_kelulusan": 0.95},
        ),
        (
            "Kasus Konflik (b): Skor ANN Rendah, tetapi Nilai & Rasio Lulus Sangat Buruk",
            {"skor_risiko": 0.10, "nilai_akademik": 4.0, "rasio_kelulusan": 0.20},
        ),
    ]

    print("\n=== UJI 2 KASUS KONFLIK FUZZY ===")
    for title, inp in cases:
        res = evaluate_fuzzy(**inp, fuzzy_objs=fuzzy_objs)
        print(f"\n--- {title} ---")
        print(
            f"Input Fuzzy        : skor_risiko={inp['skor_risiko']:.2f}, "
            f"nilai_akademik={inp['nilai_akademik']:.2f}/20, "
            f"rasio_kelulusan={inp['rasio_kelulusan']:.2%}"
        )
        print(f"Skor Urgensi Fuzzy : {res['skor_urgensi']:.2f} / 100")
        print(f"Level Risiko       : {res['level_risiko']}")
        print(f"Rekomendasi        : {res['rekomendasi']}")
        print("Rule Aktif         :")
        for r in res["rule_aktif"]:
            print(f"  - [{r['id_rule']}] (derajat={r['derajat_aktif']:.4f}) IF {r['kondisi']} -> {r['output']}")


def demo_three_real_students(fuzzy_objs=None):
    """Menguji sistem ANN + Fuzzy pada 3 contoh mahasiswa nyata dari data uji (risiko rendah, sedang, tinggi)."""
    from sklearn.model_selection import train_test_split

    if fuzzy_objs is None:
        fuzzy_objs = build_fuzzy_system()

    df = pd.read_csv(DATA_PATH)
    # Ambil split data uji yang persis sama dengan tahap preprocessing agar bebas leakage
    _, df_test = train_test_split(df, test_size=0.20, random_state=42, stratify=df[TARGET_COL])

    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    model = joblib.load(MODELS_DIR / "ann_baseline.joblib")

    # Evaluasi seluruh data uji untuk memilih 1 sampel nyata per kategori risiko
    chosen = {}
    for idx, row in df_test.iterrows():
        res = predict_student_risk(
            row,
            model=model,
            preprocessor=preprocessor,
            label_encoder=label_encoder,
            fuzzy_objs=fuzzy_objs,
        )
        lvl = res["level_risiko"]
        # Pilih sampel yang representatif (nilai urgensi jelas berada di tiap level dan sesuai aktual)
        if lvl == "Rendah" and "Rendah" not in chosen and row[TARGET_COL] == "Graduate" and res["skor_urgensi"] < 25:
            chosen["Rendah"] = (idx, row, res)
        elif lvl == "Sedang" and "Sedang" not in chosen and 45 <= res["skor_urgensi"] <= 60:
            chosen["Sedang"] = (idx, row, res)
        elif lvl == "Tinggi" and "Tinggi" not in chosen and row[TARGET_COL] == "Dropout" and res["skor_urgensi"] > 78:
            chosen["Tinggi"] = (idx, row, res)
        if len(chosen) == 3:
            break

    print("\n=== UJI 3 MAHASISWA NYATA DARI DATA UJI (ANN + FUZZY) ===")
    for kategori in ("Rendah", "Sedang", "Tinggi"):
        idx, row, res = chosen[kategori]
        print(f"\n--- Contoh Risiko {kategori} (Index Dataset: {idx} | Target Aktual: {row[TARGET_COL]}) ---")
        print(f"Prediksi Kelas ANN  : {res['prediksi_kelas_ann']}")
        print(f"Probabilitas Kelas  : {res['probabilitas_kelas']}")
        print(f"Input Fuzzy         : skor_risiko={res['skor_risiko']:.4f}, nilai_akademik={res['nilai_akademik']:.2f}/20, rasio_kelulusan={res['rasio_kelulusan']:.2%}")
        print(f"Skor Urgensi Fuzzy  : {res['skor_urgensi']:.2f} / 100")
        print(f"Level Risiko        : {res['level_risiko']}")
        print(f"Rekomendasi         : {res['rekomendasi']}")
        print("Rule Aktif          :")
        for r in res["rule_aktif"]:
            print(f"  - [{r['id_rule']}] (derajat={r['derajat_aktif']:.4f}) IF {r['kondisi']} -> {r['output']}")


if __name__ == "__main__":
    fuzzy_objs = build_fuzzy_system()
    print_tables_for_ppt()
    plot_file = save_membership_plots(fuzzy_objs=fuzzy_objs)
    print(f"\nPlot membership function disimpan ke: {plot_file}")
    demo_three_real_students(fuzzy_objs=fuzzy_objs)
    demo_conflict_cases(fuzzy_objs=fuzzy_objs)
