"""
Aplikasi Web Streamlit - Sistem Prediksi Risiko Akademik Mahasiswa.

Menggabungkan Artificial Neural Network (MLPClassifier) untuk memprediksi
probabilitas Dropout/Enrolled/Graduate dan Sistem Logika Fuzzy (Mamdani)
untuk menentukan level risiko serta rekomendasi pendampingan akademik.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from src.fuzzy_system import (
    FUZZY_RULES_SPEC,
    FUZZY_VARIABLES_TABLE,
    build_fuzzy_system,
    predict_batch_risk,
    predict_student_risk,
)
from src.preprocess import CATEGORICAL_CODE_COLS, DATA_PATH, MODELS_DIR, TARGET_COL

ROOT_DIR = Path(__file__).resolve().parent
MF_PLOT_PATH = ROOT_DIR / "reports" / "fuzzy_membership_functions.png"
DISCLAIMER_TEXT = "Keputusan akhir tetap di dosen wali/konselor, bukan AI."

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Prediksi Risiko Akademik Mahasiswa",
    page_icon="🎓",
    layout="wide",
)


def tampilkan_disclaimer():
    """Menampilkan disclaimer wajib di setiap tab aplikasi."""
    st.warning(f"⚠️ **Disclaimer:** {DISCLAIMER_TEXT}")


@st.cache_resource
def load_artifacts():
    """Memuat model ANN, preprocessor, label encoder, dan sistem fuzzy sekali saja (cache)."""
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    baseline_model = joblib.load(MODELS_DIR / "ann_baseline.joblib")

    improved_path = MODELS_DIR / "ann_improved.joblib"
    improved_model = joblib.load(improved_path) if improved_path.exists() else None

    fuzzy_objs = build_fuzzy_system()
    return {
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "baseline_model": baseline_model,
        "improved_model": improved_model,
        "fuzzy_objs": fuzzy_objs,
    }


@st.cache_data
def load_dataset_splits():
    """Memuat dataset dan membentuk split 80/20 serta nilai default median/modus dari data latih."""
    df = pd.read_csv(DATA_PATH)
    df_train, df_test = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df[TARGET_COL]
    )

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    # Nilai default untuk Pilihan B diambil HANYA dari data latih (tanpa data leakage):
    # modus untuk kolom kategori/biner, median untuk kolom numerik
    binary_cols = [
        "Daytime/evening attendance",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International",
    ]
    defaults = {}
    for col in feature_cols:
        if col in CATEGORICAL_CODE_COLS or col in binary_cols:
            defaults[col] = int(df_train[col].mode().iloc[0])
        elif pd.api.types.is_integer_dtype(df_train[col]):
            defaults[col] = int(round(df_train[col].median()))
        else:
            defaults[col] = float(df_train[col].median())

    return df_train, df_test, feature_cols, defaults


def render_risk_card(level_risiko: str, rekomendasi: str, skor_urgensi: float, skor_risiko: float):
    """Menampilkan kartu berwarna sesuai level risiko (Rendah/Sedang/Tinggi)."""
    palet = {
        "Rendah": {"bg": "#e8f5e9", "border": "#2e7d32", "text": "#1b5e20", "ikon": "🟢"},
        "Sedang": {"bg": "#fff3e0", "border": "#ef6c00", "text": "#bf360c", "ikon": "🟠"},
        "Tinggi": {"bg": "#ffebee", "border": "#c62828", "text": "#b71c1c", "ikon": "🔴"},
    }
    style = palet.get(level_risiko, palet["Sedang"])

    st.markdown(
        f"""
        <div style="
            background-color: {style['bg']};
            border-left: 6px solid {style['border']};
            padding: 16px 20px;
            border-radius: 8px;
            margin-bottom: 12px;
        ">
            <h3 style="margin: 0 0 6px 0; color: {style['text']};">
                {style['ikon']} Level Risiko: {level_risiko}
            </h3>
            <p style="margin: 0 0 6px 0; font-size: 16px; color: #222;">
                <strong>Rekomendasi Pendampingan:</strong> {rekomendasi}
            </p>
            <p style="margin: 0; font-size: 14px; color: #444;">
                Skor Risiko ANN (Probabilitas Dropout): <strong>{skor_risiko:.2%}</strong> &nbsp;|&nbsp;
                Skor Urgensi Fuzzy: <strong>{skor_urgensi:.2f} / 100</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_chart(probabilitas_kelas: dict):
    """Membuat bar chart probabilitas tiap kelas dari ANN."""
    classes = list(probabilitas_kelas.keys())
    probs = [probabilitas_kelas[c] * 100 for c in classes]
    colors = ["#d62728" if c == "Dropout" else "#ff7f0e" if c == "Enrolled" else "#2ca02c" for c in classes]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(classes, probs, color=colors, width=0.55)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Probabilitas (%)")
    ax.set_title("Probabilitas Prediksi ANN per Kelas", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, p in zip(bars, probs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            p + 2.0,
            f"{p:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def compute_eval_metrics(model, preprocessor, label_encoder, df_test: pd.DataFrame) -> dict:
    """Menghitung metrik evaluasi model pada data uji."""
    X_test_raw = df_test.drop(columns=[TARGET_COL])
    y_test = label_encoder.transform(df_test[TARGET_COL])
    X_test = preprocessor.transform(X_test_raw)
    y_pred = model.predict(X_test)

    class_names = list(label_encoder.classes_)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=range(len(class_names)), average=None, zero_division=0
    )

    metrics_df = pd.DataFrame(
        {
            "Kelas": class_names,
            "Precision": np.round(precision, 4),
            "Recall": np.round(recall, 4),
            "F1-Score": np.round(f1, 4),
            "Support": support,
        }
    )
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1)),
        "metrics_df": metrics_df,
        "cm": cm,
        "class_names": class_names,
    }


def render_eval_block(title: str, eval_res: dict):
    """Menampilkan ringkasan metrik dan heatmap confusion matrix untuk satu model."""
    st.subheader(title)
    c1, c2 = st.columns(2)
    c1.metric("Accuracy (Data Uji 20%)", f"{eval_res['accuracy'] * 100:.2f}%")
    c2.metric("Macro F1-Score", f"{eval_res['macro_f1']:.4f}")

    st.dataframe(eval_res["metrics_df"], width="stretch", hide_index=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    sns.heatmap(
        eval_res["cm"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=eval_res["class_names"],
        yticklabels=eval_res["class_names"],
        ax=ax,
    )
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Status Aktual")
    ax.set_title(f"Confusion Matrix - {title}", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# === Muat artefak & dataset ===
try:
    artifacts = load_artifacts()
    df_train, df_test, feature_cols, defaults = load_dataset_splits()
except Exception as exc:
    st.error(
        f"Gagal memuat model atau dataset: {exc}. "
        "Pastikan `src/preprocess.py` dan `src/train_ann.py` sudah dijalankan terlebih dahulu."
    )
    st.stop()

st.title("🎓 Sistem Prediksi Risiko Akademik & Rekomendasi Pendampingan")
st.caption("Prototipe Hibrida: Artificial Neural Network (MLPClassifier) + Logika Fuzzy Mamdani")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Prediksi Individu", "Batch (CSV)", "Evaluasi", "Tentang Sistem"]
)

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDU
# ==============================================================================
with tab1:
    tampilkan_disclaimer()
    st.subheader("Prediksi Risiko Mahasiswa Secara Individu")

    mode_input = st.radio(
        "Pilih metode input data mahasiswa:",
        [
            "Pilihan A: Pilih Mahasiswa dari Data Uji (Autofill Semua Fitur)",
            "Pilihan B: Input Manual Fitur Utama (Fitur Lain Diisi Median/Modus)",
        ],
        horizontal=True,
    )

    student_input = None
    actual_label = None

    if mode_input.startswith("Pilihan A"):
        # Buat label deskriptif untuk dropdown mahasiswa data uji
        test_indices = list(df_test.index)
        idx_labels = {
            idx: (
                f"Mahasiswa #{idx} | Nilai S1: {df_test.loc[idx, 'Curricular units 1st sem (grade)']:.1f}, "
                f"S2: {df_test.loc[idx, 'Curricular units 2nd sem (grade)']:.1f} | "
                f"Lulus: {int(df_test.loc[idx, 'Curricular units 1st sem (approved)'] + df_test.loc[idx, 'Curricular units 2nd sem (approved)'])}/"
                f"{int(df_test.loc[idx, 'Curricular units 1st sem (enrolled)'] + df_test.loc[idx, 'Curricular units 2nd sem (enrolled)'])}"
            )
            for idx in test_indices
        }
        selected_idx = st.selectbox(
            "Pilih sampel mahasiswa dari data uji (20% dataset, belum pernah dipakai melatih model):",
            options=test_indices,
            format_func=lambda idx: idx_labels[idx],
        )
        row_selected = df_test.loc[selected_idx].copy()
        actual_label = str(row_selected[TARGET_COL])
        student_input = row_selected.drop(labels=[TARGET_COL]).to_dict()

        with st.expander("Lihat ringkasan fitur mahasiswa terpilih (36 fitur)"):
            st.dataframe(
                pd.DataFrame([student_input]).T.rename(columns={0: "Nilai Fitur"}),
                width="stretch",
            )

    else:
        st.info(
            "Masukkan fitur akademik & finansial utama di bawah ini. "
            "Fitur demografis/lainnya otomatis diisi menggunakan median/modus data latih."
        )
        with st.form("form_manual_mahasiswa"):
            col_a, col_b = st.columns(2)
            with col_a:
                grade_s1 = st.number_input(
                    "Nilai rata-rata semester 1 (skala 0 - 20)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(round(defaults["Curricular units 1st sem (grade)"], 2)),
                    step=0.5,
                )
                enrolled_s1 = st.number_input(
                    "Jumlah mata kuliah diambil semester 1",
                    min_value=0,
                    max_value=26,
                    value=int(defaults["Curricular units 1st sem (enrolled)"]),
                    step=1,
                )
                approved_s1 = st.number_input(
                    "Jumlah mata kuliah lulus semester 1",
                    min_value=0,
                    max_value=26,
                    value=int(defaults["Curricular units 1st sem (approved)"]),
                    step=1,
                )
                tuition_ok = st.selectbox(
                    "Status pembayaran kuliah terkini (Tuition fees up to date)",
                    options=[1, 0],
                    index=0 if defaults["Tuition fees up to date"] == 1 else 1,
                    format_func=lambda v: "Ya (Lunas/Tepat Waktu = 1)" if v == 1 else "Tidak (Menunggak = 0)",
                )
                scholarship = st.selectbox(
                    "Penerima beasiswa (Scholarship holder)",
                    options=[0, 1],
                    index=0 if defaults["Scholarship holder"] == 0 else 1,
                    format_func=lambda v: "Ya (1)" if v == 1 else "Tidak (0)",
                )

            with col_b:
                grade_s2 = st.number_input(
                    "Nilai rata-rata semester 2 (skala 0 - 20)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(round(defaults["Curricular units 2nd sem (grade)"], 2)),
                    step=0.5,
                )
                enrolled_s2 = st.number_input(
                    "Jumlah mata kuliah diambil semester 2",
                    min_value=0,
                    max_value=23,
                    value=int(defaults["Curricular units 2nd sem (enrolled)"]),
                    step=1,
                )
                approved_s2 = st.number_input(
                    "Jumlah mata kuliah lulus semester 2",
                    min_value=0,
                    max_value=20,
                    value=int(defaults["Curricular units 2nd sem (approved)"]),
                    step=1,
                )
                debtor = st.selectbox(
                    "Memiliki tunggakan (Debtor)",
                    options=[0, 1],
                    index=0 if defaults["Debtor"] == 0 else 1,
                    format_func=lambda v: "Ya (1)" if v == 1 else "Tidak (0)",
                )
                age = st.number_input(
                    "Usia saat mendaftar (Age at enrollment)",
                    min_value=17,
                    max_value=70,
                    value=int(defaults["Age at enrollment"]),
                    step=1,
                )

            submitted = st.form_submit_button("Prediksi Risiko & Rekomendasi", type="primary")

        if submitted:
            # Validasi input agar jumlah mata kuliah lulus tidak melebihi yang diambil
            if approved_s1 > enrolled_s1 or approved_s2 > enrolled_s2:
                st.error(
                    "Input tidak valid: jumlah mata kuliah lulus tidak boleh melebihi "
                    "jumlah mata kuliah yang diambil pada semester yang sama."
                )
                student_input = None
            else:
                student_input = dict(defaults)
                student_input.update(
                    {
                        "Curricular units 1st sem (grade)": float(grade_s1),
                        "Curricular units 1st sem (enrolled)": int(enrolled_s1),
                        "Curricular units 1st sem (approved)": int(approved_s1),
                        "Curricular units 2nd sem (grade)": float(grade_s2),
                        "Curricular units 2nd sem (enrolled)": int(enrolled_s2),
                        "Curricular units 2nd sem (approved)": int(approved_s2),
                        "Tuition fees up to date": int(tuition_ok),
                        "Scholarship holder": int(scholarship),
                        "Debtor": int(debtor),
                        "Age at enrollment": int(age),
                    }
                )

    if student_input is not None:
        try:
            hasil = predict_student_risk(
                student_input,
                model=artifacts["baseline_model"],
                preprocessor=artifacts["preprocessor"],
                label_encoder=artifacts["label_encoder"],
                fuzzy_objs=artifacts["fuzzy_objs"],
            )

            st.divider()
            render_risk_card(
                level_risiko=hasil["level_risiko"],
                rekomendasi=hasil["rekomendasi"],
                skor_urgensi=hasil["skor_urgensi"],
                skor_risiko=hasil["skor_risiko"],
            )

            col_left, col_right = st.columns([1.15, 1])
            with col_left:
                render_probability_chart(hasil["probabilitas_kelas"])

            with col_right:
                st.markdown("**Ringkasan Prediksi & Indikator Fuzzy**")
                m1, m2 = st.columns(2)
                m1.metric("Prediksi Kelas ANN", hasil["prediksi_kelas_ann"])
                if actual_label is not None:
                    m2.metric("Status Aktual (Data Uji)", actual_label)
                else:
                    m2.metric("Skor Risiko (Dropout)", f"{hasil['skor_risiko']:.4f}")

                m3, m4 = st.columns(2)
                m3.metric("Nilai Rata-rata Sem 1-2", f"{hasil['nilai_akademik']:.2f} / 20")
                m4.metric("Rasio Lulus Sem 1-2", f"{hasil['rasio_kelulusan']:.1%}")

            st.markdown("**Rule Fuzzy yang Aktif (Penjelasan Keputusan):**")
            rules_df = pd.DataFrame(
                [
                    {
                        "Rule": r["id_rule"],
                        "Kondisi": r["kondisi"],
                        "Output Urgensi": r["output"],
                        "Derajat Aktif": r["derajat_aktif"],
                        "Penjelasan Singkat": r["alasan"],
                    }
                    for r in hasil["rule_aktif"]
                ]
            )
            st.dataframe(rules_df, width="stretch", hide_index=True)

        except Exception as exc:
            st.error(f"Terjadi kesalahan saat memproses prediksi mahasiswa: {exc}")

# ==============================================================================
# TAB 2: BATCH (CSV)
# ==============================================================================
with tab2:
    tampilkan_disclaimer()
    st.subheader("Prediksi Batch dari File CSV")
    st.write(
        "Unggah file CSV berisi data mahasiswa (harus memiliki 36 kolom fitur yang sama dengan "
        "`data/student_success.csv`; kolom `Target` opsional)."
    )

    # Tombol unduh contoh CSV 10 baris dari data uji untuk memudahkan pengujian
    sample_csv = df_test.drop(columns=[TARGET_COL]).head(10).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Contoh Format CSV (10 Mahasiswa Data Uji)",
        data=sample_csv,
        file_name="contoh_mahasiswa_batch.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Pilih file CSV mahasiswa", type=["csv"])
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"File tidak dapat dibaca sebagai CSV yang valid: {exc}")
            df_upload = None

        if df_upload is not None:
            if df_upload.empty:
                st.error("File CSV yang diunggah kosong (0 baris). Mohon unggah data mahasiswa.")
            else:
                missing_cols = [c for c in feature_cols if c not in df_upload.columns]
                if missing_cols:
                    st.error(
                        "Kolom fitur berikut tidak ditemukan di file CSV Anda: "
                        + ", ".join(missing_cols[:10])
                        + (" ..." if len(missing_cols) > 10 else "")
                    )
                else:
                    try:
                        # Pastikan tidak ada missing value pada fitur wajib
                        if df_upload[feature_cols].isna().any().any():
                            st.error(
                                "Terdapat nilai kosong (NaN) pada kolom fitur di CSV. "
                                "Mohon lengkapi data terlebih dahulu sebelum diunggah."
                            )
                        else:
                            batch_res = predict_batch_risk(
                                df_upload,
                                model=artifacts["baseline_model"],
                                preprocessor=artifacts["preprocessor"],
                                label_encoder=artifacts["label_encoder"],
                                fuzzy_objs=artifacts["fuzzy_objs"],
                            )
                            hasil_gabungan = pd.concat(
                                [df_upload.reset_index(drop=True), batch_res], axis=1
                            )

                            # Ringkasan distribusi level risiko
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Total Mahasiswa", len(batch_res))
                            c2.metric("Risiko Rendah", int((batch_res["Level_Risiko"] == "Rendah").sum()))
                            c3.metric("Risiko Sedang", int((batch_res["Level_Risiko"] == "Sedang").sum()))
                            c4.metric("Risiko Tinggi", int((batch_res["Level_Risiko"] == "Tinggi").sum()))

                            st.markdown("**Tabel Hasil Prediksi & Rekomendasi (Ringkas):**")
                            tampil_cols = [
                                "Prediksi_ANN",
                                "Prob_Dropout",
                                "Nilai_Rata2_Sem1_2",
                                "Rasio_Lulus_Sem1_2",
                                "Skor_Urgensi_Fuzzy",
                                "Level_Risiko",
                                "Rekomendasi",
                            ]
                            st.dataframe(batch_res[tampil_cols], width="stretch")

                            csv_out = hasil_gabungan.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                label="Download Hasil Prediksi Lengkap (CSV)",
                                data=csv_out,
                                file_name="hasil_prediksi_risiko.csv",
                                mime="text/csv",
                                type="primary",
                            )
                    except Exception as exc:
                        st.error(f"Gagal menjalankan prediksi batch: {exc}")

# ==============================================================================
# TAB 3: EVALUASI
# ==============================================================================
with tab3:
    tampilkan_disclaimer()
    st.subheader("Evaluasi Performa Model ANN pada Data Uji (20% Stratified Split)")

    col_base, col_imp = st.columns(2)
    with col_base:
        base_eval = compute_eval_metrics(
            artifacts["baseline_model"],
            artifacts["preprocessor"],
            artifacts["label_encoder"],
            df_test,
        )
        render_eval_block("Model Baseline (MLP 64, 32)", base_eval)

    with col_imp:
        if artifacts["improved_model"] is not None:
            imp_eval = compute_eval_metrics(
                artifacts["improved_model"],
                artifacts["preprocessor"],
                artifacts["label_encoder"],
                df_test,
            )
            render_eval_block("Model Improved (Tahap 5)", imp_eval)
        else:
            st.subheader("Model Improved (Tahap 5)")
            st.info(
                "Tempat ini disiapkan untuk hasil model **Improved** yang akan dilatih "
                "pada **Tahap 5** (`src/train_improved.py`). Setelah file "
                "`models/ann_improved.joblib` tersedia, metrik dan confusion matrix "
                "perbandingannya akan otomatis muncul di sini."
            )

# ==============================================================================
# TAB 4: TENTANG SISTEM
# ==============================================================================
with tab4:
    tampilkan_disclaimer()
    st.subheader("Tentang Sistem Hibrida ANN + Logika Fuzzy")
    st.markdown(
        """
        Sistem ini membantu dosen wali dan konselor akademik mendeteksi dini mahasiswa
        yang berisiko mengalami putus kuliah (*dropout*) sekaligus menyarankan bentuk
        pendampingan yang sesuai.

        **Alur Kerja Dua Tahap:**
        1. **Artificial Neural Network (`MLPClassifier`)**:
           Mempelajari 36 fitur profil, finansial, dan akademik mahasiswa (dengan *One-Hot Encoding*
           untuk 9 kolom kategori berkode angka dan *StandardScaler* yang di-*fit* hanya di data latih)
           untuk menghasilkan probabilitas kelas `Dropout`, `Enrolled`, dan `Graduate`.
        2. **Sistem Logika Fuzzy Mamdani (`scikit-fuzzy`)**:
           Mengambil **skor risiko ANN** (probabilitas `Dropout`), **rata-rata nilai semester 1–2**,
           dan **rasio mata kuliah lulus terhadap yang diambil** pada semester 1–2, lalu
           mengevaluasi **12 rule Mamdani** dengan defuzzifikasi *centroid* untuk menghasilkan
           **skor urgensi (0–100)**:
           - **< 40.0** → Risiko **Rendah** → *Pantau berkala*
           - **40.0 – 69.99** → Risiko **Sedang** → *Mentoring*
           - **≥ 70.0** → Risiko **Tinggi** → *Konseling akademik intensif*
        """
    )

    st.markdown("**Plot Membership Function (Input & Output Fuzzy):**")
    if MF_PLOT_PATH.exists():
        st.image(str(MF_PLOT_PATH), width="stretch")
    else:
        st.warning("Plot membership function belum ditemukan di `reports/fuzzy_membership_functions.png`.")

    st.markdown("**Tabel Variabel & Membership Functions:**")
    st.dataframe(pd.DataFrame(FUZZY_VARIABLES_TABLE), width="stretch", hide_index=True)

    st.markdown("**Tabel 12 Rule Fuzzy Mamdani:**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Rule": r["id"],
                    "Kondisi (IF)": r["kondisi"],
                    "Urgensi (THEN)": r["output"],
                    "Alasan": r["alasan"],
                }
                for r in FUZZY_RULES_SPEC
            ]
        ),
        width="stretch",
        hide_index=True,
    )
