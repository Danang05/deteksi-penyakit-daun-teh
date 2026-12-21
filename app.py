"""Deteksi Penyakit Daun Teh dengan Ensemble Deep Learning (Streamlit).

ResNet50 + DenseNet121 + EfficientNetB0 -> Soft Voting, Hard Voting, Stacking.
Model terlatih: dataset Tea_Leaf_Disease (6 kelas), Skenario 2 (augmentasi), seed 42.
"""
import hashlib
import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import tea_ensemble as te

# ---- isi setelah link tersedia (kosongkan jika belum ada) ------------------------------
CODEOCEAN_URL = ""
YOUTUBE_URL = ""
GITHUB_URL = ""

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "samples"

LABEL_NAMES = {
    "algal_spot": "Algal Spot (bercak alga)",
    "brown_blight": "Brown Blight (hawar coklat)",
    "gray_blight": "Gray Blight (hawar abu-abu)",
    "healthy": "Healthy (daun sehat)",
    "helopeltis": "Helopeltis (serangan hama)",
    "red_spot": "Red Spot (bercak merah)",
}
LABEL_DESC = {
    "algal_spot": "Bercak kuning cerah hingga oranye pada daun yang disebabkan oleh alga parasit.",
    "brown_blight": "Bercak coklat berbentuk bulat atau tidak beraturan akibat infeksi jamur.",
    "gray_blight": "Bercak abu-abu dengan bentuk khas pada permukaan daun.",
    "healthy": "Daun tidak menunjukkan gejala penyakit seperti kelas penyakit lainnya.",
    "helopeltis": "Kerusakan pada daun akibat serangan hama Helopeltis (serangga penghisap).",
    "red_spot": "Bercak kemerahan pada permukaan daun.",
}

# Hasil penelitian (data uji Tea_Leaf_Disease, 1.174 citra, satu kali pelatihan, seed 42).
METHODS = te.ALL_METHODS
RESULT_ACC = {
    "S1 Original": [98.04, 98.72, 99.40, 99.23, 98.98, 99.40],
    "S2 Augmentasi": [98.13, 99.57, 99.57, 99.57, 99.57, 99.74],
    "S3 Preprocessing + Augmentasi": [98.04, 99.49, 99.74, 99.57, 99.57, 99.66],
}
RESULT_F1 = {
    "S1 Original": [98.01, 98.71, 99.40, 99.24, 98.98, 99.41],
    "S2 Augmentasi": [98.10, 99.57, 99.57, 99.57, 99.58, 99.74],
    "S3 Preprocessing + Augmentasi": [98.04, 99.48, 99.74, 99.56, 99.56, 99.65],
}

st.set_page_config(page_title="Deteksi Penyakit Daun Teh", page_icon="🍃", layout="wide")


# ---------------------------------------------------------------------------------------
# Pemuatan model dan inferensi (di-cache supaya tidak diulang tiap interaksi)
# ---------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat 3 model (ResNet50, DenseNet121, EfficientNetB0)...")
def load_ensemble():
    return te.TeaEnsemble(MODELS_DIR)


@st.cache_data(show_spinner=False, max_entries=64)
def run_inference(image_bytes: bytes):
    ens = load_ensemble()
    img = te.load_image(io.BytesIO(image_bytes))
    return ens.predict(img)


def pretty(label: str) -> str:
    return LABEL_NAMES.get(label, label)


def list_samples():
    """Daftar contoh gambar: {kelas: [path, ...]}"""
    out = {}
    if SAMPLES_DIR.exists():
        for d in sorted(p for p in SAMPLES_DIR.iterdir() if p.is_dir()):
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if files:
                out[d.name] = files
    return out


# ---------------------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------------------
st.title("🍃 Deteksi Penyakit Daun Teh")
st.caption("Ensemble Deep Learning: ResNet50 + DenseNet121 + EfficientNetB0 "
           "dengan Soft Voting, Hard Voting, dan Stacking")

if not te.models_ready(MODELS_DIR):
    st.error("File model belum ditemukan di folder `models/`.")
    st.markdown(
        "Jalankan notebook **Export_Model_Deploy.ipynb** di Google Colab, lalu ekstrak "
        "`deploy_files.zip` ke root repository ini sehingga ada `models/labels.json`, "
        "`models/stacking_meta.npz`, dan tiga berkas bobot `models/*.pt`.")
    st.stop()

ens = load_ensemble()
info = ens.info

with st.sidebar:
    st.header("Tentang model")
    st.markdown(
        f"- **Dataset latih:** Tea_Leaf_Disease ({len(ens.classes)} kelas)\n"
        f"- **Skenario:** {info.get('scenario_name', 'Skenario 2 (augmentasi)')}\n"
        "- **Base model:** ResNet50, DenseNet121, EfficientNetB0 (transfer learning ImageNet)\n"
        "- **Ensemble:** Soft Voting, Hard Voting, Stacking (Logistic Regression)\n"
        "- **Input:** citra RGB diubah ke 224×224 dan dinormalisasi ImageNet")
    acc = info.get("test_accuracy", {}).get("Stacking")
    if acc is not None:
        st.metric("Akurasi Stacking pada data uji", f"{acc:.2f}%".replace(".", ","))
    st.divider()
    if CODEOCEAN_URL:
        st.link_button("Kode di Codeocean", CODEOCEAN_URL, width="stretch")
    if GITHUB_URL:
        st.link_button("Repository GitHub", GITHUB_URL, width="stretch")
    if YOUTUBE_URL:
        st.link_button("Video demo (YouTube)", YOUTUBE_URL, width="stretch")
    st.caption("Alat bantu penelitian. Hasil bukan diagnosis pasti; untuk penanganan di kebun, "
               "konsultasikan dengan penyuluh atau ahli pertanian.")

tab_cls, tab_res, tab_about = st.tabs(["🔍 Klasifikasi", "📊 Hasil Penelitian", "ℹ️ Tentang"])

# ----------------------------------- Tab 1: Klasifikasi ----------------------------------
with tab_cls:
    samples = list_samples()
    modes = ["Unggah gambar"] + (["Contoh dari data uji"] if samples else []) + ["Kamera"]
    mode = st.radio("Sumber gambar", modes, horizontal=True)

    image_bytes, true_label, source_name = None, None, None
    if mode == "Unggah gambar":
        up = st.file_uploader("Pilih foto daun teh (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
        if up is not None:
            image_bytes, source_name = up.getvalue(), up.name
    elif mode == "Contoh dari data uji":
        c1, c2 = st.columns(2)
        cls = c1.selectbox("Kelas contoh", list(samples), format_func=pretty)
        files = samples[cls]
        idx = c2.slider("Nomor contoh", 1, len(files), 1)
        path = files[idx - 1]
        image_bytes, true_label, source_name = path.read_bytes(), cls, path.name
    else:
        cam = st.camera_input("Ambil foto daun teh")
        if cam is not None:
            image_bytes, source_name = cam.getvalue(), "kamera"

    if image_bytes is None:
        st.info("Unggah foto daun teh, pilih contoh data uji, atau ambil foto dengan kamera "
                "untuk memulai klasifikasi.")
    else:
        try:
            result = run_inference(image_bytes)
        except Exception as e:  # file rusak / bukan gambar
            st.error(f"Gambar tidak dapat diproses: {e}")
            st.stop()

        final = result["Stacking"]
        col_img, col_out = st.columns([1, 1.4], gap="large")
        with col_img:
            st.image(Image.open(io.BytesIO(image_bytes)), caption=source_name, width="stretch")
        with col_out:
            label_txt = pretty(final["label"])
            if final["label"] == "healthy":
                st.success(f"Prediksi: **{label_txt}**")
            else:
                st.warning(f"Prediksi: **{label_txt}**")
            m1, m2 = st.columns(2)
            m1.metric("Keyakinan (Stacking)", f"{final['score']:.1%}")
            agree = sum(r["pred"] == final["pred"] for r in result.values())
            m2.metric("Kesepakatan metode", f"{agree} dari {len(result)}")
            st.write(LABEL_DESC.get(final["label"], ""))
            if true_label is not None:
                if true_label == final["label"]:
                    st.success(f"Label sebenarnya: {pretty(true_label)} ✅ prediksi benar")
                else:
                    st.error(f"Label sebenarnya: {pretty(true_label)} ❌ prediksi salah")
            if final["score"] < 0.60:
                st.info("Keyakinan rendah. Model dilatih dengan foto satu daun berlatar polos; "
                        "coba foto yang lebih dekat, terang, dan tidak buram.")

        st.subheader("Prediksi setiap metode")
        rows = []
        for method in METHODS:
            r = result[method]
            ket = "proporsi suara" if method == "Hard Voting" else "probabilitas"
            rows.append({"Metode": method, "Jenis": "Ensemble" if method in te.ENSEMBLES else "Base model",
                         "Prediksi": pretty(r["label"]), "Keyakinan": r["score"], "Dasar": ket})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Keyakinan": st.column_config.ProgressColumn(
                         "Keyakinan", min_value=0.0, max_value=1.0, format="percent")})

        st.subheader("Probabilitas per kelas (Stacking)")
        prob_df = pd.DataFrame({"Kelas": [pretty(c) for c in ens.classes], "Probabilitas": final["proba"]})
        chart = (alt.Chart(prob_df).mark_bar()
                 .encode(x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                         y=alt.Y("Kelas:N", sort="-x", title=None),
                         tooltip=["Kelas", alt.Tooltip("Probabilitas:Q", format=".2%")]))
        st.altair_chart(chart, width="stretch")

        with st.expander("Probabilitas semua metode"):
            tbl = pd.DataFrame({m: result[m]["proba"] for m in METHODS}, index=[pretty(c) for c in ens.classes])
            st.dataframe(tbl.style.format("{:.2%}"), width="stretch")
            st.caption("Untuk Hard Voting, nilai adalah proporsi suara dari tiga base model.")

# ----------------------------------- Tab 2: Hasil Penelitian -----------------------------
with tab_res:
    st.subheader("Hasil pengujian pada Tea_Leaf_Disease")
    st.write("Data uji 1.174 citra (split 80:20, stratified), satu kali pelatihan dengan seed 42. "
             "Model pada aplikasi ini adalah **Skenario 2**.")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Akurasi", "99,74%")
    c2.metric("Presisi (macro)", "99,74%")
    c3.metric("Recall (macro)", "99,75%")
    c4.metric("F1 (macro)", "99,74%")
    c5.metric("AUC (OvR macro)", "100,00%")
    st.caption("Model terbaik: Stacking pada Skenario 2.")

    metric_name = st.radio("Metrik", ["Akurasi (%)", "F1 macro (%)"], horizontal=True)
    src = RESULT_ACC if metric_name.startswith("Akurasi") else RESULT_F1
    df = pd.DataFrame(src, index=METHODS)
    st.dataframe(df.style.format("{:.2f}").highlight_max(axis=0, color="#cdeccf"), width="stretch")
    long = df.reset_index(names="Metode").melt("Metode", var_name="Skenario", value_name="Nilai")
    ch = (alt.Chart(long).mark_bar()
          .encode(x=alt.X("Metode:N", sort=METHODS, title=None),
                  y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[97.5, 100]), title=metric_name),
                  xOffset="Skenario:N", color="Skenario:N",
                  tooltip=["Metode", "Skenario", alt.Tooltip("Nilai:Q", format=".2f")]))
    st.altair_chart(ch, width="stretch")
    st.info("Catatan: selisih antarmetode hanya 1 sampai 5 citra uji dan selang kepercayaan saling "
            "tumpang tindih, sehingga belum dapat disimpulkan signifikan secara statistik. "
            "Dataset teaLeafBD belum dapat dievaluasi karena data yang terbaca tidak lengkap.")

# ----------------------------------- Tab 3: Tentang --------------------------------------
with tab_about:
    st.subheader("Alur sistem")
    st.markdown(
        "1. **Citra masuk**: foto daun teh diubah ke RGB, 256×256, lalu 224×224 dan dinormalisasi (mean/std ImageNet).\n"
        "2. **Tiga base model** (ResNet50, DenseNet121, EfficientNetB0) menghasilkan probabilitas tiap kelas.\n"
        "3. **Ensemble** menggabungkan keluaran: Soft Voting (rata-rata probabilitas), Hard Voting "
        "(suara terbanyak, seri diputus dengan rata-rata probabilitas), dan Stacking "
        "(Logistic Regression yang dilatih pada probabilitas data validasi).\n"
        "4. **Prediksi akhir** pada aplikasi memakai Stacking, model dengan hasil terbaik.")
    st.subheader("Konfigurasi pelatihan")
    st.markdown("Adam (lr 0,001, weight decay 1e-4), StepLR (×0,1 tiap 10 epoch), batch 32, 30 epoch, "
                "CrossEntropyLoss, mixed precision, seed 42. Augmentasi (hanya data latih): flip horizontal "
                "dan vertikal p=0,5, rotasi 0–360°, random crop 224 dari 256, brightness ±20%.")
    st.subheader("Keterbatasan")
    st.markdown("- Dilatih dari satu sumber data (Tea_Leaf_Disease) berlatar polos; foto lapangan dengan latar "
                "kompleks belum diuji.\n- Hanya satu kali pelatihan (seed 42).\n"
                "- Bukan alat diagnosis; gunakan sebagai pendukung keputusan.")
    st.subheader("Tim")
    st.markdown("Muh. Yapil Islami (202310370311471) dan Eka Danang P.H. (202310370311476)  \n"
                "Program Studi Informatika, Universitas Muhammadiyah Malang  \n"
                "Dosen pengampu: Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM., SMIEEE")
