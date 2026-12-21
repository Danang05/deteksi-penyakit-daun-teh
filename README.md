# 🍃 Deteksi Penyakit Daun Teh dengan Ensemble Deep Learning

Aplikasi Streamlit untuk mengklasifikasikan foto daun teh ke 6 kelas (algal spot, brown blight, gray blight,
healthy, helopeltis, red spot) memakai ResNet50 + DenseNet121 + EfficientNetB0 yang digabung dengan
Soft Voting, Hard Voting, dan Stacking. Model terbaik (Stacking, Skenario 2): akurasi 99,74% pada 1.174 citra uji
Tea_Leaf_Disease.

Final Project Pembelajaran Mesin, Informatika UMM. Tim: Muh. Yapil Islami dan Eka Danang P.H.
Dosen pengampu: Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM., SMIEEE.

## Isi repository
```
app.py              antarmuka Streamlit
tea_ensemble.py     inti inferensi (praproses, 3 model, 3 ensemble)
requirements.txt    dependensi (torch versi CPU)
models/             bobot model, stacking_meta.npz, labels.json   (dari deploy_files.zip)
samples/            contoh citra data uji                         (dari deploy_files.zip)
export/             notebook Colab untuk membuat deploy_files.zip
```

## Menjalankan di komputer sendiri
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Push repository ini ke GitHub (publik), termasuk folder `models/` dan `samples/`.
2. Buka https://share.streamlit.io, pilih **Create app**, isi repository, branch `main`, main file `app.py`.
3. Di **Advanced settings** pilih Python 3.12 (atau 3.11), lalu **Deploy**. Build pertama beberapa menit.

## Catatan
- Model dilatih dari foto satu daun berlatar polos (Tea_Leaf_Disease); foto lapangan berlatar kompleks belum diuji.
- Hasil aplikasi bukan diagnosis pasti.
- Kode yang sama tersedia sebagai capsule reproduktif di Codeocean (isi `CODEOCEAN_URL` di `app.py` bila ingin ditampilkan).
