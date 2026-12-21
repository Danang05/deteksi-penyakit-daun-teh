# Folder models/

Folder ini diisi oleh notebook `export/Export_Model_Deploy.ipynb` (jalankan di Google Colab).
Setelah `deploy_files.zip` diekstrak ke root repository, isinya:

- `ResNet50.pt`, `DenseNet121.pt`, `EfficientNetB0.pt` : bobot terbaik Skenario 2 (disimpan fp16 agar < 100 MB per berkas)
- `stacking_meta.npz` : koefisien meta-learner Logistic Regression (Stacking)
- `labels.json` : nama kelas dan metrik uji hasil verifikasi

Jika folder ini kosong, aplikasi menampilkan pesan bahwa model belum ditemukan.
