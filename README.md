<div align="center">

# 🌿 AgroPest AI

### Klasifikasi Organisme Pertanian Berdasarkan Citra Digital Menggunakan MobileNetV2 dan ResNet50 Berbasis Web

**Kenali organisme. Pahami lingkungan pertanian.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.15.1-D00000?style=flat-square&logo=keras)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-5%2C488%20citra-3A6346?style=flat-square)
![Classes](https://img.shields.io/badge/Classes-12-65835F?style=flat-square)
![Accuracy](https://img.shields.io/badge/Best%20test%20accuracy-89.62%25-3A6346?style=flat-square)

**Proyek Ujian Akhir Praktikum Pembelajaran Mesin**  
Laboratorium Informatika · Universitas Muhammadiyah Malang

[Dataset Kaggle](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset) · [Hasil training](https://drive.google.com/drive/folders/1awJtxS7YzVLXk-Fbw4O5qcnnPSSzVjQW) · [Cara menjalankan](#instalasi)

</div>

---

## Daftar Isi

- [Gambaran proyek](#gambaran-proyek)
- [Dataset dan EDA](#dataset-dan-eda)
- [Preprocessing dan augmentasi](#preprocessing-dan-augmentasi)
- [Arsitektur dan training model](#arsitektur-dan-training-model)
- [Hasil evaluasi](#hasil-evaluasi)
- [Performa tiap kelas](#performa-tiap-kelas)
- [Analisis kesalahan](#analisis-kesalahan)
- [Fitur AgroPest AI](#fitur-agropest-ai)
- [Alur inferensi](#alur-inferensi)
- [Struktur proyek](#struktur-proyek)
- [Instalasi](#instalasi)
- [Pengujian dan penggunaan](#pengujian-dan-penggunaan)
- [Deployment dan live demo](#deployment-dan-live-demo)
- [Teknologi](#teknologi)
- [Pengembangan berikutnya](#pengembangan-berikutnya)
- [Referensi dan kredit](#referensi-dan-kredit)

---

## Gambaran proyek

AgroPest AI merupakan aplikasi web berbasis deep learning yang membantu mengenali kelompok organisme di lingkungan pertanian melalui foto. Pengguna dapat mengunggah gambar atau mengambil foto dengan kamera untuk mendapatkan kelas prediksi, confidence, serta hasil pemeriksaan model.

Penelitian membandingkan dua arsitektur CNN pretrained, yaitu **MobileNetV2** dan **ResNet50**, melalui transfer learning dan fine-tuning pada dataset yang sama. Aplikasi juga menyediakan eksplorasi dataset, visualisasi performa, pengujian gambar eksternal, dan riwayat identifikasi.

### Identitas akademik

| Keterangan | Informasi |
|---|---|
| Nama | **Nina Lathu Hanifa** |
| NIM | **202510370110248** |
| Mata kuliah | Pembelajaran Mesin |
| Institusi | Universitas Muhammadiyah Malang |
| Jenis proyek | Ujian Akhir Praktikum (UAP) |
| Tema | Agriculture / Pertanian |
| Jenis data | Citra digital (image classification) |

### Tujuan pengembangan

- Mengidentifikasi kelompok organisme pertanian melalui citra.
- Membandingkan performa, ukuran, dan waktu training kedua arsitektur.
- Menerapkan preprocessing, augmentasi, transfer learning, fine-tuning, dan evaluasi model.
- Mengembangkan web interaktif serta penyaringan prediksi meragukan dengan status **Unknown**.

> AgroPest AI adalah prototipe akademik, bukan alat diagnosis spesies atau penentu pengendalian hama. Sebagian organisme dalam dataset merupakan penyerbuk, pengurai, atau predator alami dan tidak otomatis termasuk hama.

---

## Dataset dan EDA

Dataset: **[Agricultural Pests Image Dataset](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset)**, dipublikasikan oleh pengguna Kaggle `vencerlanz09`.

Angka pada dokumentasi ini berasal dari run **`20261222_134615_878145`** yang disimpan di Google Drive.

| Atribut | Nilai aktual |
|---|---:|
| File citra kandidat | 5.494 |
| Citra rusak | 0 |
| Duplikat/konflik yang dikeluarkan | 6 |
| Citra unik yang valid | **5.488** |
| Jumlah kelas target | **12** |
| Citra asli training | 4.390 |
| Citra validation | 549 |
| Citra testing | 549 |
| Tambahan citra kuota minimum | 0 |
| Dimensi masukan model | 224 × 224 × 3 (RGB) |

Dataset memenuhi ketentuan UAP citra minimal **5.000 data dan 3 kelas**, tanpa menambah citra untuk memenuhi kuota minimum.

### Distribusi kelas dan pembagian data

| Label asli | Nama Indonesia | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|
| `ants` | Semut | 399 | 50 | 50 | 499 |
| `bees` | Lebah | 400 | 50 | 50 | 500 |
| `beetle` | Kumbang | 332 | 42 | 41 | 415 |
| `catterpillar` | Ulat | 347 | 44 | 43 | 434 |
| `earthworms` | Cacing tanah | 258 | 32 | 33 | 323 |
| `earwig` | Cocopet | 372 | 46 | 47 | 465 |
| `grasshopper` | Belalang | 388 | 48 | 49 | 485 |
| `moth` | Ngengat | 398 | 50 | 49 | 497 |
| `slug` | Siput tanpa cangkang | 313 | 39 | 39 | 391 |
| `snail` | Siput | 400 | 50 | 50 | 500 |
| `wasp` | Tawon | 397 | 50 | 50 | 497 |
| `weevil` | Kumbang moncong | 386 | 48 | 48 | 482 |
| **Total** | **12 kelas** | **4.390** | **549** | **549** | **5.488** |

Ejaan `catterpillar` dipertahankan agar sesuai dengan label model pada `class_names.json`.

### Stratified split 80/10/10

```text
Training    4.390  (~80%)  ████████████████████████████████
Validation    549  (~10%)  ████
Testing       549  (~10%)  ████
```

Pembagian stratified menjaga proporsi kelas pada masing-masing subset. Pembulatan jumlah citra per subset menyebabkan rasio aktual sangat sedikit berbeda dari target.

<div align="center">
  <img src="results/class_distribution.png" alt="Distribusi kelas citra AgroPest" width="85%">
  <p><em>Distribusi 12 kelas setelah pembersihan.</em></p>
  <img src="results/split_distribution.png" alt="Distribusi data training validation testing" width="85%">
</div>

### Contoh citra dan karakteristik dataset

EDA mencakup frekuensi kelas, contoh gambar, serta dimensi citra. Jumlah gambar setiap kelas tidak sama; training menggunakan balanced class weight yang dihitung dari subset training.

<div align="center">
  <img src="results/sample_images.png" alt="Contoh citra organisme" width="85%">
  <img src="results/image_dimensions.png" alt="Distribusi dimensi citra" width="75%">
</div>

---

## Preprocessing dan augmentasi

```mermaid
flowchart TD
    A[Dataset Kaggle] --> B[Validasi file dan konversi RGB]
    B --> C[Hash piksel dan penghapusan duplikat]
    C --> D[EDA dan pemetaan 12 kelas]
    D --> E[Stratified split 80/10/10]
    E --> F[Training]
    E --> G[Validation]
    E --> H[Testing]
    F --> I[Augmentasi training]
    I --> J[Preprocessing khusus model]
    G --> J
    H --> J
    J --> K[MobileNetV2 dan ResNet50]
```

| Proses | Konfigurasi |
|---|---|
| Koreksi orientasi | EXIF transpose |
| Format dan resize | RGB, 224 × 224, bilinear |
| Tipe/rentang piksel input | `float32`, 0–255 |
| MobileNetV2 | Rescale ke −1 hingga 1 |
| ResNet50 | RGB → BGR dan pengurangan mean ImageNet |
| Random seed | 42 |
| Ketidakseimbangan kelas | Balanced class weight dari training |

### Augmentasi training

| Teknik | Parameter |
|---|---|
| Horizontal flip | Acak |
| Rotasi | Faktor 0,08 |
| Zoom | Faktor 0,10 |
| Kontras | Faktor 0,12 |

Augmentasi acak hanya aktif saat model belajar, bukan pada data validation, testing atau inferensi. Tidak ada citra yang ditambahkan untuk memenuhi kuota minimum, tetapi augmentasi on-the-fly tetap digunakan saat training.

<div align="center">
  <img src="results/augmentation_examples.png" alt="Contoh augmentasi training" width="85%">
</div>

---

## Arsitektur dan training model

Kedua model memakai bobot awal ImageNet (`include_top=False`), kemudian kepala klasifikasi disesuaikan menjadi 12 kelas.

### MobileNetV2

MobileNetV2 memakai depthwise separable convolution dan inverted residual block untuk efisiensi komputasi.

```text
Input RGB 224 × 224 × 3
          ↓
Training augmentation
          ↓
Rescaling (−1 sampai 1)
          ↓
MobileNetV2 pretrained (ImageNet)
          ↓
Global Average Pooling
          ↓
Dropout (0.30)
          ↓
Dense (12, Softmax)
```

- Transfer learning: backbone dibekukan, kepala klasifikasi dilatih.
- Fine-tuning: jendela 40 layer terakhir dibuka, kecuali BatchNormalization.
- Total parameter: **2.273.356**.
- Ukuran model: **9,70 MB**.

### ResNet50

ResNet50 memakai residual connection untuk mempelajari representasi citra yang lebih dalam.

```text
Input RGB 224 × 224 × 3
          ↓
Training augmentation
          ↓
RGB → BGR dan mean subtraction ImageNet
          ↓
ResNet50 pretrained (ImageNet)
          ↓
Global Average Pooling
          ↓
Dropout (0.30)
          ↓
Dense (12, Softmax)
```

- Transfer learning: backbone dibekukan, kepala klasifikasi dilatih.
- Fine-tuning: jendela 50 layer terakhir dibuka, kecuali BatchNormalization.
- Total parameter: **23.612.300**.
- Ukuran model: **95,13 MB**.

### Konfigurasi training

| Pengaturan | Nilai |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Batch size | 32 |
| Maksimum epoch transfer learning | 15 |
| Maksimum epoch fine-tuning | 12 |
| Learning rate awal transfer learning | 0,001 |
| Learning rate awal fine-tuning | 0,00001 |
| EarlyStopping | Validation loss, patience 4 |
| ReduceLROnPlateau | Patience 2, factor 0,3 |
| ModelCheckpoint | Validation loss terendah |
| Class weighting | Balanced, dihitung dari training |
| Dropout | 0,30 |

Backbone dipanggil dengan `training=False` agar BatchNormalization tetap menggunakan statistik inference; layer trainable tetap diperbarui melalui gradien. Checkpoint terbaik dipilih berdasarkan validation loss, bukan test set. Training dilakukan di Google Colab, dengan model `.keras` serta laporan tersimpan di Google Drive.

---

## Hasil evaluasi

### Perbandingan metrik testing

Kedua model diuji dengan **549 citra testing yang sama**, terpisah dari training dan proses pemilihan checkpoint.

| Metrik | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Accuracy testing | 88.52% | **89.62%** |
| Precision macro | 87.75% | **89.33%** |
| Recall macro | 87.86% | **88.68%** |
| F1-score macro | 87.70% | **88.66%** |
| Balanced accuracy | 87.86% | **88.68%** |
| F1-score weighted | 88.43% | **89.36%** |
| Accuracy validation | 86.70% | **88.71%** |
| Validation loss | 0.4258 | **0.3564** |
| Testing loss | 0.3673 | **0.3286** |

Balanced accuracy setara dengan macro recall karena keduanya merata-ratakan recall per kelas. Loss yang lebih rendah menunjukkan hasil yang lebih baik menurut fungsi loss. Semua nilai bersumber dari `results/model_comparison.csv` dan classification report aktual.

<div align="center">
  <img src="results/model_comparison.png" alt="Grafik perbandingan accuracy precision recall F1" width="85%">
</div>

### Efisiensi dan fine-tuning

| Atribut | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Total parameter | 2.273.356 | 23.612.300 |
| Ukuran file model | **9,70 MB** | 95,13 MB |
| Waktu training | **325,38 detik** | 505,69 detik |
| Epoch transfer learning aktual | 14 | 15 |
| Epoch fine-tuning aktual | 11 | 5 |
| Validation loss terbaik transfer | 0,4534 | 0,3827 |
| Validation loss terbaik fine-tuning | 0,4258 | 0,3564 |
| Checkpoint terpilih | Fine-tuning | Fine-tuning |
| Prediksi benar | 486 / 549 | **492 / 549** |
| Prediksi salah | 63 | **57** |

### Analisis perbandingan

- **ResNet50** menjadi model rekomendasi berdasarkan validation loss paling rendah (0,3564). Test accuracy mencapai 89,62% dan macro F1-score 88,66%.
- Accuracy ResNet50 lebih tinggi **1,09 poin persentase** dari MobileNetV2, atau enam gambar benar tambahan pada testing. Selisih ini merupakan hasil satu split, bukan bukti signifikansi statistik.
- **MobileNetV2** menggunakan file model sekitar sepersepuluh ukuran ResNet50 dan waktu training lebih singkat, sehingga lebih menarik untuk perangkat dengan sumber daya terbatas.
- Kedua model memperoleh validation loss lebih rendah setelah fine-tuning dibandingkan tahap transfer learning.

Waktu training bergantung pada runtime Colab, perangkat, dan jumlah epoch. Waktu tersebut bukan pengukuran latensi inferensi pada semua perangkat.

<details>
<summary><strong>Grafik training MobileNetV2</strong></summary>

![Training history MobileNetV2](results/mobilenetv2_training_history.png)

</details>

<details>
<summary><strong>Grafik training ResNet50</strong></summary>

![Training history ResNet50](results/resnet50_training_history.png)

</details>

---

## Performa tiap kelas

P = precision, R = recall, F1 = keseimbangan precision dan recall. Support menunjukkan jumlah contoh aktual kelas pada test set.

| Kelas | Support | Mobile P | Mobile R | Mobile F1 | ResNet P | ResNet R | ResNet F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ants` | 50 | 96.08% | 98.00% | 97.03% | 96.08% | 98.00% | 97.03% |
| `bees` | 50 | 94.23% | 98.00% | 96.08% | 89.09% | 98.00% | 93.33% |
| `beetle` | 41 | 75.68% | 68.29% | 71.79% | 78.79% | 63.41% | 70.27% |
| `catterpillar` | 43 | 79.49% | 72.09% | 75.61% | 87.88% | 67.44% | 76.32% |
| `earthworms` | 33 | 74.36% | 87.88% | 80.56% | 80.00% | 84.85% | 82.35% |
| `earwig` | 47 | 81.25% | 82.98% | 82.11% | 82.00% | 87.23% | 84.54% |
| `grasshopper` | 49 | 84.00% | 85.71% | 84.85% | 79.66% | 95.92% | 87.04% |
| `moth` | 49 | 94.00% | 95.92% | 94.95% | 100.00% | 100.00% | 100.00% |
| `slug` | 39 | 86.11% | 79.49% | 82.67% | 93.94% | 79.49% | 86.11% |
| `snail` | 50 | 95.92% | 94.00% | 94.95% | 100.00% | 96.00% | 97.96% |
| `wasp` | 50 | 95.92% | 94.00% | 94.95% | 96.08% | 98.00% | 97.03% |
| `weevil` | 48 | 95.92% | 97.92% | 96.91% | 88.46% | 95.83% | 92.00% |

Sumber: [classification report MobileNetV2](results/mobilenetv2_classification_report.csv) dan [classification report ResNet50](results/resnet50_classification_report.csv).

Macro average menempatkan setiap kelas pada bobot yang sama; weighted average memperhitungkan support tiap kelas.

---

## Analisis kesalahan

Kelas `beetle` memiliki F1-score terendah dari kedua model (71,79% MobileNetV2; 70,27% ResNet50). Recall ResNet50 pada kelas tersebut hanya 63,41%. Penambahan data kelas ini dan pemeriksaan contoh salah klasifikasi merupakan prioritas pengembangan.

ResNet50 memiliki F1-score 100% untuk `moth` pada 49 gambar testing. Hasil ini hanya berlaku pada subset tersebut dan tidak menjamin semua foto ngengat di kondisi nyata dikenali tanpa kesalahan.

### Confusion matrix

| MobileNetV2 | ResNet50 |
|---|---|
| ![Confusion matrix MobileNetV2](results/mobilenetv2_confusion_matrix.png) | ![Confusion matrix ResNet50](results/resnet50_confusion_matrix.png) |

Baris menunjukkan kelas aktual dan kolom menunjukkan kelas prediksi. Diagonal adalah prediksi benar, sedangkan elemen di luar diagonal menunjukkan kombinasi yang tertukar.

<details>
<summary><strong>Contoh citra salah klasifikasi</strong></summary>

**MobileNetV2**

![Kesalahan MobileNetV2](results/mobilenetv2_misclassified_examples.png)

**ResNet50**

![Kesalahan ResNet50](results/resnet50_misclassified_examples.png)

</details>

### Uji foto eksternal

File `external_status.txt` pada run tersebut mencatat bahwa belum ada foto eksternal valid yang diuji. Oleh karena itu, akurasi eksternal dan keberhasilan penolakan non-target **belum dilaporkan**. Fitur inferensi web dapat menguji foto baru; foto organisme dan non-target perlu diberi label aktual secara independen lalu dievaluasi terpisah dari test set.

---

## Fitur AgroPest AI

| Halaman | Fungsionalitas |
|---|---|
| Beranda | Nature editorial, foto pertanian, ringkasan model dan akses cepat. |
| Identifikasi | Upload JPG/JPEG/PNG/WEBP/BMP atau kamera, pilih model, confidence, detail probabilitas dan Unknown. |
| Dataset & EDA | Distribusi kelas, pembagian data, contoh gambar, augmentasi, katalog pencarian. |
| Evaluasi model | Grafik aktual, tabel metrik, confusion matrix, classification report, contoh kesalahan dan laporan eksternal jika tersedia. |
| Riwayat | Catatan sesi, pencarian, filter status, ekspor CSV. |
| Tentang | Identitas mahasiswa, alur pengembangan, konfigurasi dan batasan. |

UI menggunakan navigasi horizontal, foto lanskap, warna hijau, putih, serta tipografi editorial. Ilustrasi dekoratif website dibuat untuk tampilan, bukan citra penelitian atau bukti prediksi.

### Penyaringan Unknown

| Aturan | Konfigurasi |
|---|---|
| Confidence minimal | 80% |
| Margin dua prediksi teratas | Minimum 15 poin persentase |
| Mode dua model | Kedua model lolos ambang dan memilih kelas yang sama |
| Tidak lolos | Status `Unknown` beserta alasan |

Unknown merupakan keputusan heuristik aplikasi, **bukan kelas baru yang dilatih**. Foto non-target masih mungkin lolos jika model salah memprediksi dengan confidence tinggi; foto organisme valid juga dapat ditolak. Metrik testing di atas berasal dari evaluasi closed-set notebook, sebelum penyaringan tambahan dashboard.

---

## Alur inferensi

```mermaid
flowchart TD
    A[Upload atau kamera] --> B[Validasi dan RGB]
    B --> C[Resize 224 x 224 float32 0-255]
    C --> D[Load model keras]
    D --> E[Preprocessing tertanam dan softmax]
    E --> F[Pemeriksaan confidence margin dan kesepakatan]
    F --> G{Lolos penyaringan?}
    G -- Ya --> H[Prediksi kelas]
    G -- Tidak --> I[Unknown]
    H --> J[Riwayat sesi]
    I --> J
```

Saat membandingkan kedua model, kesepakatan label diperiksa sebelum menampilkan prediksi. Input **tidak dibagi 255 manual** sebab preprocessing masing-masing arsitektur sudah tertanam dalam model `.keras`.

---

## Struktur proyek

Paket training diekstrak ke direktori proyek:

```text
Uap_ML/
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── hero_agropest.webp
│   └── organism_triptych.webp
├── dataset/                       # Data asli untuk training
├── models/
│   ├── mobilenetv2.keras
│   ├── resnet50.keras
│   ├── class_names.json
│   └── model_metadata.json
├── notebooks/
│   └── AgroPest_Training.ipynb
├── results/
│   ├── dataset_summary.json
│   ├── class_distribution.csv
│   ├── class_distribution.png
│   ├── split_distribution.csv
│   ├── split_distribution.png
│   ├── sample_images.png
│   ├── image_dimensions.png
│   ├── augmentation_examples.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── mobilenetv2_training_history.png
│   ├── resnet50_training_history.png
│   ├── mobilenetv2_confusion_matrix.png
│   ├── resnet50_confusion_matrix.png
│   ├── mobilenetv2_classification_report.csv
│   ├── resnet50_classification_report.csv
│   ├── analysis_summary.txt
│   └── external_status.txt
├── tests/
│   └── test_app.py
├── .gitignore
├── .python-version
├── app.py
├── pdm.lock
├── pyproject.toml
├── requirements.txt
└── README.md
```

Tree menampilkan file utama. File hasil lain seperti manifest, log epoch, prediksi test, dan contoh kesalahan tetap dipertahankan. Path gambar README mengasumsikan paket hasil run diekstrak langsung ke `models/` dan `results/`, bukan di dalam subfolder Run ID. Jangan mencampur artefak dari run yang berbeda.

---

## Instalasi

### Prasyarat

- Python 3.12 64-bit.
- Visual Studio Code.
- PDM (Python Dependency Manager).
- Kedua model dan file metadata pada `models/` serta file evaluasi pada `results/`.

### Instalasi PDM (Windows)

Buka terminal PowerShell di folder utama proyek.

```powershell
py -3.12 -m pip install --user pdm
py -3.12 -m pdm use 3.12
py -3.12 -m pdm install
```

Periksa model dan jalankan aplikasi:

```powershell
py -3.12 -m pdm run check
py -3.12 -m pdm run start
```

Buka [http://localhost:8501](http://localhost:8501) apabila browser tidak terbuka otomatis.

<details>
<summary><strong>Alternatif: virtual environment tanpa PDM</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

</details>

### Reproduksi training (opsional)

Gunakan notebook `notebooks/AgroPest_Training.ipynb` di Google Colab. Dataset ZIP berada di `MyDrive/AgroPest-AI/dataset.zip`. Notebook menyimpan model dan hasil per Run ID ke Drive.

Untuk inferensi dashboard, tidak perlu training ulang. Gunakan arsip hasil `AgroPest_Training_Results_20261222_134615_878145.zip` dari [folder Drive proyek](https://drive.google.com/drive/folders/1SE35yzhdKvUvF8KU50LPeFtfDdOdrfJu) dan pastikan file model serta metadata tersedia.

---

## Pengujian dan penggunaan

1. Jalankan aplikasi dan buka **Identifikasi**.
2. Upload foto atau ambil foto melalui kamera.
3. Pilih MobileNetV2, ResNet50, atau bandingkan kedua model.
4. Klik **Identifikasi sekarang**; periksa confidence, hasil, dan status Unknown.
5. Buka **Riwayat** atau unduh catatan jika diperlukan.

Uji teknis:

```powershell
py -3.12 -m pdm run check
py -3.12 -m pdm run test
```

Check memeriksa pemuatan model dan bentuk keluaran, sedangkan unit test memeriksa komponen program. Keduanya bukan pengganti uji akurasi pada citra baru.

---

## Deployment dan live demo

**Status: URL demo publik belum tercatat.** Isi tautan URL aktual setelah deployment berhasil.

| Akses | Informasi |
|---|---|
| Aplikasi lokal | [localhost:8501](http://localhost:8501) |
| Platform | [Streamlit Community Cloud](https://share.streamlit.io/) |
| Main file | `app.py` |
| Demo publik | Belum tersedia — tambahkan URL yang benar setelah deploy |

Langkah deployment:

1. Buat repository GitHub proyek, lalu commit file relevan (kode, notebook, dependensi, metadata, model, dan hasil evaluasi yang boleh dibagikan).
2. Pastikan kedua model dapat tersedia saat deploy. Jika ada batas ukuran file/kuota, gunakan penyimpanan artefak yang sesuai dan uji pemuatan.
3. Jangan commit `.venv`, ZIP dataset, atau kredensial. Patuhi izin dataset untuk distribusi citra dan hasil.
4. Pilih repository, branch, dan `app.py` pada Streamlit Community Cloud serta versi Python yang kompatibel.
5. Uji semua halaman, upload, kamera, model, dan Unknown pada URL publik.
6. Tambahkan link demo aktual ke README dan kumpulkan tautan repository dan demo sesuai modul UAP.

---

## Teknologi

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa utama proyek |
| TensorFlow & Keras | Transfer learning, fine-tuning, inferensi |
| NumPy, pandas | Pemrosesan array dan tabel |
| scikit-learn | Stratified split dan evaluasi |
| Matplotlib, Seaborn | Visualisasi EDA dan evaluasi notebook |
| Pillow | Validasi dan resize citra |
| Streamlit | Antarmuka web |
| Google Colab & Drive | Training dan penyimpanan artefak |
| PDM | Manajemen dependensi |
| GitHub | Repository dan dokumentasi |

---

## Pengembangan berikutnya

- Menambah foto lapangan, terutama contoh kelas dengan F1-score rendah.
- Menguji variasi pencahayaan, sudut, dan latar.
- Mengkalibrasi penanganan Unknown menggunakan kumpulan non-target independen.
- Mengevaluasi pendekatan open-set atau kelas tambahan yang dilatih dengan data yang sesuai.
- Mengoptimalkan latensi inferensi dan memverifikasi deployment publik.

---

## Referensi dan kredit

1. [Agricultural Pests Image Dataset — vencerlanz09 (Kaggle)](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset).
2. Sandler, M., dkk. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. [Paper](https://arxiv.org/abs/1801.04381).
3. He, K., dkk. *Deep Residual Learning for Image Recognition*. [Paper](https://arxiv.org/abs/1512.03385).
4. [Keras — Transfer Learning & Fine-tuning](https://keras.io/guides/transfer_learning/).
5. [Dokumentasi Streamlit](https://docs.streamlit.io/).
6. Modul Ujian Akhir Pembelajaran Mesin, Laboratorium Informatika Universitas Muhammadiyah Malang, versi 2.0 (Januari 2026).
7. [Artefak training AgroPest AI](https://drive.google.com/drive/folders/1awJtxS7YzVLXk-Fbw4O5qcnnPSSzVjQW): `dataset_summary.json`, `split_distribution.csv`, `model_comparison.csv`, kedua classification report, serta `external_status.txt`.

**Pengembang: Nina Lathu Hanifa — 202510370110248.**



<div align="center">

**AgroPest AI — UAP Pembelajaran Mesin**  
Universitas Muhammadiyah Malang

</div>
