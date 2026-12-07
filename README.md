# Laporan Proyek Pengolahan Citra dan Visi Komputer: Estimasi Kedalaman (*Depth Estimation*) dan Pengukuran Dimensi 3D Berbasis *Stereo Vision*

---

## Video Demonstrasi Sistem

- **Tautan Video Rekaman:** [demopcv.mp4](demopcv.mp4)

<video src="demopcv.mp4" controls width="100%"></video>

---

## Abstrak

Pengukuran dimensi fisik objek dan jarak kedalaman dari citra dua dimensi merupakan permasalahan mendasar dalam bidang visi komputer karena hilangnya informasi sumbu kedalaman ($Z$) saat proses proyeksi perspektif pada kamera tunggal. Proyek ini mengimplementasikan sistem **Stereo Vision** klasik berbasis dua kamera USB (*baseline* $B = 11{,}0\text{ cm}$) menggunakan bahasa pemrograman Python dan pustaka OpenCV tanpa bergantung pada model *deep learning*. Sistem dirancang dalam lima tahapan pipeline berurutan: akuisisi citra dan video stereo multi-thread sinkron, kalibrasi kamera intrinsik-ekstrinsik dan rektifikasi epipolar, pencocokan *disparity* menggunakan algoritma *Semi-Global Block Matching* (**StereoSGBM**), segmentasi subjek pada ruang warna **CIELAB** dengan kompensasi *auto-exposure*, serta rekonstruksi dimensi 3D objek ($P \times L \times T$) berbasis **Principal Component Analysis (PCA)**. Hasil kalibrasi menggunakan 14 pasang citra *chessboard* menghasilkan *RMS Reprojection Error Stereo* sebesar **$1{,}4391\text{ px}$** dan mampu merekonstruksi jarak berdiri subjek, tinggi badan manusia, ketebalan objek tiga dimensi, serta peta kedalaman ruangan secara interaktif.

---

## BAB I — PENDAHULUAN

### 1.1 Latar Belakang
Pada sistem kamera tunggal (*monocular*), titik koordinat tiga dimensi di dunia nyata $(X, Y, Z)$ diproyeksikan ke bidang citra dua dimensi $(u, v)$, sehingga informasi jarak absolut terhadap lensa kamera hilang. Akibatnya, estimasi tinggi manusia maupun dimensi fisik suatu benda menggunakan satu kamera memerlukan referensi jarak eksternal yang diukur secara manual dan hanya menghasilkan ukuran proyeksi bidang dua dimensi ($P \times L$).

Sistem *Stereo Vision* mengatasi keterbatasan tersebut dengan meniru mekanisme penglihatan binokular manusia menggunakan dua kamera yang ditempatkan sejajar secara horizontal pada jarak antar-lensa (*baseline*) tertentu. Pergeseran posisi horizontal objek yang sama pada citra kiri dan citra kanan—yang disebut *disparity* ($d$)—berbanding terbalik dengan jarak objek terhadap kamera, sehingga memungkinkan rekonstruksi koordinat spasial $(X, Y, Z)$ secara mandiri.

### 1.2 Rumusan Masalah
1. Bagaimana merancang tahapan akuisisi dan kalibrasi kamera stereo agar pasangan citra kiri dan kanan terrektifikasi secara epipolar dengan galat proyeksi ulang yang rendah?
2. Bagaimana tahapan mengestimasi jarak berdiri subjek ($Z$), tinggi tubuh manusia, serta dimensi tiga dimensi objek ($P \times L \times T$) menggunakan pendekatan visi komputer klasik?
3. Bagaimana perbandingan kapabilitas dan hasil pengukuran antara metode *Stereo Vision* dan *Monocular Camera* terhadap pengukuran fisik (*ground truth*)?

### 1.3 Tujuan Proyek
1. Membangun pipeline *Stereo Vision* terintegrasi mulai dari tahap pengambilan data, kalibrasi kamera, rektifikasi citra, pencocokan *disparity*, hingga visualisasi *depth map*.
2. Mengukur jarak berdiri subjek ($Z$), tinggi badan manusia, dan dimensi 3D objek ($P \times L \times T$) secara otomatis dari rekaman video stereo.
3. Mengevaluasi perbandingan hasil estimasi dimensi antara metode *Stereo Vision* dan *Monocular Camera* terhadap alat ukur fisik (meteran).

---

## BAB II — DASAR TEORI

### 2.1 Model Kamera *Pinhole* dan Kalibrasi Stereo
Hubungan antara titik koordinat dunia 3D $\mathbf{P}_w = [X_w, Y_w, Z_w, 1]^T$ dan koordinat piksel citra $\mathbf{p} = [u, v, 1]^T$ dimodelkan melalui matriks intrinsik $\mathbf{K}$ dan transformasi ekstrinsik $[\mathbf{R} \mid \mathbf{t}]$:

$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} \mathbf{R} & \mathbf{t} \end{bmatrix} \begin{bmatrix} X_w \\ Y_w \\ Z_w \\ 1 \end{bmatrix}$$

dengan $f_x, f_y$ merupakan panjang fokus (*focal length*) dalam satuan piksel dan $(c_x, c_y)$ merupakan titik utama (*principal point*) citra. Pada konfigurasi stereo, hubungan geometri relatif antara kamera kiri dan kamera kanan direpresentasikan oleh matriks rotasi $\mathbf{R}$ dan vektor translasi $\mathbf{T}$ dengan panjang $\Vert{}\mathbf{T}\Vert{} = B$.

### 2.2 Rektifikasi Epipolar dan Triangulasi Kedalaman
Rektifikasi epipolar memproyeksikan ulang kedua citra ke bidang citra virtual yang koplanar dan sejajar dengan sumbu *baseline*, sehingga titik koresponden pada citra kiri $(u_L, v_L)$ dan citra kanan $(u_R, v_R)$ berada pada baris vertikal yang sama ($v_L = v_R$). Dengan nilai *disparity* $d = u_L - u_R$, koordinat 3D titik terhadap kamera kiri dihitung melalui persamaan triangulasi:

$$Z = \frac{f_x \cdot B}{d}, \qquad X = \frac{(u_L - c_x) \cdot Z}{f_x}, \qquad Y = \frac{(v_L - c_y) \cdot Z}{f_y}$$

### 2.3 Pencocokan Stereo (*StereoSGBM*) dan *WLS Filter*
Algoritma *Semi-Global Block Matching* (**StereoSGBM**) mencari korespondensi piksel antar-citra dengan meminimalkan fungsi energi global yang menggabungkan biaya kecocokan blok lokal dan penalti kehalusan (*smoothness penalty* $P_1, P_2$) di sepanjang beberapa lintasan 1D. Pada visualisasi *depth map*, hasil pencocokan kiri-kanan disaring menggunakan *Weighted Least Squares* (**WLS**) *Filter* guna meredam derau pada area minim tekstur sekaligus mempertahankan ketajaman tepi objek.

### 2.4 Segmentasi Ruang Warna CIELAB dan Rekonstruksi 3D Berbasis PCA
Pemisahan subjek dari latar belakang dilakukan pada ruang warna **CIELAB** ($L^*, a^*, b^*$) agar pergeseran pencahayaan otomatis (*auto-exposure*) pada kanal luminansi ($L^*$) dapat dikompensasi sebelum menghitung jarak warna Euclidean terhadap citra *background*. Untuk mengukur dimensi objek yang dipegang dalam orientasi miring, sekumpulan titik awan 3D $\mathcal{P} = \{\mathbf{p}_1, \dots, \mathbf{p}_N\} \subset \mathbb{R}^3$ di dalam area objek didekomposisi menggunakan **Principal Component Analysis (PCA)** sehingga vektor eigen matriks kovariansinya membentuk tiga sumbu utama panjang ($P$), lebar ($L$), dan ketebalan ($T$).

---

## BAB III — METODOLOGI DAN IMPLEMENTASI SISTEM

### 3.1 Spesifikasi Perangkat Keras dan Perangkat Lunak
- **Perangkat Keras:** 2× USB Webcam terpasang kaku secara horizontal pada resolusi `640 × 480` piksel @ 30 FPS dengan jarak antar-lensa (*baseline*) $B = 11{,}0\text{ cm}$, serta papan kalibrasi *chessboard* berpola `9 × 6` *inner corners* (ukuran kotak `25,0 mm` atau `20,00 × 12,50 cm`).
- **Perangkat Lunak:** Python 3, OpenCV (`opencv-contrib-python`), dan NumPy pada lingkungan Linux.

### 3.2 Struktur Direktori Proyek
```text
pcv/
├── dataset_stereo/
│   ├── calib_left/             # Kumpulan citra kalibrasi kamera kiri (.png)
│   ├── calib_right/            # Kumpulan citra kalibrasi kamera kanan (.png)
│   ├── bg_left.png             # Citra referensi latar belakang kamera kiri
│   ├── bg_right.png            # Citra referensi latar belakang kamera kanan
│   ├── stereo_params.npz       # Parameter matriks intrinsik, ekstrinsik, & peta rektifikasi
│   ├── video_left.avi          # Rekaman video uji kamera kiri (di-ignore Git)
│   └── video_right.avi         # Rekaman video uji kamera kanan (di-ignore Git)
├── 1_capture_data.py           # Tahap 1: Akuisisi background, foto kalibrasi, & video stereo
├── 2_calibrate_stereo.py       # Tahap 2: Kalibrasi kamera, rektifikasi epipolar, & validasi skala 3D
├── 3_measure_dimensions.py     # Tahap 3: Pengukuran jarak (Z), tinggi subjek, & dimensi 3D objek
├── 4_measure_mono.py           # Tahap 4: Pengukuran pembanding berbasis kamera tunggal (Monocular)
├── 5_depth_map.py              # Tahap 5: Visualisasi depth map & inspeksi koordinat 3D
├── calibrate stereo.png        # Dokumentasi verifikasi garis epipolar pasca-rektifikasi
├── measure dimensions.png      # Dokumentasi hasil pengukuran Stereo Vision
├── measure mono.png            # Dokumentasi hasil pengukuran Monocular Camera
├── depth map.png               # Dokumentasi visualisasi depth map interaktif
├── demopcv.mp4                 # Video rekaman demonstrasi sistem
├── .gitignore                  # Pengecualian direktori venv/, __pycache__/, dan file *.avi
└── README.md
```

### 3.3 Tahapan Kerja Pipeline
1. **Tahap 1 — Akuisisi Data Stereo (`1_capture_data.py`):**
   - Kedua kamera diakses secara paralel menggunakan kelas `ThreadedCamera` berbasis `V4L2` untuk meminimalkan selisih waktu pengambilan *frame* (*timestamp sync*).
   - Pada kondisi ruangan kosong, tombol **`B`** ditekan untuk menyimpan citra referensi latar belakang (`bg_left.png` dan `bg_right.png`).
   - Mode *auto-capture* (**`A`**) diaktifkan untuk mengambil pasangan citra *chessboard* `9 × 6` setiap 5 detik dalam berbagai posisi dan kemiringan sudut ke dalam `dataset_stereo/calib_left/` dan `calib_right/`.
   - Tanpa menggeser kamera, tombol **`R`** ditekan untuk merekam video uji sinkron (`video_left.avi` dan `video_right.avi`) saat subjek berdiri di depan kamera sambil memegang objek uji.
2. **Tahap 2 — Kalibrasi Kamera dan Rektifikasi Epipolar (`2_calibrate_stereo.py`):**
   - Koordinat sudut dalam papan *chessboard* dideteksi dan disempurnakan hingga tingkat sub-piksel menggunakan `cv2.cornerSubPix`.
   - Kalibrasi intrinsik (`cv2.calibrateCamera`) dan kalibrasi stereo (`cv2.stereoCalibrate`) dijalankan disertai penyaringan otomatis terhadap pasangan citra ber-error tinggi hingga tersisa **14 pasang citra terbaik**.
   - Vektor translasi dikunci pada jarak fisik antar-lensa ($B = 11{,}0\text{ cm}$), disertai kalibrasi pergeseran *disparity* menggunakan `cv2.solvePnP` terhadap ukuran fisik papan kalibrasi (`20,00 × 12,50 cm`).
   - Parameter kalibrasi (`K1`, `D1`, `K2`, `D2`, `R`, `T`, `R1`, `R2`, `P1`, `P2`, `Q`, serta peta `remap`) disimpan ke `dataset_stereo/stereo_params.npz`.
3. **Tahap 3 — Pencocokan Disparity dan Pengukuran Dimensi 3D (`3_measure_dimensions.py`):**
   - Setiap *frame* video diluruskan menggunakan `cv2.remap`, lalu diproses dengan **StereoSGBM** (disertai *left-border padding* untuk mencegah *blind zone* di sisi kiri citra) guna memperoleh peta *disparity* dan jarak kedalaman $Z = \frac{f_x \cdot B}{d}$.
   - Subjek dipisahkan dari latar belakang melalui *background subtraction* pada ruang warna **CIELAB** dengan kompensasi pergeseran luminansi ($L^*$), membentuk *bounding box* hijau untuk menghitung nilai median jarak berdiri ($Z$) dan tinggi subjek ($H = \frac{h_{\text{px}} \cdot Z}{f_y}$).
   - Titik awan 3D $(X, Y, Z)$ di dalam area objek diproyeksikan menggunakan **PCA** untuk memperoleh dimensi panjang ($P$), lebar ($L$), dan ketebalan ($T$).
4. **Tahap 4 — Pengukuran Pembanding Monocular (`4_measure_mono.py`):**
   - Menggunakan matriks intrinsik kamera kiri (`K1`, `D1`) dari `stereo_params.npz` untuk melakukan koreksi distorsi lensa tunggal (`cv2.undistort`).
   - Pengguna memasukkan jarak berdiri aktual (*ground truth* dari meteran dalam satuan cm) ke terminal sebagai referensi kedalaman eksternal untuk menghitung tinggi subjek dan dimensi proyeksi 2D objek ($P \times L$).
5. **Tahap 5 — Visualisasi Peta Kedalaman Interaktif (`5_depth_map.py`):**
   - Menggabungkan pencocokan kiri-kanan `StereoSGBM` dengan **WLS Filter** (`cv2.ximgproc.createDisparityWLSFilter`) dan *median blur* untuk menghasilkan peta kedalaman yang halus pada tepi objek.
   - Memetakan jarak $50\text{ cm}$ hingga $350\text{ cm}$ ke skema warna **Jet Colormap** (**merah** untuk area dekat, **hijau–kuning** jarak menengah, **biru** area jauh, dan **hitam** untuk piksel *occlusion* tidak valid) serta menyediakan fitur klik kiri untuk membaca koordinat spasial $(X, Y, Z)$.

### 3.4 Panduan Menjalankan Program
```bash
# 1. Instalasi dependensi
pip install opencv-contrib-python numpy

# 2. Jalankan skrip pipeline secara berurutan
python 1_capture_data.py        # [B] Background | [A] Auto-Capture 5s | [R] Rekam | [Q] Keluar
python 2_calibrate_stereo.py    # Kalibrasi & simpan parameter ke dataset_stereo/stereo_params.npz
python 3_measure_dimensions.py  # [P] Pilih ROI Badan | [S] Pilih ROI Objek | [SPACE] Pause | [Q] Keluar
python 4_measure_mono.py        # Masukkan jarak berdiri ground truth (cm) saat diminta
python 5_depth_map.py           # [Klik Kiri] Cek titik (X,Y,Z) | [S] Simpan screenshot | [Q] Keluar
```

---

## BAB IV — HASIL PENGUJIAN DAN PEMBAHASAN

### 4.1 Citra Referensi *Background* (`bg_left.png` & `bg_right.png`)
Pengambilan citra latar belakang kosong dilakukan sebelum subjek memasuki area pengamatan tanpa mengubah posisi maupun pengaturan fokus kedua kamera:

| Citra Background Kamera Kiri (`bg_left.png`) | Citra Background Kamera Kanan (`bg_right.png`) |
| :---: | :---: |
| ![Citra Background Kiri](dataset_stereo/bg_left.png) | ![Citra Background Kanan](dataset_stereo/bg_right.png) |

### 4.2 Hasil Kalibrasi Stereo dan Verifikasi Rektifikasi Epipolar
Dari keseluruhan pasangan foto *chessboard* yang diakuisisi, sistem menyaring dan mempertahankan **14 pasang citra valid** dengan parameter hasil kalibrasi sebagai berikut:

| Parameter Kalibrasi | Hasil Pengujian | Keterangan |
| :--- | :---: | :--- |
| Jumlah Pasangan Citra Valid | `14` pasang | Lolos seleksi ambang *reprojection error* |
| *RMS Reprojection Error* Kamera Kiri | `1.4726` px | Kalibrasi intrinsik kamera kiri |
| *RMS Reprojection Error* Kamera Kanan | `1.4468` px | Kalibrasi intrinsik kamera kanan |
| *RMS Reprojection Error* Stereo | `1.4391` px | Akurasi korespondensi pasangan stereo |
| Estimasi *Baseline* Awal Kalibrasi | `11.95` cm | Sebelum penguncian skala fisik |
| *Baseline* Fisik Terkunci ($B$) | `11.00` cm | Sesuai pengukuran jarak antar-lensa |
| Dimensi Referensi *Chessboard* | `20.00 × 12.50` cm | Grid `9 × 6` *inner corners* (`25 mm`/kotak) |

Verifikasi visual pasca-rektifikasi menunjukkan bahwa distorsi lensa telah terkoreksi dan garis horizontal epipolar (berwarna hijau) memotong fitur-fitur koresponden pada citra kiri dan kanan pada baris koordinat vertikal ($y$) yang sejajar:

![Verifikasi Rektifikasi Epipolar](calibrate%20stereo.png)

### 4.3 Evaluasi Pengukuran Dimensi: *Stereo Vision* vs *Monocular Camera*
Pengujian dilakukan pada subjek dengan tinggi fisik aktual **$167{,}0\text{ cm}$** yang berdiri di depan kamera sambil memegang objek uji berbentuk balok:

| Pengukuran Stereo Vision (`3_measure_dimensions.py`) | Pengukuran Monocular Camera (`4_measure_mono.py`) |
| :---: | :---: |
| ![Pengukuran Dimensi Stereo Vision](measure%20dimensions.png) | ![Pengukuran Pembanding Monocular](measure%20mono.png) |

| Parameter Pengukuran | *Ground Truth* (Meteran) | *Stereo Vision* | Error Stereo (%) | *Monocular Camera* | Error Mono (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Jarak Berdiri ($Z$)** | `[isi Z_meteran]` cm | `[isi Z_stereo]` cm | `[isi %]`% | *(Input manual)* | — |
| **Tinggi Subjek ($H$)** | `167.0` cm | `[isi H_stereo]` cm | `[isi %]`% | `[isi H_mono]` cm | `[isi %]`% |
| **Panjang Objek ($P$)** | `[isi P_meteran]` cm | `[isi P_stereo]` cm | `[isi %]`% | `[isi P_mono]` cm | `[isi %]`% |
| **Lebar Objek ($L$)** | `[isi L_meteran]` cm | `[isi L_stereo]` cm | `[isi %]`% | `[isi L_mono]` cm | `[isi %]`% |
| **Ketebalan Objek ($T$)** | `[isi T_meteran]` cm | `[isi T_stereo]` cm | `[isi %]`% | *(Tidak terukur)* | — |

### 4.4 Visualisasi Peta Kedalaman (*Depth Map*) Interaktif
Peta kedalaman divisualisasikan menggunakan skema **Jet Colormap** (**merah** menunjukkan area dekat pada kisaran $50\text{ cm}$, **hijau–kuning** jarak menengah, **biru** area jauh hingga $350\text{ cm}$, dan **hitam** untuk piksel tanpa kecocokan valid) disertai fitur inspeksi koordinat 3D $(X, Y, Z)$ pada titik yang diklik:

![Visualisasi Depth Map Interaktif](depth%20map.png)

### 4.5 Analisis Pembahasan dan Sumber Galat
1. **Keunggulan Rekonstruksi 3D Stereo Vision:** Metode *Stereo Vision* mampu mengestimasi jarak berdiri ($Z$) secara independen tanpa memerlukan input jarak manual serta merekonstruksi ketebalan objek ($T$) melalui sebaran titik awan 3D pada sumbu kedalaman. Sebaliknya, kamera tunggal (*monocular*) memerlukan input jarak manual dan hanya mampu memproyeksikan dimensi bidang dua dimensi ($P \times L$).
2. **Pengaruh Jarak terhadap Resolusi Disparity:** Berdasarkan hubungan $Z = \frac{f_x \cdot B}{d}$, pergeseran $1\text{ piksel}$ *disparity* pada jarak dekat menghasilkan selisih jarak sentimeter yang kecil, sedangkan pada jarak yang lebih jauh menghasilkan deviasi jarak yang lebih besar.
3. **Sensitivitas Pencahayaan dan Tekstur:** Fluktuasi *auto-exposure* antara pengambilan *background* dan rekaman video, bayangan kaki di lantai, serta permukaan objek yang polos atau memantulkan cahaya merupakan faktor utama yang memengaruhi kestabilan *bounding box* segmentasi dan estimasi *disparity* lokal.

---

## BAB V — KESIMPULAN DAN SARAN

### 5.1 Kesimpulan
1. Pipeline *Stereo Vision* berbasis dua webcam USB (*baseline* $11{,}0\text{ cm}$) berhasil dikalibrasi dengan *RMS Error Stereo* sebesar **$1{,}4391\text{ px}$** dan menghasilkan rektifikasi epipolar yang sejajar secara horizontal.
2. Integrasi **StereoSGBM**, segmentasi ruang warna **CIELAB**, dan proyeksi **PCA** mampu mengestimasi jarak berdiri subjek ($Z$), tinggi badan manusia, serta dimensi tiga dimensi objek ($P \times L \times T$) tanpa memerlukan model *deep learning*.
3. Visualisasi *depth map* menggunakan filter **WLS** dan skema **Jet Colormap** memetakan gradasi kedalaman ruangan secara jelas serta mendukung pembacaan koordinat spasial $(X, Y, Z)$ secara interaktif.

### 5.2 Saran Pengembangan
1. Mengunci pengaturan *auto-exposure* dan *white balance* webcam secara manual melalui `v4l2-ctl` sebelum akuisisi data agar intensitas citra latar belakang dan video sepenuhnya seragam.
2. Menggunakan dudukan kamera berbahan kaku (*rigid mount*) dengan jarak *baseline* yang lebih lebar ($15\text{–}20\text{ cm}$) untuk meningkatkan resolusi kedalaman pada jarak pengamatan di atas $2{,}5\text{ meter}$.