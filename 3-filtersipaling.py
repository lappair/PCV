import numpy as np
import matplotlib.pyplot as plt

# baca citra, ubah ke grayscale manual
raw = plt.imread("honda.png")
if raw.dtype != np.uint8:
    raw = raw * 255
if raw.ndim == 3:
    img = 0.299 * raw[:, :, 0] + 0.587 * raw[:, :, 1] + 0.114 * raw[:, :, 2]
else:
    img = raw
img = img.astype(float)
tinggi, lebar = img.shape


def padding(citra, p):
    # zero padding manual
    h, w = citra.shape
    out = np.zeros((h + 2 * p, w + 2 * p))
    for i in range(h):
        for j in range(w):
            out[i + p][j + p] = citra[i][j]
    return out


def konvolusi(citra, kernel):
    k = len(kernel)
    p = k // 2
    h, w = citra.shape
    pad = padding(citra, p)
    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            total = 0.0
            for m in range(k):
                for n in range(k):
                    total += pad[i + m][j + n] * kernel[m][n]
            out[i][j] = total
    return out


def median_filter(citra, k):
    p = k // 2
    h, w = citra.shape
    pad = padding(citra, p)
    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            jendela = []
            for m in range(k):
                for n in range(k):
                    jendela.append(pad[i + m][j + n])
            jendela = sorted(jendela)
            out[i][j] = jendela[len(jendela) // 2]
    return out


def normalisasi(citra):
    # batasi nilai ke 0-255 manual
    h, w = citra.shape
    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            v = abs(citra[i][j])
            out[i][j] = 255 if v > 255 else v
    return out


# kernel
mean_k = [[1 / 25] * 5 for _ in range(5)]
gauss_k = [[1, 4, 6, 4, 1],
           [4, 16, 24, 16, 4],
           [6, 24, 36, 24, 6],
           [4, 16, 24, 16, 4],
           [1, 4, 6, 4, 1]]
gauss_k = [[v / 256 for v in baris] for baris in gauss_k]
sharp_k = [[0, -1, 0],
           [-1, 5, -1],
           [0, -1, 0]]
sobel_x_k = [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]]
sobel_y_k = [[-1, -2, -1],
             [0, 0, 0],
             [1, 2, 1]]
laplace_k = [[0, 1, 0],
             [1, -4, 1],
             [0, 1, 0]]

# terapkan filter
mean = normalisasi(konvolusi(img, mean_k))
gauss = normalisasi(konvolusi(img, gauss_k))
median = median_filter(img, 5)
sharp = normalisasi(konvolusi(img, sharp_k))

gx = konvolusi(img, sobel_x_k)
gy = konvolusi(img, sobel_y_k)
sobel = np.zeros((tinggi, lebar))
for i in range(tinggi):
    for j in range(lebar):
        sobel[i][j] = (gx[i][j] ** 2 + gy[i][j] ** 2) ** 0.5
sobel = normalisasi(sobel)

laplace = normalisasi(konvolusi(img, laplace_k))

# tampilkan hasil
hasil = [
    ("Asli", img),
    ("Mean 5x5", mean),
    ("Gaussian 5x5", gauss),
    ("Median 5x5", median),
    ("Sharpening", sharp),
    ("Sobel", sobel),
    ("Laplacian", laplace),
]

plt.figure(figsize=(14, 8))
for idx, (judul, gambar) in enumerate(hasil, 1):
    plt.subplot(2, 4, idx)
    plt.imshow(gambar, cmap="gray", vmin=0, vmax=255)
    plt.title(judul)
    plt.axis("off")
plt.tight_layout()
plt.show()