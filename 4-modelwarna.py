import numpy as np
import matplotlib.pyplot as plt
from math import acos, sqrt

#readimage
raw = plt.imread("honda.png")
if raw.dtype == np.uint8:
    raw = raw / 255.0
img = raw[:, :, :3]
tinggi, lebar = img.shape[0], img.shape[1]

#arrays
R = np.zeros((tinggi, lebar)); G = np.zeros((tinggi, lebar)); B = np.zeros((tinggi, lebar))
C = np.zeros((tinggi, lebar)); M = np.zeros((tinggi, lebar))
Y = np.zeros((tinggi, lebar)); K = np.zeros((tinggi, lebar))
Hv = np.zeros((tinggi, lebar)); Sv = np.zeros((tinggi, lebar)); Vv = np.zeros((tinggi, lebar))
Hi = np.zeros((tinggi, lebar)); Si = np.zeros((tinggi, lebar)); Ii = np.zeros((tinggi, lebar))

for i in range(tinggi):
    for j in range(lebar):
        r = img[i][j][0]
        g = img[i][j][1]
        b = img[i][j][2]
        R[i][j], G[i][j], B[i][j] = r, g, b

        mx = max(r, g, b)
        mn = min(r, g, b)
        d = mx - mn

        # RGB -> CMYK
        k = 1 - mx
        if k < 1:
            C[i][j] = (1 - r - k) / (1 - k)
            M[i][j] = (1 - g - k) / (1 - k)
            Y[i][j] = (1 - b - k) / (1 - k)
        K[i][j] = k

        # RGB -> HSV
        if d == 0:
            h = 0
        elif mx == r:
            h = 60 * (((g - b) / d) % 6)
        elif mx == g:
            h = 60 * (((b - r) / d) + 2)
        else:
            h = 60 * (((r - g) / d) + 4)
        Hv[i][j] = h
        Sv[i][j] = 0 if mx == 0 else d / mx
        Vv[i][j] = mx

        # RGB -> HSI
        inten = (r + g + b) / 3
        Ii[i][j] = inten
        Si[i][j] = 0 if inten == 0 else 1 - mn / inten
        penyebut = sqrt((r - g) ** 2 + (r - b) * (g - b))
        if penyebut == 0:
            hh = 0
        else:
            nilai = 0.5 * ((r - g) + (r - b)) / penyebut
            nilai = max(-1, min(1, nilai))
            theta = acos(nilai) * 180 / 3.14
            hh = theta if b <= g else 360 - theta
        Hi[i][j] = hh

hasil = [
    ("Asli (RGB)", img, None, 1), ("R", R, "gray", 1), ("G", G, "gray", 1), ("B", B, "gray", 1),
    ("C", C, "gray", 1), ("M", M, "gray", 1), ("Y", Y, "gray", 1), ("K", K, "gray", 1),
    ("H (HSV)", Hv, "hsv", 360), ("S (HSV)", Sv, "gray", 1), ("V (HSV)", Vv, "gray", 1), None,
    ("H (HSI)", Hi, "hsv", 360), ("S (HSI)", Si, "gray", 1), ("I (HSI)", Ii, "gray", 1), None,
]

plt.figure(figsize=(14, 12))
for idx, item in enumerate(hasil, 1):
    if item is None:
        continue
    judul, gambar, cmap, vmax = item
    plt.subplot(4, 4, idx)
    plt.imshow(gambar, cmap=cmap, vmin=0, vmax=vmax)
    plt.title(judul)
    plt.axis("off")
plt.tight_layout()
plt.show()