import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import sys


def load_grayscale(path):
    """Baca gambar dan ubah ke grayscale sebagai array 2D uint8."""
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.uint8)


def to_uint8(arr):
    """Clip dan bulatkan ke rentang 0-255."""
    arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)
# TRANSFORMASI INTENSITAS
def negative_transform(img):
    """s = (L-1) - r"""
    L = 256
    return to_uint8((L - 1) - img.astype(np.int32))


def log_transform(img, c=None):
    """s = c * log(1 + r)"""
    r = img.astype(np.float64)
    if c is None:
        c = 255.0 / np.log(1 + r.max()) if r.max() > 0 else 1.0
    s = c * np.log1p(r)
    return to_uint8(s)


def power_law_transform(img, gamma, c=1.0):
    """s = c * r^gamma, r dinormalisasi ke [0,1]"""
    r = img.astype(np.float64) / 255.0
    s = c * np.power(r, gamma)
    return to_uint8(s * 255.0)


def contrast_stretch(img, r1, s1, r2, s2):
    """
    Piecewise-linear contrast stretching manual.
    Titik kontrol (r1,s1) dan (r2,s2) membagi rentang 0-255 jadi 3 segmen.
    """
    r = img.astype(np.float64)
    out = np.zeros_like(r)

    mask1 = r < r1
    out[mask1] = (s1 / r1) * r[mask1] if r1 > 0 else 0

    mask2 = (r >= r1) & (r < r2)
    if r2 != r1:
        out[mask2] = ((s2 - s1) / (r2 - r1)) * (r[mask2] - r1) + s1
    else:
        out[mask2] = s1

    mask3 = r >= r2
    if r2 != 255:
        out[mask3] = ((255 - s2) / (255 - r2)) * (r[mask3] - r2) + s2
    else:
        out[mask3] = s2

    return to_uint8(out)

def make_synthetic_test_image(size=200):
    """Gambar sintetis low-contrast untuk demo jika tidak ada file input."""
    rng = np.random.default_rng(42)
    base = rng.normal(loc=110, scale=15, size=(size, size))
    return to_uint8(base)


def main():
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        img = load_grayscale(input_path)
        print(f"Membaca gambar: {input_path}, ukuran {img.shape}")
    else:
        print("Tidak ada argumen gambar diberikan.")
        print("Menggunakan gambar sintetis low-contrast untuk demo.")
        img = make_synthetic_test_image()

    results = {
        "Original": img,
        "Negative": negative_transform(img),
        "Log": log_transform(img),
        "Gamma 0.5": power_law_transform(img, gamma=0.5),
        "Gamma 2.0": power_law_transform(img, gamma=2.0),
        "Contrast Stretch": contrast_stretch(img, r1=70, s1=0, r2=180, s2=255),
    }

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (title, arr) in zip(axes.flat, results.items()):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()