import cv2
import numpy as np

# ================= KONFIGURASI =================
DATA_DIR = "dataset_stereo"
PARAMS_FILE = f"{DATA_DIR}/stereo_params.npz"
VID_LEFT = f"{DATA_DIR}/video_left.avi"
VID_RIGHT = f"{DATA_DIR}/video_right.avi"

BASELINE_CM = 11.0
MIN_DISP = -16
NUM_DISP = 176
MIN_Z_CM = 50.0     # Batas jarak terdekat (Merah)
MAX_Z_CM = 350.0    # Batas jarak terjauh (Biru)
# ===============================================

params = np.load(PARAMS_FILE)
map1_L, map2_L = params["map1_L"], params["map2_L"]
map1_R, map2_R = params["map1_R"], params["map2_R"]
P1 = params["P1"].astype(np.float64)
swapped = bool(params["swapped"]) if "swapped" in params else False

fx = float(P1[0, 0])
fy = float(P1[1, 1])
cx = float(P1[0, 2])
cy = float(P1[1, 2])

stereo_left = cv2.StereoSGBM_create(
    minDisparity=MIN_DISP,
    numDisparities=NUM_DISP,
    blockSize=7,
    P1=8 * 3 * 7 ** 2,
    P2=32 * 3 * 7 ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

use_wls = hasattr(cv2, "ximgproc")
if use_wls:
    stereo_right = cv2.ximgproc.createRightMatcher(stereo_left)
    wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo_left)
    wls_filter.setLambda(8000.0)
    wls_filter.setSigmaColor(1.5)

capL = cv2.VideoCapture(VID_LEFT)
capR = cv2.VideoCapture(VID_RIGHT)
if not capL.isOpened() or not capR.isOpened():
    raise FileNotFoundError("video_left.avi atau video_right.avi gagal dibuka!")

clicked_pt = None
frame_w = 640
paused = False


def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
    global clicked_pt
    if event == cv2.EVENT_LBUTTONDOWN:
        if x < frame_w * 2:
            clicked_pt = (x % frame_w, y)


def build_colorbar(height: int, width: int = 75) -> np.ndarray:
    grad = np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1)
    bar_gray = np.repeat(grad, 28, axis=1)
    bar_color = cv2.applyColorMap(bar_gray, cv2.COLORMAP_JET)

    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:, 6:34] = bar_color

    ticks = 6
    for i in range(ticks):
        frac = i / (ticks - 1)
        y_pos = int(frac * (height - 24)) + 14
        z_val = MIN_Z_CM + frac * (MAX_Z_CM - MIN_Z_CM)
        cv2.line(panel, (34, y_pos - 4), (40, y_pos - 4), (255, 255, 255), 1)
        cv2.putText(panel, f"{z_val:.0f}", (43, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    return panel


win_name = "Stereo Depth Map (Merah = Dekat | Biru = Jauh)"
cv2.namedWindow(win_name)
cv2.setMouseCallback(win_name, on_mouse)

print("Kontrol: [Klik Kiri] Cek jarak titik | [SPACE] Pause | [S] Simpan screenshot | [Q] Keluar")

pad_left = NUM_DISP + abs(MIN_DISP)
rectL = None
rectR = None
colorbar = None

while True:
    if not paused:
        retL, fL = capL.read()
        retR, fR = capR.read()
        if not retL or not retR:
            capL.set(cv2.CAP_PROP_POS_FRAMES, 0)
            capR.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        if swapped:
            fL, fR = fR, fL

        rectL = cv2.remap(fL, map1_L, map2_L, cv2.INTER_LINEAR)
        rectR = cv2.remap(fR, map1_R, map2_R, cv2.INTER_LINEAR)

    if rectL is None or rectR is None:
        continue

    frame_h, frame_w = rectL.shape[:2]
    if colorbar is None:
        colorbar = build_colorbar(frame_h)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    grayL_pad = cv2.copyMakeBorder(grayL, 0, 0, pad_left, 0, cv2.BORDER_REPLICATE)
    grayR_pad = cv2.copyMakeBorder(grayR, 0, 0, pad_left, 0, cv2.BORDER_REPLICATE)

    dispL_raw = stereo_left.compute(grayL_pad, grayR_pad)
    if use_wls:
        dispR_raw = stereo_right.compute(grayR_pad, grayL_pad)
        disp_pad = wls_filter.filter(dispL_raw, grayL_pad, None, dispR_raw).astype(np.float32) / 16.0
    else:
        disp_pad = dispL_raw.astype(np.float32) / 16.0

    disp = disp_pad[:, pad_left:]
    disp_smooth = cv2.medianBlur(disp, 5)

    depth_cm = np.zeros_like(disp_smooth)
    valid = disp_smooth > 2.0
    depth_cm[valid] = (fx * BASELINE_CM) / disp_smooth[valid]

    # Normalisasi terbalik: jarak dekat (MIN_Z_CM) -> 255 (Merah), jauh (MAX_Z_CM) -> 0 (Biru)
    z_clipped = np.clip(depth_cm, MIN_Z_CM, MAX_Z_CM)
    norm_depth = (255.0 * (1.0 - (z_clipped - MIN_Z_CM) / (MAX_Z_CM - MIN_Z_CM))).astype(np.uint8)
    depth_color = cv2.applyColorMap(norm_depth, cv2.COLORMAP_JET)
    depth_color[~valid] = (0, 0, 0)

    vis_rgb = rectL.copy()
    vis_depth = depth_color.copy()

    # Tampilkan jarak rata-rata di area tengah frame
    roi_mid = depth_cm[frame_h // 4 : 3 * frame_h // 4, frame_w // 3 : 2 * frame_w // 3]
    valid_mid = roi_mid[(roi_mid >= MIN_Z_CM) & (roi_mid <= MAX_Z_CM)]
    if len(valid_mid) > 50:
        z_center = float(np.median(valid_mid))
        cv2.putText(vis_depth, f"Median Tengah: {z_center:.1f} cm", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    if clicked_pt is not None:
        u, v = clicked_pt
        patch = depth_cm[max(0, v - 3):min(frame_h, v + 4), max(0, u - 3):min(frame_w, u + 4)]
        valid_patch = patch[(patch >= MIN_Z_CM) & (patch <= MAX_Z_CM)]

        for img_panel in (vis_rgb, vis_depth):
            cv2.drawMarker(img_panel, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)

        if len(valid_patch) > 0:
            z_pt = float(np.median(valid_patch))
            x_pt = (u - cx) * z_pt / fx
            y_pt = (v - cy) * z_pt / fy
            label = f"Z={z_pt:.1f}cm (X={x_pt:.0f}, Y={y_pt:.0f})"
        else:
            label = "Z=Invalid"

        tx = min(u + 10, frame_w - 220)
        ty = max(v - 10, 25)
        cv2.putText(vis_rgb, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
        cv2.putText(vis_depth, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    combined = np.hstack([vis_rgb, vis_depth, colorbar])
    cv2.imshow(win_name, combined)

    key = cv2.waitKey(30) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        paused = not paused
    elif key == ord("s"):
        out_path = f"{DATA_DIR}/depth_visual_result.png"
        cv2.imwrite(out_path, combined)
        print(f"[SAVED] Screenshot depth map tersimpan di {out_path}")

capL.release()
capR.release()
cv2.destroyAllWindows()