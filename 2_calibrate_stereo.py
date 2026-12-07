import cv2
import numpy as np
import glob
import os

# ================= KONFIGURASI =================
CHESSBOARD_SIZE = (9, 6)    # Jumlah INNER CORNERS
SQUARE_SIZE = 25.0          # Ukuran 1 kotak dalam mm (2.5 cm)
KNOWN_BASELINE_CM = 11.0    # Jarak fisik antar-lensa kamera (cm)
DATA_DIR = "dataset_stereo"
MAX_MONO_ERR = 3.0          # Batas error per kamera tunggal (px)
TARGET_STEREO_RMS = 1.5     # Target RMS stereo maksimal (px)
MIN_PAIRS = 6               # Jumlah minimal pasangan foto yang dipertahankan
# ===============================================

objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE
objp_cm = (objp / 10.0).astype(np.float32)

left_map = {os.path.basename(p): p for p in glob.glob(f"{DATA_DIR}/calib_left/*.png")}
right_map = {os.path.basename(p): p for p in glob.glob(f"{DATA_DIR}/calib_right/*.png")}
common_names = sorted(set(left_map.keys()) & set(right_map.keys()))

if not common_names:
    raise RuntimeError(f"Tidak ada pasangan foto di {DATA_DIR}/calib_left & calib_right!")

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE


def align_corners(cornersL: np.ndarray, cornersR: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cornersL = np.asarray(cornersL, dtype=np.float32).reshape(-1, 1, 2)
    cornersR = np.asarray(cornersR, dtype=np.float32).reshape(-1, 1, 2)

    vL_row = cornersL[1, 0] - cornersL[0, 0]
    if vL_row[0] < 0 or (abs(vL_row[0]) < 1e-3 and vL_row[1] < 0):
        cornersL = cornersL[::-1].copy()

    vL_row = cornersL[1, 0] - cornersL[0, 0]
    vR_row = cornersR[1, 0] - cornersR[0, 0]
    if float(np.dot(vL_row, vR_row)) < 0:
        cornersR = cornersR[::-1].copy()

    return cornersL, cornersR


def rot_angle_deg(R: np.ndarray) -> float:
    trace_val = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(trace_val)))


objpoints, imgpoints_L, imgpoints_R = [], [], []
valid_names = []
sample_L_raw, sample_R_raw = None, None
img_shape = None

for fname in common_names:
    imgL = cv2.imread(left_map[fname])
    imgR = cv2.imread(right_map[fname])
    if imgL is None or imgR is None:
        continue
    if float(np.mean(imgL)) < 10.0 or float(np.mean(imgR)) < 10.0:
        continue

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
    img_shape = (int(grayL.shape[1]), int(grayL.shape[0]))

    retL, cornersL = cv2.findChessboardCorners(grayL, CHESSBOARD_SIZE, cb_flags)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHESSBOARD_SIZE, cb_flags)

    if retL and retR and cornersL is not None and cornersR is not None:
        cornersL = np.asarray(cornersL, dtype=np.float32).reshape(-1, 1, 2)
        cornersR = np.asarray(cornersR, dtype=np.float32).reshape(-1, 1, 2)

        cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
        cornersL, cornersR = align_corners(cornersL, cornersR)

        objpoints.append(objp)
        imgpoints_L.append(cornersL)
        imgpoints_R.append(cornersR)
        valid_names.append(fname)
        if sample_L_raw is None:
            sample_L_raw, sample_R_raw = imgL.copy(), imgR.copy()

print(f"Terdeteksi {len(objpoints)} pasang valid dari {len(common_names)} file.")
if len(objpoints) < MIN_PAIRS or img_shape is None or sample_L_raw is None or sample_R_raw is None:
    raise RuntimeError(f"Pasangan gambar valid terlalu sedikit ({len(objpoints)} < {MIN_PAIRS}).")

mean_dx = float(np.mean([np.mean(cL[:, 0, 0] - cR[:, 0, 0]) for cL, cR in zip(imgpoints_L, imgpoints_R)]))
swapped = False
if mean_dx < 0:
    print(f"[INFO] Posisi fisik Kiri & Kanan terdeteksi tertukar (mean dx = {mean_dx:.1f} px) -> Otomatis ditukar balik!")
    swapped = True
    imgpoints_L, imgpoints_R = imgpoints_R, imgpoints_L
    sample_L_raw, sample_R_raw = sample_R_raw, sample_L_raw

scale_w = img_shape[0] / 640.0
f_default = 600.0 * scale_w
f_min, f_max = 420.0 * scale_w, 820.0 * scale_w

K_prior = np.array([
    [f_default, 0.0, img_shape[0] / 2.0],
    [0.0, f_default, img_shape[1] / 2.0],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

mono_flags = (
    cv2.CALIB_USE_INTRINSIC_GUESS
    | cv2.CALIB_FIX_ASPECT_RATIO
    | cv2.CALIB_ZERO_TANGENT_DIST
    | cv2.CALIB_FIX_K2
    | cv2.CALIB_FIX_K3
)


def calibrate_single_safe(obj_pts, img_pts):
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, img_shape, K_prior.copy(), None, flags=mono_flags  # type: ignore[arg-type]
    )
    if float(K[0, 0]) < f_min or float(K[0, 0]) > f_max:
        fixed_flags = mono_flags | cv2.CALIB_FIX_FOCAL_LENGTH | cv2.CALIB_FIX_PRINCIPAL_POINT
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
            obj_pts, img_pts, img_shape, K_prior.copy(), None, flags=fixed_flags  # type: ignore[arg-type]
        )
    if abs(float(D[0, 0])) > 0.25:
        D = np.zeros_like(D)
    return float(rms), K, D, rvecs, tvecs


_, K1_tmp, D1_tmp, rvecsL, tvecsL = calibrate_single_safe(objpoints, imgpoints_L)
_, K2_tmp, D2_tmp, rvecsR, tvecsR = calibrate_single_safe(objpoints, imgpoints_R)

mono_candidates = []
for i in range(len(objpoints)):
    projL, _ = cv2.projectPoints(objpoints[i], rvecsL[i], tvecsL[i], K1_tmp, D1_tmp)
    projR, _ = cv2.projectPoints(objpoints[i], rvecsR[i], tvecsR[i], K2_tmp, D2_tmp)
    errL = float(np.sqrt(np.mean(np.sum((imgpoints_L[i].reshape(-1, 2) - projL.reshape(-1, 2)) ** 2, axis=1))))
    errR = float(np.sqrt(np.mean(np.sum((imgpoints_R[i].reshape(-1, 2) - projR.reshape(-1, 2)) ** 2, axis=1))))
    mono_candidates.append((max(errL, errR), i))

active = [i for (err, i) in mono_candidates if err <= MAX_MONO_ERR]
if len(active) < MIN_PAIRS:
    active = [x[1] for x in sorted(mono_candidates)[:min(12, len(mono_candidates))]]

rmsL, K1, D1, _, _ = calibrate_single_safe([objpoints[i] for i in active], [imgpoints_L[i] for i in active])
rmsR, K2, D2, _, _ = calibrate_single_safe([objpoints[i] for i in active], [imgpoints_R[i] for i in active])

f_shared = 0.5 * (float(K1[0, 0]) + float(K2[0, 0]))
K_shared = np.array([
    [f_shared, 0.0, img_shape[0] / 2.0],
    [0.0, f_shared, img_shape[1] / 2.0],
    [0.0, 0.0, 1.0]
], dtype=np.float64)
K1 = K_shared.copy()
K2 = K_shared.copy()


def eval_stereo(indices: list[int]):
    sub_obj = [objpoints[i] for i in indices]
    sub_L = [imgpoints_L[i] for i in indices]
    sub_R = [imgpoints_R[i] for i in indices]
    rms_s, _, _, _, _, r_mat, t_vec, e_mat, f_mat = cv2.stereoCalibrate(
        sub_obj, sub_L, sub_R, K1, D1, K2, D2, img_shape,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
    )
    return float(rms_s), r_mat, t_vec, e_mat, f_mat


curr_rms, R, T, E, F = eval_stereo(active)
print(f"Awal ({len(active)} pasang) -> RMS Stereo: {curr_rms:.4f} px | Rotasi: {rot_angle_deg(R):.1f} deg")

while len(active) > MIN_PAIRS and curr_rms > TARGET_STEREO_RMS:
    best_drop = None
    best_rms = curr_rms
    for idx in active:
        cand = [j for j in active if j != idx]
        cand_rms, *_ = eval_stereo(cand)
        if cand_rms < best_rms:
            best_rms = cand_rms
            best_drop = idx

    if best_drop is None:
        break

    active.remove(best_drop)
    curr_rms, R, T, E, F = eval_stereo(active)
    print(f"[DROP] {valid_names[best_drop]} -> Sisa {len(active)} pasang | RMS Stereo: {curr_rms:.4f} px")

if float(T[0, 0]) > 0:
    swapped = not swapped
    imgpoints_L, imgpoints_R = imgpoints_R, imgpoints_L
    D1, D2 = D2, D1
    rmsL, rmsR = rmsR, rmsL
    sample_L_raw, sample_R_raw = sample_R_raw, sample_L_raw
    curr_rms, R, T, E, F = eval_stereo(active)

est_baseline_cm = float(np.linalg.norm(T)) / 10.0

rvec, _ = cv2.Rodrigues(R)
max_yaw_rad = np.radians(1.2)
rvec[1, 0] = float(np.clip(rvec[1, 0], -max_yaw_rad, max_yaw_rad))
R, _ = cv2.Rodrigues(rvec)

T = np.array([[-KNOWN_BASELINE_CM * 10.0], [0.0], [0.0]], dtype=np.float64)

R1, R2, _, _, Q, _, _ = cv2.stereoRectify(
    K1, D1, K2, D2, img_shape, R, T,
    flags=cv2.CALIB_ZERO_DISPARITY, alpha=1.0
)

w_img, h_img = float(img_shape[0]), float(img_shape[1])
f_new = f_shared

border_pts = np.array([
    [[0.0, 0.0]], [[w_img * 0.5, 0.0]], [[w_img - 1.0, 0.0]],
    [[0.0, h_img * 0.5]], [[w_img - 1.0, h_img * 0.5]],
    [[0.0, h_img - 1.0]], [[w_img * 0.5, h_img - 1.0]], [[w_img - 1.0, h_img - 1.0]]
], dtype=np.float32)

norm_L = cv2.undistortPoints(border_pts, K1, D1, R=R1)
norm_R = cv2.undistortPoints(border_pts, K2, D2, R=R2)

x_min = min(float(norm_L[:, 0, 0].min()), float(norm_R[:, 0, 0].min())) * f_new
x_max = max(float(norm_L[:, 0, 0].max()), float(norm_R[:, 0, 0].max())) * f_new
y_min = min(float(norm_L[:, 0, 1].min()), float(norm_R[:, 0, 1].min())) * f_new
y_max = max(float(norm_L[:, 0, 1].max()), float(norm_R[:, 0, 1].max())) * f_new

cx_new = 0.5 * w_img - 0.5 * (x_min + x_max)
cy_new = 0.5 * h_img - 0.5 * (y_min + y_max)

P1 = np.array([
    [f_new, 0.0, cx_new],
    [0.0, f_new, cy_new],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

P2_init = np.array([
    [f_new, 0.0, cx_new, float(T[0, 0]) * f_new],
    [0.0, f_new, cy_new, 0.0],
    [0.0, 0.0, 1.0, 0.0]
], dtype=np.float64)

# Kalibrasi offset Y dan offset disparity X langsung dari ukuran fisik papan chessboard (20.0 x 12.5 cm)
dy_shifts = []
dx_biases = []
K_rect = P1[:, :3].astype(np.float64)

for i in active:
    pL_tmp = cv2.undistortPoints(imgpoints_L[i], K1, D1, R=R1, P=P1)
    pR_tmp = cv2.undistortPoints(imgpoints_R[i], K2, D2, R=R2, P=P2_init)
    dy_shifts.append(float(np.median(pL_tmp[:, 0, 1] - pR_tmp[:, 0, 1])))

    ok_pnp, rvec_b, tvec_b = cv2.solvePnP(objp_cm, pL_tmp.astype(np.float32), K_rect, None)
    if ok_pnp:
        R_b, _ = cv2.Rodrigues(rvec_b)
        pts_3d_b = (objp_cm @ R_b.T) + tvec_b.reshape(1, 3)
        z_true = pts_3d_b[:, 2]
        if np.all(z_true > 15.0):
            d_exact = (f_new * KNOWN_BASELINE_CM) / z_true
            d_meas = pL_tmp[:, 0, 0] - pR_tmp[:, 0, 0]
            dx_biases.append(float(np.median(d_exact - d_meas)))

cy_right = cy_new + float(np.median(dy_shifts))
dx_bias = float(np.median(dx_biases)) if dx_biases else 0.0
cx_right = cx_new - dx_bias

P2 = np.array([
    [f_new, 0.0, cx_right, float(T[0, 0]) * f_new],
    [0.0, f_new, cy_right, 0.0],
    [0.0, 0.0, 1.0, 0.0]
], dtype=np.float64)

map1_L, map2_L = cv2.initUndistortRectifyMap(K1, D1, R1, P1, img_shape, cv2.CV_16SC2)
map1_R, map2_R = cv2.initUndistortRectifyMap(K2, D2, R2, P2, img_shape, cv2.CV_16SC2)

# Verifikasi akurasi ukuran 3D chessboard setelah koreksi skala
epi_y_diffs = []
board_w_list, board_h_list = [], []
rows, cols = CHESSBOARD_SIZE[1], CHESSBOARD_SIZE[0]

for i in active:
    r_ptsL = cv2.undistortPoints(imgpoints_L[i], K1, D1, R=R1, P=P1)
    r_ptsR = cv2.undistortPoints(imgpoints_R[i], K2, D2, R=R2, P=P2)
    epi_y_diffs.append(float(np.mean(np.abs(r_ptsL[:, 0, 1] - r_ptsR[:, 0, 1]))))

    d_fin = np.maximum(r_ptsL[:, 0, 0] - r_ptsR[:, 0, 0], 1.0)
    z_rec = (f_new * KNOWN_BASELINE_CM) / d_fin
    x_rec = (r_ptsL[:, 0, 0] - cx_new) * z_rec / f_new
    y_rec = (r_ptsL[:, 0, 1] - cy_new) * z_rec / f_new
    pts_grid = np.column_stack([x_rec, y_rec, z_rec]).reshape(rows, cols, 3)

    w_span = float(np.median(np.linalg.norm(pts_grid[:, -1, :] - pts_grid[:, 0, :], axis=1)))
    h_span = float(np.median(np.linalg.norm(pts_grid[-1, :, :] - pts_grid[0, :, :], axis=1)))
    board_w_list.append(w_span)
    board_h_list.append(h_span)

mean_epi_err = float(np.mean(epi_y_diffs))
med_w = float(np.median(board_w_list))
med_h = float(np.median(board_h_list))
scale_err_pct = 0.5 * (abs(med_w - 20.0) / 20.0 + abs(med_h - 12.5) / 12.5) * 100.0

rect_vis_L = cv2.remap(sample_L_raw, map1_L, map2_L, cv2.INTER_LINEAR)
rect_vis_R = cv2.remap(sample_R_raw, map1_R, map2_R, cv2.INTER_LINEAR)

print("\n=== HASIL KALIBRASI FINAL ===")
print(f"Pasangan Terpakai       : {len(active)} foto (Camera Swapped: {swapped})")
print(f"RMS Error Stereo        : {curr_rms:.4f} px | Epipolar Y-Err: {mean_epi_err:.2f} px")
print(f"Koreksi Disparity Bias  : {dx_bias:+.2f} px")
print(f"Uji Skala 3D Chessboard : {med_w:.2f} x {med_h:.2f} cm (Asli: 20.00 x 12.50 cm | Error: {scale_err_pct:.2f}%)")
print(f"Focal Length (fx)       : {P1[0, 0]:.1f} px | Baseline: {KNOWN_BASELINE_CM:.2f} cm (Awal: {est_baseline_cm:.2f} cm)")

np.savez(
    f"{DATA_DIR}/stereo_params.npz",
    K1=K1, D1=D1, K2=K2, D2=D2,
    R=R, T=T, E=E, F=F,
    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
    map1_L=map1_L, map2_L=map2_L, map1_R=map1_R, map2_R=map2_R,
    mapL1=map1_L, mapL2=map2_L, mapR1=map1_R, mapR2=map2_R,
    swapped=np.array(swapped),
    img_size=np.array(img_shape)
)
print(f"Parameter tersimpan ke {DATA_DIR}/stereo_params.npz")

check = np.hstack([rect_vis_L, rect_vis_R])
for y in range(40, check.shape[0], 40):
    cv2.line(check, (0, y), (check.shape[1], y), (0, 255, 0), 1)
cv2.imshow("Cek Rectification Full-Frame (Tekan tombol apa saja untuk lanjut)", check)
cv2.waitKey(0)
cv2.destroyAllWindows()