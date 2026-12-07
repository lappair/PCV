import cv2
import numpy as np

# ================= KONFIGURASI =================
DATA_DIR = "dataset_stereo"
PARAMS_FILE = f"{DATA_DIR}/stereo_params.npz"
BG_LEFT = f"{DATA_DIR}/bg_left.png"
BG_RIGHT = f"{DATA_DIR}/bg_right.png"
VID_LEFT = f"{DATA_DIR}/video_left.avi"
VID_RIGHT = f"{DATA_DIR}/video_right.avi"

BASELINE_CM = 11.0      # Jarak fisik antar-lensa kamera (cm)
MIN_DISP = -16
NUM_DISP = 176
MIN_Z_CM = 40.0
MAX_Z_CM = 450.0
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

print(f"Parameter aktif -> fx: {fx:.1f} px | Baseline: {BASELINE_CM:.2f} cm | Swapped: {swapped}")

bgL_raw = cv2.imread(BG_LEFT)
bgR_raw = cv2.imread(BG_RIGHT)
if bgL_raw is None or bgR_raw is None:
    raise FileNotFoundError("bg_left.png atau bg_right.png tidak ditemukan!")

if swapped:
    bgL_raw, bgR_raw = bgR_raw, bgL_raw

bgL_rect = cv2.remap(bgL_raw, map1_L, map2_L, cv2.INTER_LINEAR)
bgL_blur = cv2.GaussianBlur(bgL_rect, (7, 7), 0)
bgL_lab = cv2.cvtColor(bgL_blur, cv2.COLOR_BGR2LAB).astype(np.float32)

stereo = cv2.StereoSGBM_create(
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

capL = cv2.VideoCapture(VID_LEFT)
capR = cv2.VideoCapture(VID_RIGHT)
if not capL.isOpened() or not capR.isOpened():
    raise FileNotFoundError("video_left.avi atau video_right.avi gagal dibuka!")

manual_person_roi = None
manual_obj_roi = None
paused = False

history_z = []
history_person_h = []
history_h_px = []
history_obj_dims = []


def detect_object_mask(frame_bgr: np.ndarray, person_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    obj_mask = np.zeros_like(person_mask)

    if manual_obj_roi is not None:
        rx, ry, rw, rh = manual_obj_roi
        obj_mask[ry:ry + rh, rx:rx + rw] = 255
        return obj_mask

    roi_x1 = x + int(0.15 * w)
    roi_x2 = x + int(0.85 * w)
    roi_y1 = y + int(0.20 * h)
    roi_y2 = y + int(0.70 * h)
    if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
        return obj_mask

    roi_bgr = frame_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
    roi_pmask = person_mask[roi_y1:roi_y2, roi_x1:roi_x2]
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    valid_pixels = roi_lab[roi_pmask > 0]
    if len(valid_pixels) < 50:
        return obj_mask

    shirt_color = np.median(valid_pixels, axis=0)
    color_dist = np.linalg.norm(roi_lab - shirt_color, axis=2)
    diff_mask = ((color_dist > 18.0) & (roi_pmask > 0)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, kernel)
    diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 250:
            temp = np.zeros_like(diff_mask)
            cv2.drawContours(temp, [largest], -1, 255, -1)
            obj_mask[roi_y1:roi_y2, roi_x1:roi_x2] = temp

    return obj_mask


def estimate_box_3d_dims(pts_cm: np.ndarray) -> tuple[float, float, float] | None:
    if len(pts_cm) < 25:
        return None
    mean = np.mean(pts_cm, axis=0)
    centered = pts_cm - mean
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvecs = eigvecs[:, np.argsort(eigvals)[::-1]]
    projected = centered @ eigvecs

    p_low = np.percentile(projected, 5, axis=0)
    p_high = np.percentile(projected, 95, axis=0)
    dims_cm = np.sort(p_high - p_low)[::-1]
    return float(dims_cm[0]), float(dims_cm[1]), float(dims_cm[2])


print("Kontrol: [SPACE] Pause | [P] Pilih kotak badan | [S] Pilih kotak objek | [R] Reset | [Q] Keluar")

rectL = None
rectR = None
erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
vert_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 23))
pad_left = NUM_DISP + abs(MIN_DISP)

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

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    grayL_pad = cv2.copyMakeBorder(grayL, 0, 0, pad_left, 0, cv2.BORDER_REPLICATE)
    grayR_pad = cv2.copyMakeBorder(grayR, 0, 0, pad_left, 0, cv2.BORDER_REPLICATE)
    disp_pad = stereo.compute(grayL_pad, grayR_pad).astype(np.float32) / 16.0
    disp = disp_pad[:, pad_left:]

    depth_cm = np.zeros_like(disp)
    valid_d = disp > 2.0
    depth_cm[valid_d] = (fx * BASELINE_CM) / disp[valid_d]

    blurL = cv2.GaussianBlur(rectL, (7, 7), 0)
    blurL_lab = cv2.cvtColor(blurL, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Kompensasi pergeseran auto-exposure pada channel L agar background tidak bocor
    l_shift = float(np.median(blurL_lab[:, :, 0] - bgL_lab[:, :, 0]))
    blurL_lab[:, :, 0] -= l_shift
    diff_lab = np.linalg.norm(blurL_lab - bgL_lab, axis=2)

    fg_mask = (diff_lab > 22.0).astype(np.uint8) * 255
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, vert_close_kernel)

    vis = rectL.copy()
    person_mask = np.zeros_like(fg_mask)
    bbox_person = None

    if manual_person_roi is not None:
        px, py, pw, ph = manual_person_roi
        person_mask[py:py + ph, px:px + pw] = 255
        bbox_person = (px, py, pw, ph)
    else:
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_cnts = [c for c in contours if cv2.contourArea(c) > 1200]
        if valid_cnts:
            main_cnt = max(valid_cnts, key=cv2.contourArea)
            mx, my, mw, mh = cv2.boundingRect(main_cnt)
            merged = [main_cnt]
            for c in valid_cnts:
                cx_c, cy_c, cw_c, ch_c = cv2.boundingRect(c)
                if abs((cx_c + cw_c / 2) - (mx + mw / 2)) < mw * 0.65:
                    merged.append(c)
            all_pts = np.vstack(merged)
            cv2.drawContours(person_mask, merged, -1, 255, -1)
            bbox_person = cv2.boundingRect(all_pts)

    z_person_cm = None
    person_h_cm = None
    med_disp_person = None
    obj_dims = None

    if bbox_person is not None:
        x, y, w, h = bbox_person
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

        core_mask = cv2.erode(person_mask, erode_kernel, iterations=1)
        if cv2.countNonZero(core_mask) < 80:
            core_mask = person_mask

        valid_p = (core_mask > 0) & (depth_cm >= MIN_Z_CM) & (depth_cm <= MAX_Z_CM)
        z_vals = depth_cm[valid_p]
        if len(z_vals) > 30:
            z_person_cm = float(np.median(z_vals))
            med_disp_person = float(np.median(disp[valid_p]))
            person_h_cm = (h * z_person_cm) / fy
            history_z.append(z_person_cm)
            history_person_h.append(person_h_cm)
            history_h_px.append(h)

        obj_mask = detect_object_mask(rectL, person_mask, (x, y, w, h))
        obj_cnts, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if obj_cnts:
            oc = max(obj_cnts, key=cv2.contourArea)
            rect_box = cv2.minAreaRect(oc)
            box_pts = cv2.boxPoints(rect_box).astype(np.int32)
            cv2.drawContours(vis, [box_pts], 0, (0, 165, 255), 2)

            valid_o = (obj_mask > 0) & (depth_cm >= MIN_Z_CM) & (depth_cm <= MAX_Z_CM)
            v_idx, u_idx = np.where(valid_o)
            if len(u_idx) > 25:
                z_obj = depth_cm[v_idx, u_idx]
                x_obj = (u_idx - cx) * z_obj / fx
                y_obj = (v_idx - cy) * z_obj / fy
                pts_obj_cm = np.column_stack([x_obj, y_obj, z_obj])
                obj_dims = estimate_box_3d_dims(pts_obj_cm)
                if obj_dims is not None:
                    history_obj_dims.append(obj_dims)

    cv2.rectangle(vis, (10, 10), (575, 118), (0, 0, 0), -1)
    if z_person_cm is not None and med_disp_person is not None:
        txt_z = f"Jarak Subjek (Z) : {z_person_cm:.1f} cm (disp: {med_disp_person:.1f} px)"
    else:
        txt_z = "Jarak Subjek (Z) : - (tekan P utk pilih badan)"

    if person_h_cm is not None and bbox_person is not None:
        txt_h = f"Tinggi Terukur   : {person_h_cm:.1f} cm (kotak: {bbox_person[2]}x{bbox_person[3]} px)"
    else:
        txt_h = "Tinggi Terukur   : -"

    txt_o = (
        f"Objek (P x L x T): {obj_dims[0]:.1f} x {obj_dims[1]:.1f} x {obj_dims[2]:.1f} cm"
        if obj_dims else "Objek (P x L x T): - (tekan S utk pilih objek)"
    )
    cv2.putText(vis, txt_z, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
    cv2.putText(vis, txt_h, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 2)
    cv2.putText(vis, txt_o, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 165, 255), 2)

    cv2.imshow("Pengukuran Stereo (Rectified)", vis)

    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        paused = not paused
    elif key == ord('p'):
        roi = cv2.selectROI("Pilih Kotak Badan (Enter/Space untuk OK)", rectL, fromCenter=False)
        cv2.destroyWindow("Pilih Kotak Badan (Enter/Space untuk OK)")
        if roi[2] > 0 and roi[3] > 0:
            manual_person_roi = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            history_z.clear()
            history_person_h.clear()
            history_h_px.clear()
    elif key == ord('s'):
        roi = cv2.selectROI("Pilih Kotak Objek (Enter/Space untuk OK)", rectL, fromCenter=False)
        cv2.destroyWindow("Pilih Kotak Objek (Enter/Space untuk OK)")
        if roi[2] > 0 and roi[3] > 0:
            manual_obj_roi = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            history_obj_dims.clear()
    elif key == ord('r'):
        manual_person_roi = None
        manual_obj_roi = None
        history_z.clear()
        history_person_h.clear()
        history_h_px.clear()
        history_obj_dims.clear()

capL.release()
capR.release()
cv2.destroyAllWindows()

print("\n=== RANGKUMAN HASIL PENGUKURAN STEREO (MEDIAN VIDEO) ===")
if history_z:
    print(f"Jarak Berdiri (Z) : {np.median(history_z):.2f} cm")
if history_person_h:
    print(f"Tinggi Subjek     : {np.median(history_person_h):.2f} cm (tinggi kotak: {np.median(history_h_px):.0f} px)")
if history_obj_dims:
    med_obj = np.median(np.array(history_obj_dims), axis=0)
    print(f"Dimensi Objek     : {med_obj[0]:.2f} x {med_obj[1]:.2f} x {med_obj[2]:.2f} cm")