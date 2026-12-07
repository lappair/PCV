import cv2
import numpy as np

# ================= KONFIGURASI =================
DATA_DIR = "dataset_stereo"
PARAMS_FILE = f"{DATA_DIR}/stereo_params.npz"
DEFAULT_Z_CM = 220.0
# ===============================================

raw_z = input(f"Masukkan jarak berdiri manual dari meteran (cm) [Enter = {DEFAULT_Z_CM:.0f}]: ").strip()
REF_DISTANCE_CM = float(raw_z) if raw_z else DEFAULT_Z_CM

params = np.load(PARAMS_FILE)
K1 = params["K1"].astype(np.float64)
D1 = params["D1"].astype(np.float64)
swapped = bool(params["swapped"]) if "swapped" in params else False

BG_PATH = f"{DATA_DIR}/bg_right.png" if swapped else f"{DATA_DIR}/bg_left.png"
VID_PATH = f"{DATA_DIR}/video_right.avi" if swapped else f"{DATA_DIR}/video_left.avi"

fx = float(K1[0, 0])
fy = float(K1[1, 1])

bg_raw = cv2.imread(BG_PATH)
if bg_raw is None:
    raise FileNotFoundError(f"{BG_PATH} tidak ditemukan!")

bg_undist = cv2.undistort(bg_raw, K1, D1)
bg_blur = cv2.GaussianBlur(bg_undist, (7, 7), 0)

cap = cv2.VideoCapture(VID_PATH)
if not cap.isOpened():
    raise FileNotFoundError(f"{VID_PATH} gagal dibuka!")

manual_person_roi = None
manual_obj_roi = None
scale_cm_per_px = None
paused = False

history_person_h = []
history_obj_2d = []


def detect_object_mask(frame_bgr: np.ndarray, person_mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    obj_mask = np.zeros_like(person_mask)

    if manual_obj_roi is not None:
        rx, ry, rw, rh = manual_obj_roi
        obj_mask[ry:ry + rh, rx:rx + rw] = 255
        return obj_mask

    # Fokus ke area dada - perut agar kepala/kaki tidak ikut terdeteksi sebagai objek
    roi_x1 = x + int(0.15 * w)
    roi_x2 = x + int(0.85 * w)
    roi_y1 = y + int(0.22 * h)
    roi_y2 = y + int(0.68 * h)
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


print(f"Mode Mono aktif -> Z_ref: {REF_DISTANCE_CM:.1f} cm | fx: {fx:.1f} px | fy: {fy:.1f} px")
print("Kontrol: [SPACE] Pause | [P] Kotak badan | [S] Kotak objek | [K] Kalibrasi benda acuan | [R] Reset | [Q] Keluar")

frame = None

while True:
    if not paused:
        ret, f_raw = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frame = cv2.undistort(f_raw, K1, D1)

    if frame is None:
        continue

    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    diff_bgr = cv2.absdiff(blur, bg_blur)
    diff_max = np.max(diff_bgr, axis=2)
    _, fg_mask = cv2.threshold(diff_max, 24, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    vis = frame.copy()
    person_h_cm = None
    obj_2d_cm = None

    person_mask = np.zeros_like(fg_mask)
    bbox_person = None

    if manual_person_roi is not None:
        px, py, pw, ph = manual_person_roi
        person_mask[py:py + ph, px:px + pw] = 255
        bbox_person = (px, py, pw, ph)
    else:
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            main_cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(main_cnt) > 1500:
                cv2.drawContours(person_mask, [main_cnt], -1, 255, -1)
                bbox_person = cv2.boundingRect(main_cnt)

    sy = scale_cm_per_px if scale_cm_per_px is not None else (REF_DISTANCE_CM / fy)
    sx = scale_cm_per_px if scale_cm_per_px is not None else (REF_DISTANCE_CM / fx)

    if bbox_person is not None:
        x, y, w, h = bbox_person
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 200, 0), 2)

        person_h_cm = h * sy
        history_person_h.append(person_h_cm)

        obj_mask = detect_object_mask(frame, person_mask, (x, y, w, h))
        obj_cnts, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if obj_cnts:
            oc = max(obj_cnts, key=cv2.contourArea)
            rect_box = cv2.minAreaRect(oc)
            box_pts = cv2.boxPoints(rect_box).astype(np.int32)
            cv2.drawContours(vis, [box_pts], 0, (0, 165, 255), 2)

            w_px, h_px = rect_box[1]
            dim1 = max(w_px * sx, h_px * sy)
            dim2 = min(w_px * sx, h_px * sy)
            obj_2d_cm = (dim1, dim2)
            history_obj_2d.append(obj_2d_cm)

    cv2.rectangle(vis, (10, 10), (540, 115), (0, 0, 0), -1)
    mode_txt = (
        f"Skala Benda Acuan  : {scale_cm_per_px:.4f} cm/px"
        if scale_cm_per_px is not None
        else f"Asumsi Jarak Z_ref : {REF_DISTANCE_CM:.1f} cm (manual)"
    )
    txt_h = f"Tinggi Subjek Mono : {person_h_cm:.1f} cm" if person_h_cm else "Tinggi Subjek Mono : - (tekan P utk pilih badan)"
    txt_o = (
        f"Objek Mono (P x L) : {obj_2d_cm[0]:.1f} x {obj_2d_cm[1]:.1f} cm | Tebal: N/A"
        if obj_2d_cm else "Objek Mono (P x L) : - (tekan S utk pilih objek)"
    )
    cv2.putText(vis, mode_txt, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 200, 200), 2)
    cv2.putText(vis, txt_h, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 200, 0), 2)
    cv2.putText(vis, txt_o, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 165, 255), 2)

    cv2.imshow("Pengukuran Mono (Single Camera)", vis)

    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        paused = not paused
    elif key == ord('p'):
        roi = cv2.selectROI("Pilih Kotak Badan (Enter/Space untuk OK)", frame, fromCenter=False)
        cv2.destroyWindow("Pilih Kotak Badan (Enter/Space untuk OK)")
        if roi[2] > 0 and roi[3] > 0:
            manual_person_roi = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    elif key == ord('s'):
        roi = cv2.selectROI("Pilih Kotak Objek (Enter/Space untuk OK)", frame, fromCenter=False)
        cv2.destroyWindow("Pilih Kotak Objek (Enter/Space untuk OK)")
        if roi[2] > 0 and roi[3] > 0:
            manual_obj_roi = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    elif key == ord('k'):
        roi = cv2.selectROI("Blok Benda Acuan (Enter/Space untuk OK)", frame, fromCenter=False)
        cv2.destroyWindow("Blok Benda Acuan (Enter/Space untuk OK)")
        if roi[2] > 0 and roi[3] > 0:
            real_cm = float(input("Masukkan panjang sisi terpanjang benda acuan (cm): "))
            ref_px = max(float(roi[2]), float(roi[3]))
            scale_cm_per_px = real_cm / ref_px
            print(f"Skala baru terkalibrasi: {scale_cm_per_px:.4f} cm/px")
    elif key == ord('r'):
        manual_person_roi = None
        manual_obj_roi = None
        scale_cm_per_px = None

cap.release()
cv2.destroyAllWindows()

print("\n=== RANGKUMAN HASIL PENGUKURAN MONO (MEDIAN VIDEO) ===")
if history_person_h:
    print(f"Tinggi Subjek (Mono) : {np.median(history_person_h):.2f} cm")
if history_obj_2d:
    med_obj = np.median(np.array(history_obj_2d), axis=0)
    print(f"Dimensi Objek (Mono) : {med_obj[0]:.2f} x {med_obj[1]:.2f} cm (2D saja, tanpa kedalaman Z)")
