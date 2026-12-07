import cv2
import numpy as np
import os
import time
import glob
import threading

# ================= KONFIGURASI =================
DATA_DIR = "dataset_stereo"
DIR_LEFT = f"{DATA_DIR}/calib_left"
DIR_RIGHT = f"{DATA_DIR}/calib_right"

CAM_LEFT_ID = 2
CAM_RIGHT_ID = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAM_FPS = 30
FPS_RECORD = 20.0

CHESSBOARD_SIZE = (9, 6)    # Jumlah inner corners
AUTO_INTERVAL_SEC = 5.0     # Jeda otomatis antar-foto (detik)
# ===============================================

os.makedirs(DIR_LEFT, exist_ok=True)
os.makedirs(DIR_RIGHT, exist_ok=True)


class ThreadedCamera:
    def __init__(self, cam_id: int) -> None:
        self.cam_id = cam_id
        self.cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(cam_id)

        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera index {cam_id} gagal dibuka.")

        fourcc_mjpg = cv2.VideoWriter_fourcc(*"MJPG")  # type: ignore[attr-defined]
        self.cap.set(cv2.CAP_PROP_FOURCC, fourcc_mjpg)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.ret = False
        self.frame: np.ndarray | None = None
        self.timestamp = 0.0
        self.stopped = False

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self) -> None:
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.002)
                continue
            now = time.time()
            with self.lock:
                self.ret = ret
                self.frame = frame
                self.timestamp = now

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        with self.lock:
            if self.frame is None:
                return False, None, 0.0
            return self.ret, self.frame.copy(), self.timestamp

    def stop(self) -> None:
        self.stopped = True
        self.thread.join()
        self.cap.release()


def open_stereo_pair(left_id: int, right_id: int) -> tuple[ThreadedCamera, ThreadedCamera]:
    try:
        return ThreadedCamera(left_id), ThreadedCamera(right_id)
    except RuntimeError:
        found = []
        for idx in range(6):
            test_cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                if ret:
                    found.append(idx)
            test_cap.release()
        if len(found) < 2:
            raise RuntimeError(f"Kamera stereo tidak ditemukan (terdeteksi: {found}). Cek kabel USB.")
        print(f"Auto-detect kamera -> Kiri: index {found[0]} | Kanan: index {found[1]}")
        return ThreadedCamera(found[0]), ThreadedCamera(found[1])


def detect_board_fast(gray: np.ndarray) -> tuple[bool, np.ndarray | None]:
    small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    ret, corners = cv2.findChessboardCorners(small, CHESSBOARD_SIZE, flags)
    if ret and corners is not None:
        return True, corners * 2.0
    return False, None


camL, camR = open_stereo_pair(CAM_LEFT_ID, CAM_RIGHT_ID)

existing_files = sorted(glob.glob(f"{DIR_LEFT}/calib_*.png"))
calib_count = len(existing_files)

auto_capture = False
next_capture_time = 0.0
flash_until = 0.0

recording = False
writerL = None
writerR = None
last_rec_time = 0.0
rec_interval = 1.0 / FPS_RECORD

print("=== KONTROL CAPTURE STEREO ===")
print("[A] : Mulai / Stop AUTO-CAPTURE tiap 5 detik")
print("[C] : Jepret kalibrasi manual 1x")
print("[B] : Simpan foto Background (bg_left & bg_right)")
print("[R] : Mulai / Stop rekam video (video_left & video_right)")
print("[Q] : Keluar")

try:
    while True:
        retL, frameL, tsL = camL.read()
        retR, frameR, tsR = camR.read()

        if not retL or not retR or frameL is None or frameR is None:
            time.sleep(0.005)
            continue

        now = time.time()
        sync_diff_ms = abs(tsL - tsR) * 1000.0

        if recording and writerL is not None and writerR is not None:
            if (now - last_rec_time) >= rec_interval:
                writerL.write(frameL)
                writerR.write(frameR)
                last_rec_time = now

        visL = frameL.copy()
        visR = frameR.copy()

        okL, okR = False, False
        if auto_capture and not recording:
            grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
            grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)
            okL, cornersL = detect_board_fast(grayL)
            okR, cornersR = detect_board_fast(grayR)

            if okL and cornersL is not None:
                cv2.drawChessboardCorners(visL, CHESSBOARD_SIZE, cornersL, True)
            if okR and cornersR is not None:
                cv2.drawChessboardCorners(visR, CHESSBOARD_SIZE, cornersR, True)

        status_auto = "AUTO: OFF (Tekan A mulai)"
        status_color = (200, 200, 200)

        if auto_capture:
            remaining = next_capture_time - now
            if remaining > 0:
                if remaining <= 1.5:
                    status_auto = f"TAHAN DIAM! Jepret {remaining:.1f} dtk..."
                    status_color = (0, 0, 255)
                else:
                    status_auto = f"AUTO ON | Pindah posisi -> {remaining:.1f} dtk"
                    status_color = (0, 255, 255)
            else:
                if okL and okR:
                    fname = f"calib_{calib_count:02d}.png"
                    cv2.imwrite(f"{DIR_LEFT}/{fname}", frameL)
                    cv2.imwrite(f"{DIR_RIGHT}/{fname}", frameR)
                    calib_count += 1
                    next_capture_time = now + AUTO_INTERVAL_SEC
                    flash_until = now + 0.15
                    print(f"\a[AUTO SAVED] {fname} (Total: {calib_count} pasang | Sync: {sync_diff_ms:.1f} ms)")
                    status_auto = f"TERSIMPAN #{calib_count}! Geser papan..."
                    status_color = (0, 255, 0)
                else:
                    status_auto = "WAKTU HABIS - Papan 9x6 belum terbaca di 2 kamera!"
                    status_color = (0, 140, 255)

        preview = np.hstack([visL, visR])

        if now < flash_until:
            preview = cv2.addWeighted(preview, 0.4, np.full_like(preview, 255), 0.6, 0)

        cv2.rectangle(preview, (0, 0), (preview.shape[1], 72), (0, 0, 0), -1)
        cv2.putText(preview, f"{status_auto} | Foto: {calib_count} | Sync: {sync_diff_ms:.0f}ms",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, status_color, 2)

        rec_txt = "REC ● MEREKAM (Tekan R stop)" if recording else "[A] Auto 5s | [C] Jepret | [B] BG | [R] Rec | [Q] Quit"
        rec_col = (0, 0, 255) if recording else (220, 220, 220)
        cv2.putText(preview, rec_txt, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.60, rec_col, 2)

        cv2.imshow("Stereo Capture (Kiri | Kanan)", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        elif key == ord("a"):
            auto_capture = not auto_capture
            if auto_capture:
                next_capture_time = time.time() + AUTO_INTERVAL_SEC
                print(f"Mode Auto-Capture AKTIF (setiap {AUTO_INTERVAL_SEC:.0f} detik).")
            else:
                print("Mode Auto-Capture BERHENTI.")

        elif key == ord("c"):
            fname = f"calib_{calib_count:02d}.png"
            cv2.imwrite(f"{DIR_LEFT}/{fname}", frameL)
            cv2.imwrite(f"{DIR_RIGHT}/{fname}", frameR)
            calib_count += 1
            flash_until = time.time() + 0.15
            print(f"\a[MANUAL SAVED] {fname} (Total: {calib_count} pasang | Sync: {sync_diff_ms:.1f} ms)")

        elif key == ord("b"):
            cv2.imwrite(f"{DATA_DIR}/bg_left.png", frameL)
            cv2.imwrite(f"{DATA_DIR}/bg_right.png", frameR)
            flash_until = time.time() + 0.15
            print("\a[SAVED] Background bg_left.png & bg_right.png tersimpan!")

        elif key == ord("r"):
            if not recording:
                fourcc_vid = cv2.VideoWriter_fourcc(*"XVID")  # type: ignore[attr-defined]
                writerL = cv2.VideoWriter(f"{DATA_DIR}/video_left.avi", fourcc_vid, FPS_RECORD, (FRAME_WIDTH, FRAME_HEIGHT))
                writerR = cv2.VideoWriter(f"{DATA_DIR}/video_right.avi", fourcc_vid, FPS_RECORD, (FRAME_WIDTH, FRAME_HEIGHT))
                recording = True
                last_rec_time = 0.0
                print("[REC START] Merekam video_left.avi & video_right.avi...")
            else:
                recording = False
                if writerL is not None:
                    writerL.release()
                if writerR is not None:
                    writerR.release()
                print("[REC STOP] Video berhasil disimpan.")

finally:
    if writerL is not None:
        writerL.release()
    if writerR is not None:
        writerR.release()
    camL.stop()
    camR.stop()
    cv2.destroyAllWindows()