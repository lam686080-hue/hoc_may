
import os
import csv
import time
from datetime import datetime

import cv2
import numpy as np
import joblib
import mediapipe as mp

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.linear_model import LogisticRegression

import chung as C
import thu_anh as T


# CẤU HÌNH
SO_MAT_TOI_DA = 4
NGUONG_NGUOI_LA = None

LAM_MUOT = 0.75
GIU_MAT = 0.7
GOC_TOI_DA = 50

GIAY_DIEM_DANH = 1.5
PHUT_GIUA_2_LAN = 10

FILE_DIEM_DANH = os.path.join(C.THU_MUC, "diem_danh.csv")


# 1. KHỞI TẠO NHẬN DIỆN
class NhanDien:

    def __init__(self):

        goi = joblib.load(C.FILE_HOI_QUY_LOGISTIC)

        self.mo_hinh = goi["mo_hinh"]
        self.lop = list(self.mo_hinh.classes_)

        model = getattr(self.mo_hinh, "named_steps", {}).get("model")

        if not isinstance(model, LogisticRegression):
            raise RuntimeError("Mô hình không phải Logistic Regression.")

        self.nguong = (
            goi["nguong_nguoi_la"]
            if NGUONG_NGUOI_LA is None
            else NGUONG_NGUOI_LA
        )

        self.nguoi_diem_danh = set(goi["nguoi_diem_danh"])

        self.theo_doi = []
        self.da_diem_danh = {}
        self.su_kien = []

        print("Ngưỡng:", self.nguong)
        print("Danh sách:", self.nguoi_diem_danh)

    # 2. DỰ ĐOÁN DANH TÍNH
    def du_doan(self, raw, d5):

        anh = C.mat_xam_chuan(raw, d5)
        X = C.vector_hoa(anh[None])

        return self.mo_hinh.predict_proba(X)[0]

    # 3. THEO DÕI KHUÔN MẶT
    def ghep_theo_doi(self, cac_mat, bay_gio):

        con_lai = [
            m for m in self.theo_doi
            if bay_gio - m["lan_cuoi"] < GIU_MAT
        ]

        moi = []

        for mat in cac_mat:

            cu = None

            if con_lai:
                kc = [
                    np.linalg.norm(m["tam"] - mat["tam"])
                    for m in con_lai
                ]

                i = np.argmin(kc)

                if kc[i] <= mat["co"] * 0.6:
                    cu = con_lai.pop(i)

            xs = mat["xs"]

            # Làm mượt xác suất
            if xs is not None and cu is not None and cu["xs"] is not None:
                xs = LAM_MUOT * cu["xs"] + (1 - LAM_MUOT) * xs

            ten = "Nguoi la"

            if xs is not None:
                i = np.argmax(xs)

                if xs[i] >= self.nguong:
                    if self.lop[i] in self.nguoi_diem_danh:
                        ten = self.lop[i]

            tu_luc = bay_gio

            if cu is not None and cu["ten"] == ten:
                tu_luc = cu["tu_luc"]

            moi.append({
                **mat,
                "xs": xs,
                "ten": ten,
                "tu_luc": tu_luc,
                "lan_cuoi": bay_gio
            })

        for mat in con_lai:
            mat["tu_luc"] = None

        self.theo_doi = moi + con_lai

        return self.theo_doi

    # 4. ĐIỂM DANH
    def diem_danh(self, mat, bay_gio):

        ten = mat["ten"]

        if ten in ("?", "Nguoi la"):
            return

        if mat["tu_luc"] is None:
            return

        if bay_gio - mat["tu_luc"] < GIAY_DIEM_DANH:
            return

        if bay_gio - self.da_diem_danh.get(ten, -1e9) < PHUT_GIUA_2_LAN * 60:
            return

        luc = datetime.now()
        xs = float(mat["xs"].max())

        os.makedirs(os.path.dirname(FILE_DIEM_DANH) or ".", exist_ok=True)

        tao_moi = not os.path.exists(FILE_DIEM_DANH)

        with open(FILE_DIEM_DANH, "a", newline="", encoding="utf-8-sig") as f:

            writer = csv.writer(f)

            if tao_moi:
                writer.writerow(["thoi_gian", "ten", "xac_suat"])

            writer.writerow([
                luc.strftime("%Y-%m-%d %H:%M:%S"),
                ten,
                round(xs, 3)
            ])

        self.da_diem_danh[ten] = bay_gio
        self.su_kien = [f"{luc:%H:%M:%S} {ten}"] + self.su_kien[:4]

        print("ĐIỂM DANH:", ten, luc.strftime("%H:%M:%S"))

    # 5. XỬ LÝ CÁC KHUÔN MẶT
    def xu_ly(self, raw, ket_qua):

        h, w = raw.shape[:2]
        cac_mat = []

        for landmarks in ket_qua.face_landmarks:

            info = T.trich_thong_tin(landmarks, None, w, h)

            if info is None:
                continue

            x1, y1, x2, y2 = info["khung"]

            nghieng = (
                abs(info["yaw"]) > GOC_TOI_DA
                or abs(info["pitch"]) > GOC_TOI_DA
            )

            xs = None if nghieng else self.du_doan(raw, info["d5"])

            cac_mat.append({
                "khung": info["khung"],
                "tam": np.array([(x1 + x2) / 2, (y1 + y2) / 2]),
                "co": max(x2 - x1, y2 - y1),
                "xs": xs
            })

        bay_gio = time.time()

        faces = self.ghep_theo_doi(cac_mat, bay_gio)

        for mat in faces:
            self.diem_danh(mat, bay_gio)

        return faces


# 6. KHỞI TẠO MEDIAPIPE
def tao_bo_tim_mat():

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_buffer=T.tai_model()
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=SO_MAT_TOI_DA
    )

    return vision.FaceLandmarker.create_from_options(options)


# 7. XỬ LÝ KHUNG HÌNH CAMERA
def xu_ly_khung(frame, xoay, nd, lm, ts, fps=0.0):

    if frame is None:
        raise ValueError("Frame rỗng.")

    raw = T.chuan_bi_khung(frame, xoay)

    h, w = raw.shape[:2]

    scale = min(1.0, T.XU_LY_CAO / h)

    small = cv2.resize(
        raw,
        (max(1, int(w * scale)), max(1, int(h * scale)))
    )

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    ket_qua = lm.detect_for_video(image, int(ts))

    faces = nd.xu_ly(raw, ket_qua)

    return raw, faces


if __name__ == "__main__":
    print("Module nhận diện khuôn mặt - Bước 6")
