
# -*- coding: utf-8 -*-
"""BƯỚC 6 - NHẬN DIỆN KHUÔN MẶT VÀ ĐIỂM DANH"""

import os
import csv
import time
from datetime import datetime

import chung as C
import cv2
import numpy as np
import joblib
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.linear_model import LogisticRegression

import thu_anh as T


# ======================== CẤU HÌNH ========================

NGUONG_NGUOI_LA = None
SO_MAT_TOI_DA = 4

LAM_MUOT = 0.75
GIU_MAT = 0.7
GOC_TOI_DA = 50

GIAY_DIEM_DANH = 1.5
PHUT_GIUA_2_LAN = 10

FILE_DIEM_DANH = os.path.join(C.THU_MUC, "diem_danh.csv")


# ======================== NHẬN DIỆN ========================

class NhanDien:

    def __init__(self):
        if not os.path.exists(C.FILE_HOI_QUY_LOGISTIC):
            raise FileNotFoundError("Chưa có mô hình bước 5.")

        goi = joblib.load(C.FILE_HOI_QUY_LOGISTIC)
        self.mo_hinh = goi["mo_hinh"]

        model = getattr(self.mo_hinh, "named_steps", {}).get("model")
        if not isinstance(model, LogisticRegression):
            raise RuntimeError("Mô hình không phải Logistic Regression.")

        if NGUONG_NGUOI_LA is None and "nguong_nguoi_la" not in goi:
            raise RuntimeError("Mô hình chưa có ngưỡng người lạ.")

        self.lop = list(self.mo_hinh.classes_)
        self.nguong = goi["nguong_nguoi_la"] if NGUONG_NGUOI_LA is None else NGUONG_NGUOI_LA
        self.nguoi_diem_danh = set(goi["nguoi_diem_danh"])

        self.theo_doi = []
        self.da_diem_danh = {}
        self.su_kien = []

        print(f"Mô hình: {goi.get('ten_mo_hinh', 'Logistic Regression')}")
        print(f"Ngưỡng người lạ: {self.nguong}")
        print("Danh sách:", ", ".join(sorted(self.nguoi_diem_danh)))

    def du_doan(self, raw, d5):
        anh = C.mat_xam_chuan(raw, d5)
        return self.mo_hinh.predict_proba(C.vector_hoa(anh[None]))[0]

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
                i = int(np.argmin(kc))

                if kc[i] <= mat["co"] * 0.6:
                    cu = con_lai.pop(i)

            xs = mat["xs"]

            if xs is not None and cu is not None and cu["xs"] is not None:
                xs = LAM_MUOT * cu["xs"] + (1 - LAM_MUOT) * xs

            ten = "?"
            if xs is not None:
                i = int(np.argmax(xs))
                ten = (
                    self.lop[i]
                    if xs[i] >= self.nguong
                    and self.lop[i] in self.nguoi_diem_danh
                    else "Nguoi la"
                )

            tu_luc = bay_gio
            if cu is not None and cu["ten"] == ten and cu["tu_luc"] is not None:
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

    def diem_danh(self, mat, bay_gio):
        ten = mat["ten"]

        if (
            mat["tu_luc"] is None
            or ten in ("?", "Nguoi la")
            or bay_gio - mat["tu_luc"] < GIAY_DIEM_DANH
            or bay_gio - self.da_diem_danh.get(ten, -1e9) < PHUT_GIUA_2_LAN * 60
        ):
            return

        luc = datetime.now()
        xs = float(mat["xs"].max())

        os.makedirs(os.path.dirname(FILE_DIEM_DANH) or ".", exist_ok=True)
        tao_moi = not os.path.exists(FILE_DIEM_DANH)

        with open(FILE_DIEM_DANH, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)

            if tao_moi:
                writer.writerow(["thoi_gian", "ten", "xac_suat"])

            writer.writerow([luc.strftime("%Y-%m-%d %H:%M:%S"), ten, round(xs, 3)])

        self.da_diem_danh[ten] = bay_gio
        self.su_kien = [f"{luc:%H:%M:%S}  {ten}"] + self.su_kien[:4]

        print(f"ĐIỂM DANH: {ten} | {luc:%H:%M:%S} | {xs:.2f}")

    def xu_ly(self, raw, ket_qua_mediapipe):
        h, w = raw.shape[:2]
        cac_mat = []

        for landmarks in ket_qua_mediapipe.face_landmarks:
            info = T.trich_thong_tin(landmarks, None, w, h)
            if info is None:
                continue

            x1, y1, x2, y2 = info["khung"]
            nghieng = (
                abs(info["yaw"]) > GOC_TOI_DA
                or abs(info["pitch"]) > GOC_TOI_DA
            )

            cac_mat.append({
                "khung": info["khung"],
                "tam": np.array([(x1 + x2) / 2, (y1 + y2) / 2]),
                "co": max(x2 - x1, y2 - y1),
                "xs": None if nghieng else self.du_doan(raw, info["d5"])
            })

        bay_gio = time.time()
        cac_mat = self.ghep_theo_doi(cac_mat, bay_gio)

        for mat in cac_mat:
            self.diem_danh(mat, bay_gio)

        return cac_mat


# ======================== MEDIAPIPE ========================

def tao_bo_tim_mat():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_buffer=T.tai_model()
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=SO_MAT_TOI_DA,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    return vision.FaceLandmarker.create_from_options(options)


# ======================== API CHO SERVER ========================

def xu_ly_khung(frame, xoay, nd, lm, ts, fps=0.0):
    if frame is None:
        raise ValueError("Frame đầu vào rỗng.")

    raw = T.chuan_bi_khung(frame, xoay)
    if raw is None or raw.size == 0:
        raise ValueError("Không thể xử lý frame.")

    h, w = raw.shape[:2]
    scale = min(1.0, T.XU_LY_CAO / h)

    small = cv2.resize(
        raw,
        (max(1, int(w * scale)), max(1, int(h * scale)))
    )

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    ket_qua = lm.detect_for_video(image, int(ts))
    faces = nd.xu_ly(raw, ket_qua)

    return raw, faces


if __name__ == "__main__":
    print("Module nhận diện khuôn mặt dành cho server.py.")
