import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sklearn
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THU_MUC = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(THU_MUC, "dataset")
THU_MUC_TU_THU = os.path.join(DATASET, "mat_xam_100")
KET_QUA = os.path.join(THU_MUC, "ket_qua")
MO_HINH = os.path.join(THU_MUC, "mo_hinh")

FILE_ANH = os.path.join(DATASET, "du_lieu_anh.npz")
FILE_DANH_SACH = os.path.join(DATASET, "danh_sach.csv")
FILE_HOI_QUY_LOGISTIC = os.path.join(MO_HINH, "hoi_quy_logistic.joblib")
FILE_KET_QUA_CV = os.path.join(KET_QUA, "3_ket_qua_cv.csv")
FILE_DU_DOAN = os.path.join(KET_QUA, "du_doan.npz")

KICH_THUOC = 100
LAM_MO = 1.0
CLAHE_CLIP = 2.0
CLAHE_LUOI = 8
RANDOM_STATE = 42
TEN_TU_THE = {"thang": "Nhìn thẳng", "trai": "Quay trái", "phai": "Quay phải",
              "len": "Ngẩng lên", "xuong": "Cúi xuống"}

_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_LUOI, CLAHE_LUOI))
plt.rcParams["font.family"] = "DejaVu Sans"


def tien_xu_ly(anh_xam):
    anh = cv2.GaussianBlur(anh_xam, (0, 0), LAM_MO)
    return _clahe.apply(anh)


def mat_xam_chuan(anh, d5):
    from thu_anh import can_chinh_mat
    mat = can_chinh_mat(anh, d5, KICH_THUOC)
    return tien_xu_ly(cv2.cvtColor(mat, cv2.COLOR_BGR2GRAY))


def vector_hoa(cac_anh):
    return cac_anh.reshape(len(cac_anh), -1).astype(np.float32)


_hog = cv2.HOGDescriptor((KICH_THUOC, KICH_THUOC), (20, 20), (10, 10), (10, 10), 9)


def trich_hog(X):
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[None, :]
    out = np.empty((len(X), _hog.getDescriptorSize()), dtype=np.float32)
    for i, hang in enumerate(X):
        anh = np.clip(hang, 0, 255).astype(np.uint8).reshape(KICH_THUOC, KICH_THUOC)
        out[i] = _hog.compute(anh).ravel()
    return out

def doc_du_lieu():
    if not (os.path.exists(FILE_ANH) and os.path.exists(FILE_DANH_SACH)):
        raise SystemExit("Chưa có dữ liệu. Chạy buoc1_chuan_bi_du_lieu.py trước.")
    anh = np.load(FILE_ANH)["anh"]
    df = pd.read_csv(FILE_DANH_SACH, dtype={"file": str, "ten": str, "tu_the": str}).fillna("")
    if len(df) != len(anh):
        raise SystemExit("dataset/danh_sach.csv không khớp du_lieu_anh.npz. Chạy lại từ bước 1.")
    return vector_hoa(anh), df


def doc_nguoi_la(nhom):
    with np.load(FILE_ANH) as data:
        if nhom not in data:
            return np.empty((0, KICH_THUOC * KICH_THUOC), np.float32), np.array([], dtype=str), np.array([], dtype=str)
        mat = data[nhom]
        X = vector_hoa(mat) if len(mat) else np.empty((0, KICH_THUOC * KICH_THUOC), np.float32)
        return X, data[nhom + "_file"], data[nhom + "_status"]


def doc_anh_xam(duong_dan):
    try:
        du_lieu = np.fromfile(duong_dan, dtype=np.uint8)
        return cv2.imdecode(du_lieu, cv2.IMREAD_GRAYSCALE) if du_lieu.size else None
    except (OSError, cv2.error):
        return None


def luu_hinh(ten):
    os.makedirs(KET_QUA, exist_ok=True)
    p = os.path.join(KET_QUA, ten)
    plt.tight_layout()
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close("all")
    print("    -> " + os.path.relpath(p, THU_MUC))


def rut_gon(ten):
    ten = str(ten)
    if len(ten) <= 15:
        return ten.replace("_", " ")
    p = ten.split("_")
    return " ".join([x[0] + "." for x in p[:-1]] + [p[-1]])


def ve_luoi_anh(X, dong1, dong2, dung, ten_file, tieu_de, cot=8):
    hang = int(np.ceil(len(X) / cot))
    fig, ax = plt.subplots(hang, cot, figsize=(1.8 * cot, 2.55 * hang), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, x, d1, d2, ok in zip(ax.ravel(), X, dong1, dong2, dung):
        a.imshow(np.asarray(x).reshape(KICH_THUOC, KICH_THUOC), cmap="gray", vmin=0, vmax=255)
        a.add_patch(plt.Rectangle((0, 0), KICH_THUOC - 1, KICH_THUOC - 1, fill=False, lw=3,
                                  ec="limegreen" if ok else "red"))
        a.set_title(f"{d1}\n{d2}", fontsize=7.5, pad=4, color="green" if ok else "red")
    plt.suptitle(tieu_de, y=1.01)
    luu_hinh(ten_file)
