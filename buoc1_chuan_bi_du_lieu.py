from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import chung as C
import thu_anh as T
def doc_anh_tu_thu():
    p_loi = Path(C.DATASET) / "kiem_tra" / "bao_cao.csv"
    loi = set()
    if p_loi.exists():
        bc = pd.read_csv(p_loi, encoding="utf-8-sig", dtype=str)
        loi = set(bc.loc[bc["trang_thai"] == "LOI", "file"])
    dong, sai_ten, bi_loai = [], 0, 0
    for p in sorted(Path(C.THU_MUC_TU_THU).glob("*/*.png")):
        ten, goc = p.parent.name, p.stem
        tt = T.thong_tin_ten_anh(ten, goc)
        if tt is None:
            sai_ten += 1
        elif goc in loi:
            bi_loai += 1
        else:
            dong.append({"duong_dan": str(p), "file": goc, "ten": ten, "luot": tt[1], "tu_the": tt[2]})
    if bi_loai:
        print(f"Bỏ qua {bi_loai} ảnh bị đánh dấu LOI")
    if sai_ten:
        print(f"Bỏ qua {sai_ten} file không đúng tên của thu_anh.py")
    return dong

def tien_xu_ly_tat_ca(dong):
    anh, giu = [], []
    for d in dong:
        a = C.doc_anh_xam(d["duong_dan"])
        if a is not None and a.shape == (C.KICH_THUOC, C.KICH_THUOC):
            anh.append(C.tien_xu_ly(a))
            giu.append(d)
    return np.array(anh, dtype=np.uint8), pd.DataFrame(giu)
def doc_mat(path, detector):
    try:
        anh = T.doc_anh(str(path))
    except (cv2.error, OSError):
        anh = None
    if anh is None:
        return "loi_doc", None
    h, w = anh.shape[:2]
    if max(h, w) > 1200:
        tl = 1200 / max(h, w)
        anh = cv2.resize(anh, (max(1, round(w * tl)), max(1, round(h * tl))), interpolation=cv2.INTER_AREA)
        h, w = anh.shape[:2]
    rgb = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
    faces = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
    if len(faces) != 1:
        return ("nhieu_mat" if faces else "khong_thay_mat"), None
    info = T.trich_thong_tin(faces[0], None, w, h)
    return ("ok", C.mat_xam_chuan(anh, info["d5"])) if info is not None else ("khong_can_chinh_duoc", None)
def chuan_bi_nguoi_la():
    data, detector = {}, None
    try:
        for nhom in ("nguoi_la_chon_nguong", "nguoi_la"):
            folder = Path(C.DATASET) / nhom
            folder.mkdir(exist_ok=True)
            files = sorted(p for p in folder.rglob("*") if p.is_file() and
                           p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
            names, status, faces = [], [], []
            for path in files:
                rel = path.relative_to(folder)
                if nhom == "nguoi_la_chon_nguong" and rel.parts[0] == "lfw_xam_100":
                    gray = C.doc_anh_xam(str(path))
                    ok = gray is not None and gray.shape == (C.KICH_THUOC, C.KICH_THUOC)
                    state, face = ("ok", C.tien_xu_ly(gray)) if ok else ("loi_anh_can_chinh", None)
                else:
                    detector = detector or T.tao_landmarker("image")
                    state, face = doc_mat(path, detector)
                names.append(rel.as_posix())
                status.append(state)
                if face is not None:
                    faces.append(face)
            print(f"{nhom}: {len(faces)}/{len(files)} ảnh hợp lệ")
            data[nhom] = np.asarray(faces, dtype=np.uint8).reshape(-1, C.KICH_THUOC, C.KICH_THUOC)
            data[nhom + "_file"] = np.asarray(names, dtype=str)
            data[nhom + "_status"] = np.asarray(status, dtype=str)
    finally:
        if detector is not None:
            detector.close()
    return data
def ve_anh_bao_cao(df, anh):
    nhom = list(df.groupby("ten"))
    cot = 4
    _, axes = C.plt.subplots(len(nhom), cot, figsize=(8, 1.65 * len(nhom)), squeeze=False)
    for (ten, ds), hang in zip(nhom, axes):
        chon = ds.drop_duplicates("tu_the").head(cot)
        for ax in hang:
            ax.axis("off")
        for ax, i in zip(hang, chon.index):
            ax.imshow(anh[i], cmap="gray", vmin=0, vmax=255)
            ax.set_title(C.TEN_TU_THE.get(df.at[i, "tu_the"], df.at[i, "tu_the"]), fontsize=8)
        hang[0].text(-0.05, 0.5, C.rut_gon(ten), transform=hang[0].transAxes,
                     ha="right", va="center", fontsize=8)
    C.plt.suptitle("Ảnh mẫu sau tiền xử lý")
    C.luu_hinh("1_anh_mau.png")

    chon = df.drop_duplicates("ten").head(4)
    _, axes = C.plt.subplots(2, len(chon), figsize=(2.3 * len(chon), 4.6), squeeze=False)
    for (i, dong), (truoc, sau) in zip(chon.iterrows(), axes.T):
        a = C.doc_anh_xam(dong["duong_dan"])
        if a is not None:
            truoc.imshow(a, cmap="gray", vmin=0, vmax=255)
        else:
            truoc.text(0.5, 0.5, "Không đọc được ảnh", ha="center", va="center")
        sau.imshow(anh[i], cmap="gray", vmin=0, vmax=255)
        truoc.set_title(f"{C.rut_gon(dong['ten'])}\nTrước lọc", fontsize=8)
        sau.set_title("Sau Gaussian + CLAHE", fontsize=8)
        truoc.axis("off")
        sau.axis("off")
    C.luu_hinh("1_can_bang_sang.png")


def main():
    dong = doc_anh_tu_thu()
    anh, df = tien_xu_ly_tat_ca(dong)
    if len(df) < len(dong):
        print(f"Bỏ qua {len(dong) - len(df)} ảnh hỏng hoặc sai kích thước")
    if df.empty or df["ten"].nunique() < 2:
        raise SystemExit("Cần ít nhất 2 người quen hợp lệ trong dataset/mat_xam_100.")
    dem = df["ten"].value_counts()
    print(f"Ảnh quen hợp lệ: {len(df)} ảnh, {len(dem)} người")
    print(dem.to_frame("so_anh").to_string())
    Path(C.DATASET).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.FILE_ANH, anh=anh, **chuan_bi_nguoi_la())
    df.drop(columns="duong_dan").to_csv(C.FILE_DANH_SACH, index=False)
    print("Đã lưu dataset/du_lieu_anh.npz và dataset/danh_sach.csv")
    ve_anh_bao_cao(df, anh)


if __name__ == "__main__":
    main()
