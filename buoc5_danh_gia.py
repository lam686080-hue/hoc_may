
import os
import numpy as np
import pandas as pd
import joblib
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix
)

import chung as C
from chung import plt


def danh_gia(y_test, y_doan, cv, ms, ms_don):
    acc = accuracy_score(y_test, y_doan)
    p, r, f, _ = precision_recall_fscore_support(
        y_test, y_doan, average="macro", zero_division=0
    )

    data = {
        "mo_hinh": "Logistic Regression",
        "tham_so": cv.iloc[0]["tham_so"],
        "cv_%": cv.iloc[0]["cv_%"],
        "test_%": round(acc * 100, 2),
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f, 3),
        "ms_batch": round(ms, 3)
    }

    if ms_don is not None:
        data["ms_don_le"] = round(ms_don, 3)

    bang = pd.DataFrame([data])
    print("\nĐÁNH GIÁ MÔ HÌNH")
    print(bang.to_string(index=False))
    bang.to_csv(os.path.join(C.KET_QUA, "5_danh_gia_logistic.csv"),
                index=False, encoding="utf-8-sig")
    return bang


def ve_ma_tran(y_test, y_doan, lop, acc):
    nhan = [C.rut_gon(n) for n in lop]
    _, ax = plt.subplots(figsize=(min(len(lop), 26) + 3,
                                  0.85 * min(len(lop), 26) + 2.5))
    sns.heatmap(
        confusion_matrix(y_test, y_doan, labels=lop),
        annot=len(nhan) <= 30, fmt="d", cmap="Blues",
        ax=ax, xticklabels=nhan, yticklabels=nhan
    )
    ax.set(title=f"Ma trận nhầm lẫn ({acc:.1f}%)",
           xlabel="Dự đoán", ylabel="Thực tế")
    C.luu_hinh("5_ma_tran_nham_lan.png")


def chon_nguong(P_test, P_la):
    if len(P_la) == 0:
        print("\nKhông có ảnh người lạ, dùng ngưỡng 0.6")
        return 0.6, None, None

    q, l = P_test.max(1), P_la.max(1)
    nguong = np.round(np.linspace(0, 1, 101), 2)
    frr = np.array([(q < t).mean() for t in nguong])
    far = np.array([(l >= t).mean() for t in nguong])

    i = np.argmin(np.abs(far - frr))
    t = float(nguong[i])

    print(f"\nNgưỡng người lạ: {t:.2f}")
    print(f"FAR: {far[i]:.1%} | FRR: {frr[i]:.1%}")

    _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(nguong, far * 100, label="FAR")
    ax.plot(nguong, frr * 100, label="FRR")
    ax.axvline(t, color="black", linestyle="--", label=f"Ngưỡng {t:.2f}")
    ax.set(xlabel="Ngưỡng", ylabel="Tỷ lệ (%)",
           title="Chọn ngưỡng người lạ")
    ax.legend()
    C.luu_hinh("5_nguoi_la.png")

    return t, float(far[i]), float(frr[i])


def kiem_tra_nguoi_la(mh, nguong):
    X, names, status = C.doc_nguoi_la("nguoi_la")
    probs = iter(mh.predict_proba(X)) if len(X) else iter(())
    rows = []

    for name, state in zip(names, status):
        label, score = "", ""
        if state == "ok":
            p = next(probs)
            i = int(p.argmax())
            score = float(p[i])
            state, label = (
                ("nhan_nham", mh.classes_[i])
                if score >= nguong else ("tu_choi_dung", "Nguoi la")
            )
        rows.append((name, state, label, score))

    bang = pd.DataFrame(
        rows, columns=["file", "trang_thai", "du_doan", "xac_suat_cao_nhat"]
    )
    bang.to_csv(os.path.join(C.KET_QUA, "test_nguoi_la.csv"),
                index=False, encoding="utf-8-sig")

    sai = int((bang.trang_thai == "nhan_nham").sum())
    print(f"Người lạ nhận nhầm: {sai}/{len(X)}")
    print(f"Ảnh bỏ qua: {len(names) - len(X)}")
    return f"{sai}/{len(X)}" if len(X) else "Chưa có ảnh hợp lệ"


def main():
    print("=" * 60, "\nBƯỚC 5 - ĐÁNH GIÁ LOGISTIC REGRESSION")

    if not os.path.exists(C.FILE_DU_DOAN):
        raise SystemExit("Chạy buoc4_du_doan.py trước.")

    with np.load(C.FILE_DU_DOAN) as d:
        y_doan, y_test, P_test = d["du_doan"], d["y_test"], d["P_test"]
        lop = list(d["lop"])
        ms = float(d["ms_moi_anh"])
        ms_don = float(d["ms_don_le"]) if "ms_don_le" in d else None

    cv = pd.read_csv(C.FILE_KET_QUA_CV, encoding="utf-8-sig")
    bang = danh_gia(y_test, y_doan, cv, ms, ms_don)
    acc = float(bang["test_%"].iloc[0])

    print("\nMA TRẬN NHẦM LẪN")
    ve_ma_tran(y_test, y_doan, lop, acc)

    goi = joblib.load(C.FILE_HOI_QUY_LOGISTIC)
    mh = goi["mo_hinh"]

    X_la, _, _ = C.doc_nguoi_la("nguoi_la_chon_nguong")
    P_la = mh.predict_proba(X_la) if len(X_la) else np.empty((0, len(lop)))

    rng = np.random.default_rng(C.RANDOM_STATE)
    hieu_chinh = np.zeros(len(y_test), dtype=bool)

    for ten in lop:
        idx = rng.permutation(np.flatnonzero(y_test == ten))
        hieu_chinh[idx[:len(idx) // 2]] = True

    dung = np.asarray(lop)[P_test.argmax(1)] == y_test
    nguong, far, frr = chon_nguong(P_test[hieu_chinh], P_la)

    nhan_nham = kiem_tra_nguoi_la(mh, nguong)
    kiem_tra = ~hieu_chinh
    dung_sau = int(((P_test.max(1) >= nguong) & dung & kiem_tra).sum())

    print(f"Người quen nhận đúng sau ngưỡng: {dung_sau}/{kiem_tra.sum()}")

    goi.update({"nguong_nguoi_la": nguong, "do_chinh_xac_test": acc})
    joblib.dump(goi, C.FILE_HOI_QUY_LOGISTIC, compress=3)

    thong_tin = {
        "mo_hinh": "Logistic Regression",
        "accuracy": acc,
        "nguong_nguoi_la": nguong,
        "FAR": far,
        "FRR": frr,
        "nguoi_la_nhan_nham": nhan_nham,
        "nguoi_quen_nhan_dung": f"{dung_sau}/{kiem_tra.sum()}",
        "tham_so": bang["tham_so"].iloc[0],
        "so_thanh_phan_pca": goi["so_thanh_phan_pca"],
        "ms_batch": ms,
        "ms_don_le": ms_don
    }

    print("\nTHÔNG SỐ TỔNG HỢP")
    for k, v in thong_tin.items():
        print(f"{k}: {v}")

    import json
    from pathlib import Path

    Path(C.MO_HINH, "thong_tin.json").write_text(
        json.dumps(thong_tin, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8"
    )

    print("\nĐã lưu kết quả vào ket_qua/")
    print("Đã cập nhật mô hình vào mo_hinh/")
    print("HOÀN THÀNH BƯỚC 5")


if __name__ == "__main__":
    main()
