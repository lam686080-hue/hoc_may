
import os
import numpy as np
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

import chung as C


# 1. ĐÁNH GIÁ MÔ HÌNH
def danh_gia(y_test, y_pred, cv):

    acc = accuracy_score(y_test, y_pred)

    p, r, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    print("\n===== KẾT QUẢ ĐÁNH GIÁ =====")
    print("Accuracy :", round(acc * 100, 2), "%")
    print("Precision:", round(p, 3))
    print("Recall   :", round(r, 3))
    print("F1-score :", round(f1, 3))

    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(y_test, y_pred, zero_division=0))

    return acc


# 2. VẼ MA TRẬN NHẦM LẪN
def ve_ma_tran(y_test, y_pred, lop):

    cm = confusion_matrix(y_test, y_pred, labels=lop)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=lop, yticklabels=lop)

    plt.xlabel("Nhãn dự đoán")
    plt.ylabel("Nhãn thực tế")
    plt.title("Confusion Matrix - Logistic Regression")

    plt.tight_layout()
    plt.savefig(os.path.join(C.KET_QUA, "5_ma_tran_nham_lan.png"))
    plt.show()


# 3. TÌM NGƯỠNG NHẬN DIỆN NGƯỜI LẠ
def tim_nguong(P_test, P_la):

    if len(P_la) == 0:
        return 0.6

    p_quen = P_test.max(axis=1)
    p_la = P_la.max(axis=1)

    nguong_tot = 0.6
    sai_lech_nho_nhat = float("inf")

    for t in np.arange(0, 1.01, 0.01):

        FRR = np.mean(p_quen < t)
        FAR = np.mean(p_la >= t)

        sai_lech = abs(FAR - FRR)

        if sai_lech < sai_lech_nho_nhat:
            sai_lech_nho_nhat = sai_lech
            nguong_tot = t

    print("\nNgưỡng nhận diện:", round(nguong_tot, 2))

    return nguong_tot


# 4. KIỂM TRA NGƯỜI LẠ
def kiem_tra_nguoi_la(model, nguong):

    X_la, names, status = C.doc_nguoi_la("nguoi_la")

    if len(X_la) == 0:
        print("Không có ảnh người lạ hợp lệ.")
        return

    probs = model.predict_proba(X_la)

    so_nhan_nham = 0

    for name, p in zip(names, probs):

        if p.max() >= nguong:
            so_nhan_nham += 1
            print(name, "-> Nhận nhầm:", model.classes_[p.argmax()])
        else:
            print(name, "-> Người lạ")

    print("Tổng ảnh người lạ:", len(X_la))
    print("Số ảnh nhận nhầm:", so_nhan_nham)


# 5. CHƯƠNG TRÌNH CHÍNH
def main():

    print("===== BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH =====")

    # Đọc kết quả dự đoán
    with np.load(C.FILE_DU_DOAN) as data:

        y_test = data["y_test"]
        y_pred = data["du_doan"]
        P_test = data["P_test"]
        lop = list(data["lop"])

    # Đọc mô hình đã huấn luyện
    goi = joblib.load(C.FILE_HOI_QUY_LOGISTIC)
    model = goi["mo_hinh"]

    # Đánh giá mô hình
    acc = danh_gia(
        y_test, y_pred,
        pd.read_csv(C.FILE_KET_QUA_CV, encoding="utf-8-sig")
    )

    # Vẽ ma trận nhầm lẫn
    ve_ma_tran(y_test, y_pred, lop)

    # Đọc ảnh người lạ
    X_la, _, _ = C.doc_nguoi_la("nguoi_la_chon_nguong")

    P_la = model.predict_proba(X_la) if len(X_la) else np.empty((0, len(lop)))

    # Tìm ngưỡng
    nguong = tim_nguong(P_test, P_la)

    # Kiểm tra người lạ
    kiem_tra_nguoi_la(model, nguong)

    # Lưu ngưỡng vào mô hình
    goi["nguong_nguoi_la"] = nguong
    goi["do_chinh_xac_test"] = round(acc * 100, 2)

    joblib.dump(goi, C.FILE_HOI_QUY_LOGISTIC)

    print("\nĐã lưu mô hình và ngưỡng nhận diện.")
    print("HOÀN THÀNH BƯỚC 5!")


if __name__ == "__main__":
    main()
