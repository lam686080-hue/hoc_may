# Bước 4: Dự đoán tập test và tập người lạ bằng mô hình đã huấn luyện
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import chung as C
from chung import plt

def ve_xac_suat(X, y_that, P, lop):
    hang = int(np.ceil(len(X) / 2))
    fig, ax = plt.subplots(hang, 4, figsize=(13, 2.5 * hang), squeeze=False,
                           gridspec_kw={"width_ratios": [1, 1.6, 1, 1.6]})
    for a in ax.ravel():
        a.axis("off")

    for i in range(len(X)):
        a_anh, a_cot = ax[i // 2, (i % 2) * 2], ax[i // 2, (i % 2) * 2 + 1]
        a_anh.imshow(X[i].reshape(C.KICH_THUOC, C.KICH_THUOC), cmap="gray")
        a_anh.set_title(f"Thật: {C.rut_gon(y_that[i])}", fontsize=9)

        top = np.argsort(P[i])[::-1][:5]
        dung = lop[top[0]] == y_that[i]
        vi_tri = np.arange(len(top))[::-1]
        mau = ["seagreen" if dung else "tomato"] + ["steelblue"] * (len(top) - 1)

        a_cot.axis("on")
        a_cot.barh(vi_tri, P[i][top], color=mau)
        a_cot.set(yticks=vi_tri, yticklabels=[C.rut_gon(lop[j]) for j in top], xlim=(0, 1))
        a_cot.tick_params(axis="y", labelsize=8)
        a_cot.set_title(f"Đoán: {C.rut_gon(lop[top[0]])} ({P[i][top[0]]:.0%})",
                        fontsize=9, color="green" if dung else "red")
        for yy, val in zip(vi_tri, P[i][top]):
            a_cot.text(min(val + 0.02, 0.85), yy, f"{val:.2f}", va="center", fontsize=8)

    plt.suptitle("Top 5 xác suất dự đoán (predict_proba)")
    C.luu_hinh("4_xac_suat_du_doan.png")

def main():
    np.random.seed(C.RANDOM_STATE)
    if not os.path.exists(C.FILE_HOI_QUY_LOGISTIC):
        raise SystemExit("Chưa có mô hình, cần chạy buoc3_huan_luyen.py trước.")

    mh = joblib.load(C.FILE_HOI_QUY_LOGISTIC)["mo_hinh"]
    X, df = C.doc_du_lieu()
    te = (df["tap"] == "test").to_numpy()
    X_test, y_test, file_test = X[te], df.loc[te, "ten"].to_numpy(), df.loc[te, "file"].to_numpy()
    if len(X_test) == 0:
        raise SystemExit("Tập test rỗng. Kiểm tra lại bước 2.")

    X_la, file_la_all, st_la = C.doc_nguoi_la("nguoi_la")
    file_la = file_la_all[st_la == "ok"]
    print(f"Tập test: {len(X_test)} ảnh | Người lạ: {len(X_la)} ảnh")

    lop = np.array(mh.classes_)
    t0 = time.time()
    P_test = mh.predict_proba(X_test)
    du_doan = lop[np.argmax(P_test, axis=1)]
    ms_batch = (time.time() - t0) * 1000 / len(X_test)

    so_mau = min(50, len(X_test))
    t0 = time.time()
    for i in range(so_mau):
        mh.predict_proba(X_test[i : i + 1])
    ms_don = (time.time() - t0) * 1000 / so_mau

    print(f"Accuracy: {accuracy_score(y_test, du_doan):.1%} | Batch: {ms_batch:.2f} ms/ảnh | Đơn lẻ: {ms_don:.2f} ms/ảnh")
    P_la = mh.predict_proba(X_la) if len(X_la) > 0 else np.zeros((0, len(lop)))
    p_max = P_test.max(axis=1)
    print(f"Xác suất TB -> Người quen: {p_max.mean():.2f}" + (f" | Người lạ: {P_la.max(axis=1).mean():.2f}" if len(P_la) > 0 else ""))

    os.makedirs(C.KET_QUA, exist_ok=True)
    np.savez(C.FILE_DU_DOAN, ten_mo_hinh="Logistic Regression", du_doan=du_doan.astype(str),
             ms_moi_anh=ms_batch, ms_don_le=ms_don, lop=lop.astype(str), y_test=y_test.astype(str),
             file_test=file_test.astype(str), P_test=P_test, P_la=P_la, file_la=file_la.astype(str))
    pd.DataFrame({"file": file_test, "nguoi_that": y_test, "du_doan": du_doan,
                  "xac_suat": p_max.round(3), "dung": du_doan == y_test}).to_csv(
        os.path.join(C.KET_QUA, "4_du_doan_tap_test.csv"), index=False, encoding="utf-8-sig")

    chon = np.random.choice(len(X_test), size=min(24, len(X_test)), replace=False)
    C.ve_luoi_anh(X_test[chon], [f"Thật: {C.rut_gon(t)}" for t in y_test[chon]],
                  [f"Đoán: {C.rut_gon(d)} ({p:.0%})" for d, p in zip(du_doan[chon], p_max[chon])],
                  du_doan[chon] == y_test[chon], "4_du_doan_tap_test.png", "Dự đoán trên tập test - Logistic Regression")

    mau = chon[:5]
    X_m, y_m, P_m = X_test[mau], list(y_test[mau]), P_test[mau]
    if len(P_la) > 0:
        j = np.random.randint(len(P_la))
        X_m, y_m, P_m = np.vstack([X_m, X_la[j : j + 1]]), y_m + ["Người lạ"], np.vstack([P_m, P_la[j : j + 1]])
    ve_xac_suat(X_m, y_m, P_m, lop)
    print("Xong bước 4.")

if __name__ == "__main__":
    main()
