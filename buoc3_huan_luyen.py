# Bước 3: Phân tích PCA trên HOG và huấn luyện Logistic Regression
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
import chung as C
from chung import plt

GIU_PHUONG_SAI = 0.95
SO_FOLD = 5

def ve_pca(X_train):
    X_hog = C.trich_hog(X_train)
    pca = PCA(svd_solver="full", random_state=C.RANDOM_STATE).fit(StandardScaler().fit_transform(X_hog))
    ti_le = pca.explained_variance_ratio_
    tich_luy = np.cumsum(ti_le)
    k = int(np.argmax(tich_luy >= GIU_PHUONG_SAI)) + 1
    print(f"Ảnh {X_train.shape[1]} px -> HOG {X_hog.shape[1]} chiều -> k = {k} (giữ {GIU_PHUONG_SAI:.0%} phương sai)")

    m, so_cot = min(len(ti_le), max(60, k + 10)), min(50, len(ti_le))
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(np.arange(1, so_cot + 1), ti_le[:so_cot] * 100, color="steelblue")
    ax1.set(xlabel="Thành phần chính (PC)", ylabel="Phương sai từng thành phần (%)")
    ax2 = ax1.twinx()
    ax2.plot(np.arange(1, m + 1), tich_luy[:m] * 100, color="red", marker=".")
    ax2.axhline(GIU_PHUONG_SAI * 100, color="gray", ls="--")
    ax2.axvline(k, color="gray", ls=":")
    ax2.set(ylabel="Phương sai tích lũy (%)", ylim=(0, 102))
    plt.title(f"PCA trên HOG: {k} thành phần đầu giữ {tich_luy[k - 1] * 100:.1f}% phương sai")
    C.luu_hinh("3_pca_phuong_sai.png")

def huan_luyen(X_train, y_train):
    cac_c = [0.001, 0.01, 0.1, 1, 10]
    bat_dau = time.time()
    pipe = Pipeline([
        ("hog", FunctionTransformer(C.trich_hog)),
        ("chuan_hoa", StandardScaler()),
        ("pca", PCA(n_components=GIU_PHUONG_SAI, random_state=C.RANDOM_STATE)),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced")),
    ])
    cv = StratifiedKFold(n_splits=SO_FOLD, shuffle=True, random_state=C.RANDOM_STATE)
    tim = GridSearchCV(pipe, {"model__C": cac_c}, cv=cv, refit="neg_log_loss", n_jobs=1,
                       scoring={"accuracy": "accuracy", "neg_log_loss": "neg_log_loss"})
    tim.fit(X_train, y_train)

    mh, idx = tim.best_estimator_, tim.best_index_
    c_tot = tim.best_params_["model__C"]
    cv_acc = tim.cv_results_["mean_test_accuracy"] * 100
    cv_std = tim.cv_results_["std_test_accuracy"] * 100
    cv_loss = -tim.cv_results_["mean_test_neg_log_loss"]

    print("Kết quả CV 5-fold theo C:")
    print(pd.DataFrame({"C": cac_c, "cv_%": np.round(cv_acc, 2),
                        "cv_std_%": np.round(cv_std, 2), "log_loss": np.round(cv_loss, 4)}).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].errorbar(cac_c, cv_acc, yerr=cv_std, marker="o", color="steelblue", capsize=4)
    ax[0].axvline(c_tot, color="tomato", ls="--", label=f"Chọn C = {c_tot}")
    ax[0].set(xscale="log", ylim=(max(0, cv_acc.min() - 5), 102), xlabel="C (thang log)", ylabel="Accuracy CV (%)", title="Accuracy CV 5-fold")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend()

    ax[1].plot(cac_c, cv_loss, marker="s", color="darkorange")
    ax[1].axvline(c_tot, color="tomato", ls="--", label=f"C = {c_tot} (loss={cv_loss[idx]:.4f})")
    ax[1].set(xscale="log", xlabel="C (thang log)", ylabel="Log-loss", title="Log-loss CV 5-fold")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend()
    plt.suptitle("Chọn tham số C cho Logistic Regression")
    C.luu_hinh("3_chon_tham_so_C.png")

    bang = pd.DataFrame([{"mo_hinh": "Logistic Regression", "tham_so": str({"C": c_tot}),
                          "cv_%": round(float(cv_acc[idx]), 2), "cv_std_%": round(float(cv_std[idx]), 2),
                          "log_loss": round(float(cv_loss[idx]), 4), "thoi_gian_s": round(time.time() - bat_dau, 1)}])
    return mh, bang

def main():
    X, df = C.doc_du_lieu()
    if "tap" not in df:
        raise SystemExit("Chưa chia dữ liệu. Chạy buoc2_chia_du_lieu.py trước.")
    la_train = (df["tap"] == "train").to_numpy()
    X_train, y_train = X[la_train], df.loc[la_train, "ten"].to_numpy()
    print(f"Tập train: {X_train.shape[0]} ảnh x {X_train.shape[1]} chiều | {len(set(y_train))} người")

    ve_pca(X_train)
    mh, bang = huan_luyen(X_train, y_train)
    k = int(mh.named_steps["pca"].n_components_)
    os.makedirs(C.MO_HINH, exist_ok=True)
    joblib.dump({"mo_hinh": mh, "ten_mo_hinh": "Logistic Regression",
                 "so_thanh_phan_pca": k, "nguoi_diem_danh": sorted(df["ten"].unique())},
                C.FILE_HOI_QUY_LOGISTIC, compress=3)
    bang.to_csv(C.FILE_KET_QUA_CV, index=False, encoding="utf-8-sig")
    print(f"Đã lưu mô hình (C = {mh.named_steps['model'].C}, PCA k = {k}) -> mo_hinh/hoi_quy_logistic.joblib")

if __name__ == "__main__":
    main()
