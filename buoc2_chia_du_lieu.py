import pandas as pd
from sklearn.model_selection import train_test_split
import chung as C

TI_LE_TEST = 0.25


def chia(df):
    tap = pd.Series("", index=df.index)
    for _, nhom in df.groupby("ten"):
        if len(nhom) == 1:
            tap.loc[nhom.index] = "train"
            continue
        so_test = max(1, round(TI_LE_TEST * len(nhom)))
        dem = nhom["tu_the"].value_counts() if "tu_the" in nhom else pd.Series(dtype=int)
        strat = nhom["tu_the"] if len(dem) and dem.min() >= 2 and so_test >= len(dem) else None
        idx_tr, idx_te = train_test_split(nhom.index, test_size=so_test,
                                          random_state=C.RANDOM_STATE, stratify=strat)
        tap.loc[idx_tr], tap.loc[idx_te] = "train", "test"
    return tap


def main():
    _, df = C.doc_du_lieu()
    df["tap"] = chia(df)

    if not df["tap"].isin(["train", "test"]).all():
        raise SystemExit("Có ảnh chưa được gán tập train hoặc test.")
    if df["file"].duplicated().any():
        raise SystemExit("Có tên file ảnh bị trùng.")
    if set(df["ten"]) != set(df.loc[df["tap"] == "train", "ten"]):
        raise SystemExit("Có người quen không có ảnh train.")

    bang = pd.crosstab(df["ten"], df["tap"]).reindex(columns=["train", "test"], fill_value=0)
    print(bang.to_string())
    print(f"Tổng: {len(df)} ảnh | train: {bang['train'].sum()} | test: {bang['test'].sum()}")

    df.to_csv(C.FILE_DANH_SACH, index=False)
    print("Đã lưu cột tap vào dataset/danh_sach.csv")


if __name__ == "__main__":
    main()
