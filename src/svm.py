"""Chọn tham số SVM bằng CV theo fold cho sẵn, có thanh tiến trình (dùng chung cho svm_color và hog_svm).

Cùng mô hình với ``GridSearchCV(Pipeline([StandardScaler(), SVC(...)]), cv=PredefinedSplit(folds))``:
StandardScaler học trên phần train của từng fold, ``SVC(class_weight="balanced")``, chấm macro-F1, chọn
tham số có CV trung bình cao nhất rồi huấn luyện lại trên toàn bộ train. Khác ở 2 chỗ để chạy nhanh hơn:

1. Ma trận kernel (tuyến tính: X·Xᵀ; RBF: exp(-gamma·‖x - x'‖²)) tính **sẵn** bằng numpy / BLAS (đa luồng)
   rồi đưa vào ``SVC(kernel="precomputed")``. libsvm tự tính kernel thì chỉ dùng 1 luồng và tính lại nhiều lần;
   với HOG 1764 chiều đó là phần tốn thời gian nhất. Kết quả toán học không đổi.
2. Các lần fit (fold × tham số) chạy song song trên mọi lõi CPU bằng luồng (libsvm nhả GIL khi fit),
   dùng chung ma trận kernel, không phải sao chép dữ liệu sang tiến trình khác.

SVM của scikit-learn chỉ chạy trên CPU; với vài nghìn ảnh thì CPU là đủ, GPU không giúp gì ở đây.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from joblib import cpu_count
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm.auto import tqdm


def _sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """‖a - b‖² cho mọi cặp hàng (A, B), qua phép nhân ma trận (BLAS)."""
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0, out=d)


def _kernels(kernel: str, gammas: list, A: np.ndarray, B: np.ndarray) -> dict:
    """{gamma: (K(A, A), K(B, A))}. ``A`` = train đã chuẩn hoá, ``B`` = ảnh cần dự đoán.
    gamma="scale" = 1 / (số chiều × phương sai của A), đúng như SVC tự tính."""
    if kernel == "linear":
        return {None: (A @ A.T, B @ A.T)}
    if kernel != "rbf":
        raise ValueError(f"kernel không hỗ trợ: {kernel}")
    d_aa, d_ba = _sq_dist(A, A), _sq_dist(B, A)
    out = {}
    for g in gammas:
        value = 1.0 / (A.shape[1] * A.var()) if g == "scale" else float(g)
        out[g] = (np.exp(-value * d_aa), np.exp(-value * d_ba))
    return out


def _scaled(X: np.ndarray, fit_rows: np.ndarray, rows: np.ndarray):
    scaler = StandardScaler().fit(X[fit_rows].astype(np.float64))
    return scaler.transform(X[fit_rows].astype(np.float64)), scaler.transform(X[rows].astype(np.float64))


def _fit_predict(K_train, y_train, K_pred, C):
    model = SVC(kernel="precomputed", C=C, class_weight="balanced")
    return model.fit(K_train, y_train).predict(K_pred)


def svm_grid_search(X, y, train, folds, kernel: str, param_grid: dict, n_jobs: int | None = None,
                    desc: str = "", pred_rows=None) -> dict:
    """Chọn C (và gamma với RBF) bằng CV trên các ảnh ``train``, rồi huấn luyện lại trên toàn bộ train.

    X, y      : đặc trưng và nhãn của **mọi** ảnh
    train     : mask bool, ảnh thuộc tập train
    folds     : số fold (0..k-1) của từng ảnh train, theo thứ tự xuất hiện trong ``X[train]``
    param_grid: {"C": [...]} hoặc {"C": [...], "gamma": [...]}
    pred_rows : mask các ảnh cần dự đoán sau khi huấn luyện lại (mặc định: mọi ảnh)

    Trả về dict: best_params, cv_f1, cv_f1_std (độ lệch chuẩn giữa các fold), pred (dự đoán cho mọi ảnh,
    -1 ở ảnh không nằm trong ``pred_rows``).
    """
    X, y, train, folds = np.asarray(X), np.asarray(y), np.asarray(train, bool), np.asarray(folds)
    candidates = list(ParameterGrid(param_grid))           # cùng thứ tự với GridSearchCV
    gammas = sorted({c.get("gamma") for c in candidates}, key=str)
    train_idx = np.flatnonzero(train)
    fold_ids = np.unique(folds[folds >= 0])
    n_jobs = n_jobs or cpu_count()

    f1 = np.zeros((len(candidates), len(fold_ids)))
    bar = tqdm(total=len(candidates) * len(fold_ids) + 1, desc=desc or kernel, leave=False)
    with ThreadPoolExecutor(n_jobs) as pool:
        # 1) CV: mỗi fold tính kernel 1 lần cho mỗi gamma, các C dùng chung
        jobs = []
        for j, fold in enumerate(fold_ids):
            fit_rows, val_rows = train_idx[folds != fold], train_idx[folds == fold]
            K = _kernels(kernel, gammas, *_scaled(X, fit_rows, val_rows))
            for i, c in enumerate(candidates):
                K_fit, K_val = K[c.get("gamma")]
                jobs.append((i, j, val_rows, pool.submit(_fit_predict, K_fit, y[fit_rows], K_val, c["C"])))
                jobs[-1][3].add_done_callback(lambda _: bar.update())
            del K
        for i, j, val_rows, job in jobs:
            f1[i, j] = f1_score(y[val_rows], job.result(), average="macro")
        del jobs

    # 2) huấn luyện lại trên toàn bộ train với tham số tốt nhất, dự đoán các ảnh cần
    best = int(np.argmax(f1.mean(1)))
    pred_rows = np.ones(len(X), bool) if pred_rows is None else np.asarray(pred_rows, bool)
    K_fit, K_pred = _kernels(kernel, [candidates[best].get("gamma")], *_scaled(X, train_idx, pred_rows)).popitem()[1]
    pred = np.full(len(X), -1)
    pred[pred_rows] = _fit_predict(K_fit, y[train_idx], K_pred, candidates[best]["C"])
    bar.update()
    bar.close()

    return {"best_params": candidates[best], "cv_f1": float(f1[best].mean()),
            "cv_f1_std": float(f1[best].std()), "pred": pred}
