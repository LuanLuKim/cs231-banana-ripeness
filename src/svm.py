"""Phần dùng chung của 4 mô hình SVM: svm_color, svm_hog, svm_hog_color, svm_full_plus.

Mỗi mô hình là 1 cách ghép các khối đặc trưng của ``src/features.py`` (xem ``MODELS``):

| Mô hình        | Khối                                       | Số chiều |
|----------------|--------------------------------------------|----------|
| svm_color      | hsv_hist                                   | 1728     |
| svm_hog        | hog (gray hoặc rgb)                        | 1764     |
| svm_hog_color  | hog + hsv_hist                             | 3492     |
| svm_full_plus  | hog + hsv_hist + plus (hsv_stats ‖ hog_stats) | 3526  |

Ghép khối có cân bằng (``BlockWeights``): sau ``StandardScaler`` mỗi cột có thang đo như nhau, nên khối nhiều chiều
(HOG 1764) lấn át khối ít chiều (plus 34) trong khoảng cách giữa 2 ảnh. Nhân cột của khối b với
``w_b = sqrt(D / (k * d_b))`` (D = tổng số chiều, k = số khối, d_b = số chiều khối b) thì mỗi khối đóng góp ngang
nhau, còn tổng thang đo giữ nguyên như khi không cân bằng (nên dùng chung được 1 lưới C). 1 khối -> w = 1.

Bộ phân loại: **SVM tuyến tính** (siêu phẳng w·x + b, soft-margin, hinge loss), GridSearch chỉ tham số C.
Dùng ``LinearSVC`` (liblinear) thay vì ``SVC(kernel="linear")`` (libsvm): cùng mô hình nhưng liblinear làm việc
trực tiếp với w, không cần ma trận kernel giữa từng cặp ảnh, nên nhanh hơn nhiều. 4 lớp -> one-vs-rest
(4 siêu phẳng). Lưới không có C ≥ 10 (C lớn hội tụ chậm). ``max_iter`` chỉ là ngưỡng an toàn; SVM vẫn dừng theo
``tol=1e-4``, chạm ngưỡng thì cột ``converged = False``.
"""
from __future__ import annotations

import contextlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

from .evaluate import evaluate

# "hog" thay bằng hog_gray / hog_rgb theo hog_mode; "plus" = hsv_stats ghép hog_stats thành 1 khối 34 chiều
MODELS = {
    "svm_color": ["hsv_hist"],
    "svm_hog": ["hog"],
    "svm_hog_color": ["hog", "hsv_hist"],
    "svm_full_plus": ["hog", "hsv_hist", "plus"],
}
# chỉ SVM tuyến tính (siêu phẳng): tìm C; không có C ≥ 10
PARAM_GRID = {
    "linear": {"C": [0.0001, 0.001, 0.01, 0.1, 1]},
}
MAX_ITER = 10_000          # số vòng tối đa của liblinear (mỗi vòng duyệt toàn bộ train)


def uses_hog(model: str) -> bool:
    return "hog" in MODELS[model]


def blocks_needed(model: str, hog_modes) -> list[str]:
    """Các khối của ``src.features.BLOCKS`` cần trích cho ``model``."""
    out = []
    for b in MODELS[model]:
        if b == "hog":
            out += [f"hog_{m}" for m in hog_modes]
        elif b == "plus":
            out += ["hsv_stats", "hog_stats"]
        else:
            out.append(b)
    return out


def build_matrix(feats: dict, model: str, use_mask: bool, hog_mode: str | None = None):
    """Ghép các khối của ``model`` -> (ma trận, kích thước từng khối theo thứ tự MODELS[model])."""
    parts = []
    for b in MODELS[model]:
        if b == "hog":
            parts.append(feats[f"hog_{hog_mode}", use_mask])
        elif b == "plus":
            parts.append(np.hstack([feats["hsv_stats", use_mask], feats["hog_stats", use_mask]]))
        else:
            parts.append(feats[b, use_mask])
    return np.hstack(parts), tuple(p.shape[1] for p in parts)


class BlockWeights(BaseEstimator, TransformerMixin):
    """Nhân cột của khối b với sqrt(D / (k * d_b)) để mỗi khối đóng góp ngang nhau vào khoảng cách."""

    def __init__(self, sizes: tuple = ()):
        self.sizes = sizes

    def fit(self, X, y=None):
        total, k = sum(self.sizes), len(self.sizes)
        self.weights_ = np.concatenate([np.full(d, np.sqrt(total / (k * d))) for d in self.sizes]).astype(np.float32)
        return self

    def transform(self, X):
        return X * self.weights_


@contextlib.contextmanager
def tqdm_joblib(bar):
    """Trong khối `with`, mỗi lần joblib (GridSearchCV dùng bên trong) xong 1 việc thì cộng thanh tiến trình `bar`."""
    class Callback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            bar.update(self.batch_size)
            return super().__call__(*args, **kwargs)

    original = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = Callback
    try:
        yield bar
    finally:
        joblib.parallel.BatchCompletionCallBack = original
        bar.close()


def fit_svm(X, y, folds, sizes: tuple, n_jobs: int = -1, desc: str = "", seed: int = 42) -> GridSearchCV:
    """GridSearchCV trên PARAM_GRID["linear"] với 5 fold cho trước; Pipeline(StandardScaler, BlockWeights, LinearSVC)."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("blocks", BlockWeights(sizes)),
        ("svm", LinearSVC(loss="hinge", dual=True, class_weight="balanced", random_state=seed, max_iter=MAX_ITER)),
    ])
    grid = {f"svm__{name}": values for name, values in PARAM_GRID["linear"].items()}
    search = GridSearchCV(model, grid, scoring="f1_macro", cv=PredefinedSplit(folds), n_jobs=n_jobs)
    n_fits = len(ParameterGrid(grid)) * search.cv.get_n_splits()
    with tqdm_joblib(tqdm(total=n_fits, desc=desc or "linear", leave=False)):
        search.fit(X, y)
    return search


def _at_edge(best: dict) -> bool:
    """C tốt nhất nằm ở mép lưới -> lưới có thể đang chặn tham số tốt hơn."""
    grid = PARAM_GRID["linear"]["C"]
    return best["C"] in (min(grid), max(grid))


def run_experiments(df: pd.DataFrame, feats: dict, model: str, use_mask=(True, False),
                    schemes=("mixed", "external"), hog_modes=("gray", "rgb"), n_jobs: int = -1, seed: int = 42):
    """Mọi (cách chia, hog_mode, mask) của ``model`` -> (results DataFrame, preds).

    results: 1 dòng = (cách chia, cấu hình, tập đánh giá), đúng định dạng ``src/evaluate.py`` + cột thêm.
    preds[(config, scheme)] = dự đoán trên mọi ảnh của ``df``.
    """
    y = df.label_idx.to_numpy()
    modes = list(hog_modes) if uses_hog(model) else [None]
    kernel = "linear"
    runs = [(s, h, m) for s in schemes for h in modes for m in use_mask]
    rows, preds = [], {}

    for scheme, hog_mode, mask in tqdm(runs, desc=model):
        split = df[f"split_{scheme}"].to_numpy()
        train = split == "train"
        folds = df.loc[train, f"cv_fold_{scheme}"].to_numpy()
        X, sizes = build_matrix(feats, model, mask, hog_mode)
        mask_name = "mask" if mask else "nomask"
        config = f"{kernel}_{hog_mode}_{mask_name}" if hog_mode else f"{kernel}_{mask_name}"

        t0 = time.time()
        search = fit_svm(X[train], y[train], folds, sizes, n_jobs, desc=f"{scheme} {config}", seed=seed)
        fit_seconds = time.time() - t0
        pred = search.predict(X)
        preds[config, scheme] = pred
        n_iter = int(np.max(search.best_estimator_.named_steps["svm"].n_iter_))  # lớn nhất trong 4 siêu phẳng
        best = {k.replace("svm__", ""): v for k, v in search.best_params_.items()}

        info = {
            "model": model, "config": config, "scheme": scheme,
            "kernel": kernel, "use_mask": mask, "hog_mode": hog_mode, "n_features": X.shape[1],
            "best_params": json.dumps(best),
            "cv_f1": search.best_score_,
            "cv_f1_std": search.cv_results_["std_test_score"][search.best_index_],
            "n_iter": n_iter, "converged": n_iter < MAX_ITER,
            "best_at_edge": _at_edge(best), "fit_seconds": round(fit_seconds, 1),
        }
        new_rows = [{**info, "split": part, **evaluate(y[split == part], pred[split == part], seed=seed)}
                    for part in ("val", "test", "external") if (split == part).any()]
        rows += new_rows

        scores = " | ".join(f"{r['split']} {r['f1_macro']:.3f}" for r in new_rows)
        tqdm.write(f"{scheme:8s} {config:18s} CV {info['cv_f1']:.3f} | {scores} | {info['best_params']} | "
                   f"iter {n_iter} | {fit_seconds:.0f}s")
        if not info["converged"]:
            tqdm.write(f"  CẢNH BÁO: {scheme} {config} chạm max_iter, SVM chưa hội tụ")
        if info["best_at_edge"]:
            tqdm.write(f"  Lưu ý: {scheme} {config} chọn C = {best['C']} ở mép lưới {PARAM_GRID['linear']['C']}")

    return pd.DataFrame(rows), preds


def mask_table(results: pd.DataFrame, split: str = "test", scheme: str = "mixed") -> pd.DataFrame:
    """macro-F1 có mask / không mask: hàng = kernel (và hog_mode nếu có), cột = use_mask."""
    r = results[(results.split == split) & (results.scheme == scheme)]
    index = ["kernel"] + (["hog_mode"] if r.hog_mode.notna().any() else [])
    return r.pivot_table(index=index, columns="use_mask", values="f1_macro").round(3)
