"""Đánh giá chung cho cả 3 mô hình (SVM màu, HOG + SVM, ResNet18).

Mỗi notebook mô hình lưu ``results.csv``: 1 dòng = 1 (mô hình, cấu hình, cách chia, tập đánh giá), các cột::

    model, config, scheme, split, n,
    accuracy, precision_macro, recall_macro, f1_macro,               (macro = trung bình đều 4 lớp)
    accuracy_std, precision_macro_std, recall_macro_std, f1_macro_std, (bootstrap 1000 lần trên tập đánh giá)
    f1_Unripe, f1_Half_Ripe, f1_Ripe, f1_Overripe, cm                 (cm = ma trận nhầm lẫn dạng JSON)
    + cột thêm tuỳ mô hình (best_params, cv_f1, cv_f1_std, ...)

Notebook ``compare`` chỉ cần đọc và nối các file này.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .preprocess import CLASS_NAMES

METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]


def confusion_matrix(y_true, y_pred, n_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    """Hàng = nhãn thật, cột = nhãn dự đoán."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    return np.bincount(y_true * n_classes + y_pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def scores(cm: np.ndarray) -> tuple[dict, np.ndarray]:
    """(accuracy + precision / recall / F1 macro, F1 từng lớp) từ ma trận nhầm lẫn.
    Lớp không có ảnh thật nào bị bỏ khỏi trung bình macro."""
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, predicted, out=np.zeros(len(cm)), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros(len(cm)), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(cm)), where=prec + rec > 0)
    ok = support > 0
    return {"accuracy": tp.sum() / cm.sum(), "precision_macro": prec[ok].mean(),
            "recall_macro": rec[ok].mean(), "f1_macro": f1[ok].mean()}, f1


def bootstrap_std(y_true, y_pred, n_boot: int = 1000, seed: int = 42) -> dict:
    """Độ lệch chuẩn của 4 độ đo khi lấy mẫu lại (có hoàn lại) tập đánh giá ``n_boot`` lần."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(list(scores(confusion_matrix(y_true[idx], y_pred[idx]))[0].values()))
    return {f"{m}_std": s for m, s in zip(METRICS, np.nanstd(np.array(vals), axis=0, ddof=1))}


def evaluate(y_true, y_pred, n_boot: int = 1000, seed: int = 42) -> dict:
    """Mọi cột độ đo của 1 dòng ``results.csv``."""
    cm = confusion_matrix(y_true, y_pred)
    main, f1 = scores(cm)
    return {"n": int(cm.sum()), **main, **bootstrap_std(y_true, y_pred, n_boot, seed),
            **{f"f1_{c}": v for c, v in zip(CLASS_NAMES, f1)}, "cm": json.dumps(cm.tolist())}


def summary_table(results: pd.DataFrame, split: str, scheme: str) -> pd.DataFrame:
    """Bảng "mean ± std" cho slide, sắp theo macro-F1 giảm dần."""
    r = results[(results.split == split) & (results.scheme == scheme)].sort_values("f1_macro", ascending=False)
    table = r[["model", "config"]].copy()
    for m in METRICS:
        table[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(r[m], r[f"{m}_std"])]
    return table.reset_index(drop=True)


def plot_confusion(cm, title: str = "", ax=None):
    """Ma trận nhầm lẫn chuẩn hoá theo hàng (= recall từng lớp), ô ghi cả số ảnh."""
    import matplotlib.pyplot as plt
    cm = np.array(json.loads(cm) if isinstance(cm, str) else cm)
    show = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(show, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{show[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if show[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(cm)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(cm)), CLASS_NAMES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title, fontsize=10)
    return ax


def top_confusions(cm, k: int = 5) -> pd.DataFrame:
    """Các cặp (thật -> đoán) nhầm nhiều nhất, vd. Half_Ripe -> Ripe."""
    cm = np.array(json.loads(cm) if isinstance(cm, str) else cm)
    rows = [{"that": CLASS_NAMES[i], "doan": CLASS_NAMES[j], "so_anh": int(cm[i, j]),
             "ti_le_trong_lop": round(cm[i, j] / max(cm[i].sum(), 1), 3)}
            for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    return pd.DataFrame(rows, columns=["that", "doan", "so_anh", "ti_le_trong_lop"]) \
        .sort_values("so_anh", ascending=False).head(k).reset_index(drop=True)
