"""Đánh giá chung cho cả 3 mô hình (SVM màu, HOG + SVM, ResNet18).

Mỗi notebook mô hình lưu ``results.csv``: 1 dòng = 1 (mô hình, cấu hình, cách chia, tập đánh giá), các cột::

    model, config, scheme, split, n,
    accuracy, precision_macro, recall_macro, f1_macro,               (macro = trung bình đều 4 lớp)
    accuracy_std, precision_macro_std, recall_macro_std, f1_macro_std, (bootstrap 1000 lần trên tập đánh giá)
    f1_Unripe, f1_Half_Ripe, f1_Ripe, f1_Overripe, cm                 (cm = ma trận nhầm lẫn dạng JSON)
    + cột thêm tuỳ mô hình (best_params, cv_f1, seed, ...)

Notebook ``compare`` chỉ cần đọc và nối các file này.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .preprocess import CLASS_NAMES

METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
ALL_LABELS = list(range(len(CLASS_NAMES)))


def scores(y_true, y_pred) -> dict:
    """accuracy + precision / recall / F1 macro. Lớp không có ảnh thật nào thì bỏ khỏi trung bình macro."""
    present = np.unique(y_true)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}


def bootstrap_std(y_true, y_pred, n_boot: int = 1000, seed: int = 42) -> dict:
    """Độ lệch chuẩn của 4 độ đo khi lấy mẫu lại (có hoàn lại) tập đánh giá ``n_boot`` lần.

    Cho kết quả giống hệt việc gọi ``scores`` ``n_boot`` lần, nhưng tính bằng numpy cho mọi lần lấy mẫu
    cùng lúc (ma trận nhầm lẫn của từng lần lấy mẫu -> precision / recall / F1), nhanh hơn ~100 lần.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k, n = len(CLASS_NAMES), len(y_true)
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.integers(0, n, n) for _ in range(n_boot)])           # n_boot x n
    cell = y_true[idx] * k + y_pred[idx] + np.arange(n_boot)[:, None] * k * k
    cm = np.bincount(cell.ravel(), minlength=n_boot * k * k).reshape(n_boot, k, k).astype(float)

    tp, support, predicted = np.diagonal(cm, axis1=1, axis2=2), cm.sum(2), cm.sum(1)
    present = support > 0                                   # lớp có ảnh thật trong lần lấy mẫu đó
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=(support + predicted) > 0)

    def macro(v):
        return (v * present).sum(1) / present.sum(1)

    values = {"accuracy": tp.sum(1) / n, "precision_macro": macro(precision),
              "recall_macro": macro(recall), "f1_macro": macro(f1)}
    return {f"{m}_std": float(np.std(values[m], ddof=1)) for m in METRICS}


def evaluate(y_true, y_pred, n_boot: int = 1000, seed: int = 42) -> dict:
    """Mọi cột độ đo của 1 dòng ``results.csv``."""
    cm = confusion_matrix(y_true, y_pred, labels=ALL_LABELS)
    f1_per_class = f1_score(y_true, y_pred, labels=ALL_LABELS, average=None, zero_division=0)
    return {"n": len(y_true),
            **scores(y_true, y_pred),
            **bootstrap_std(y_true, y_pred, n_boot, seed),
            **{f"f1_{c}": f for c, f in zip(CLASS_NAMES, f1_per_class)},
            "cm": json.dumps(cm.tolist())}


def summary_table(results: pd.DataFrame, split: str, scheme: str) -> pd.DataFrame:
    """Bảng "mean ± std" cho slide, sắp theo macro-F1 giảm dần."""
    r = results[(results.split == split) & (results.scheme == scheme)].sort_values("f1_macro", ascending=False)
    table = r[["model", "config"]].copy()
    for m in METRICS:
        table[m] = [f"{mean:.3f} ± {std:.3f}" for mean, std in zip(r[m], r[f"{m}_std"])]
    return table.reset_index(drop=True)


def _as_array(cm) -> np.ndarray:
    """Ma trận nhầm lẫn từ chuỗi JSON (cột ``cm`` của results.csv) hoặc list."""
    return np.array(json.loads(cm) if isinstance(cm, str) else cm)


def plot_confusion(cm, title: str = "", ax=None):
    """Ma trận nhầm lẫn chuẩn hoá theo hàng (= recall từng lớp), ô ghi cả số ảnh."""
    import matplotlib.pyplot as plt
    cm = _as_array(cm)
    ratio = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{ratio[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if ratio[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(cm)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(cm)), CLASS_NAMES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title, fontsize=10)
    return ax


def top_confusions(cm, k: int = 5) -> pd.DataFrame:
    """Các cặp (thật -> đoán) nhầm nhiều nhất, vd. Half_Ripe -> Ripe."""
    cm = _as_array(cm)
    rows = [{"that": CLASS_NAMES[i], "doan": CLASS_NAMES[j], "so_anh": int(cm[i, j]),
             "ti_le_trong_lop": round(cm[i, j] / max(cm[i].sum(), 1), 3)}
            for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    table = pd.DataFrame(rows, columns=["that", "doan", "so_anh", "ti_le_trong_lop"])
    return table.sort_values("so_anh", ascending=False).head(k).reset_index(drop=True)
