"""Đặc trưng màu: histogram từng kênh + 6 thống kê của histogram (66 chiều).

Với mỗi kênh của không gian màu (RGB hoặc HSV), chỉ tính trên pixel trong mask (nếu có):

1. Histogram ``bins`` bin, chuẩn hoá tổng = 1                                  -> 3 x 16 = 48 chiều
2. 6 thống kê tính trên histogram mịn (256 mức; kênh H của OpenCV: 180 mức), z ∈ [0, 1]
   (Gonzalez & Woods, *Digital Image Processing*, phần mô tả kết cấu bằng thống kê):
       mean m = Σ z·p(z)               std σ = sqrt(Σ (z - m)²·p(z))       skewness = μ3 / σ³
       energy = Σ p(z)²                smoothness = 1 - 1 / (1 + σ²)       entropy = -Σ p(z)·log2 p(z)
                                                                               -> 3 x 6 = 18 chiều

Tổng: 48 + 18 = **66 chiều**.

Kênh H là đại lượng vòng (0 và 179 đều là đỏ); chuối (xanh -> vàng -> nâu) gần như không có
pixel đỏ nên coi H tuyến tính là chấp nhận được.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .preprocess import read_mask, read_rgb

STAT_NAMES = ["mean", "std", "skewness", "energy", "smoothness", "entropy"]
CHANNELS = {"rgb": ["R", "G", "B"], "hsv": ["H", "S", "V"]}
LEVELS = {"rgb": [256, 256, 256], "hsv": [180, 256, 256]}


def histogram_stats(p: np.ndarray) -> np.ndarray:
    """6 thống kê của histogram chuẩn hoá ``p`` (L mức, tổng = 1), mức z = i / (L - 1)."""
    z = np.arange(len(p)) / (len(p) - 1)
    m = (z * p).sum()
    var = ((z - m) ** 2 * p).sum()
    sd = np.sqrt(var)
    skew = ((z - m) ** 3 * p).sum() / sd ** 3 if sd > 1e-8 else 0.0
    nz = p[p > 0]
    return np.array([m, sd, skew, (p ** 2).sum(), 1 - 1 / (1 + var), -(nz * np.log2(nz)).sum()])


def color_features(rgb: np.ndarray, mask: np.ndarray | None = None, space: str = "rgb", bins: int = 16) -> np.ndarray:
    """Vector 66 chiều của 1 ảnh: [histogram 3 kênh | 6 thống kê x 3 kênh].
    ``mask`` bool (True = chuối); ``None`` hoặc mask rỗng -> dùng cả ảnh."""
    img = rgb if space == "rgb" else cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    px = img[mask] if mask is not None and mask.any() else img.reshape(-1, 3)
    hists, stats = [], []
    for c, L in enumerate(LEVELS[space]):
        fine = np.bincount(px[:, c].astype(np.int64), minlength=L)[:L].astype(np.float64)
        fine /= max(fine.sum(), 1.0)
        # gộp L mức thành `bins` bin đều nhau
        bin_of = np.minimum(np.searchsorted(np.linspace(0, L, bins + 1), np.arange(L), side="right") - 1, bins - 1)
        hists.append(np.bincount(bin_of, weights=fine, minlength=bins))
        stats.append(histogram_stats(fine))
    return np.concatenate(hists + stats).astype(np.float32)


def feature_names(space: str = "rgb", bins: int = 16) -> list[str]:
    ch = CHANNELS[space]
    return [f"{c}_bin{b:02d}" for c in ch for b in range(bins)] + [f"{c}_{s}" for c in ch for s in STAT_NAMES]


def _one(image_path, mask_path, space, bins, use_mask):
    return color_features(read_rgb(image_path), read_mask(mask_path) if use_mask else None, space, bins)


def extract_color_features(df: pd.DataFrame, space: str = "rgb", bins: int = 16, use_mask: bool = True,
                           n_jobs: int = -1) -> np.ndarray:
    """Ma trận đặc trưng (số ảnh x 66) cho mọi dòng của manifest ``df`` (đường dẫn đầy đủ)."""
    rows = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(_one)(i, m, space, bins, use_mask) for i, m in zip(df.image_path, df.mask_path))
    return np.stack(rows)


def _all_variants(image_path, mask_path, spaces, use_mask, bins):
    rgb, mask = read_rgb(image_path), read_mask(mask_path)
    return [color_features(rgb, mask if m else None, s, bins) for s in spaces for m in use_mask]


def extract_all_color_features(df: pd.DataFrame, spaces=("rgb", "hsv"), use_mask=(True, False), bins: int = 16,
                               n_jobs: int = 16) -> dict:
    """Đọc mỗi ảnh 1 lần, tính mọi tổ hợp (không gian màu, có / không mask).
    Trả về dict {(space, use_mask): ma trận số ảnh x 66}. Nhanh hơn gọi ``extract_color_features`` nhiều lần.

    Dùng ``n_jobs`` luồng (thread) đọc ảnh song song: trên Kaggle, đọc file từ ``/kaggle/input`` chậm (CPU phần lớn
    ngồi chờ ổ đĩa), nên nhiều luồng cùng đọc nhanh hơn hẳn số process = số CPU."""
    rows = Parallel(n_jobs=n_jobs, batch_size=64, prefer="threads", verbose=1)(
        delayed(_all_variants)(i, m, spaces, use_mask, bins) for i, m in zip(df.image_path, df.mask_path))
    keys = [(s, m) for s in spaces for m in use_mask]
    return {k: np.stack([r[j] for r in rows]) for j, k in enumerate(keys)}


def plot_color_features(image_path: str, mask_path: str, bins: int = 16, title: str = ""):
    """Minh hoạ cho slide: ảnh | ảnh sau tách nền | histogram RGB | histogram HSV (liền: trong mask, chấm: cả ảnh)."""
    import matplotlib.pyplot as plt
    rgb, mask = read_rgb(image_path), read_mask(mask_path)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    ax[0].imshow(rgb)
    ax[0].set_title(title, fontsize=9)
    ax[1].imshow(np.where(mask[..., None], rgb, 0))
    ax[1].set_title("sau tách nền (Otsu kênh S)", fontsize=9)
    colors = {"R": "tab:red", "G": "tab:green", "B": "tab:blue", "H": "tab:orange", "S": "tab:purple", "V": "tab:gray"}
    for a, space in zip(ax[2:], ["rgb", "hsv"]):
        f_mask = color_features(rgb, mask, space, bins)
        f_full = color_features(rgb, None, space, bins)
        for c, name in enumerate(CHANNELS[space]):
            a.plot(f_mask[c * bins:(c + 1) * bins], color=colors[name], label=name)
            a.plot(f_full[c * bins:(c + 1) * bins], color=colors[name], ls=":", alpha=0.7)
        a.set_title(f"histogram {space.upper()} ({bins} bin/kênh)", fontsize=9)
        a.set_xlabel("bin")
        a.legend(fontsize=7)
    for a in ax[:2]:
        a.axis("off")
    fig.tight_layout()
    return fig
