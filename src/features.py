"""Đặc trưng màu RGB: histogram từng kênh + 6 thống kê của histogram (66 chiều).

Với mỗi kênh R, G, B, chỉ tính trên pixel trong mask (nếu có):

1. Histogram ``bins`` bin, chuẩn hoá tổng = 1                                  -> 3 x 16 = 48 chiều
2. 6 thống kê tính trên histogram mịn 256 mức, z ∈ [0, 1]
   (Gonzalez & Woods, *Digital Image Processing*, phần mô tả kết cấu bằng thống kê):
       mean m = Σ z·p(z)               std σ = sqrt(Σ (z - m)²·p(z))       skewness = μ3 / σ³
       energy = Σ p(z)²                smoothness = 1 - 1 / (1 + σ²)       entropy = -Σ p(z)·log2 p(z)
                                                                               -> 3 x 6 = 18 chiều

Tổng: 48 + 18 = **66 chiều**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from .preprocess import read_mask, read_rgb

CHANNELS = ["R", "G", "B"]
STAT_NAMES = ["mean", "std", "skewness", "energy", "smoothness", "entropy"]


def histogram_stats(p: np.ndarray) -> np.ndarray:
    """6 thống kê của histogram chuẩn hoá 256 mức (Gonzalez & Woods)."""
    z = np.linspace(0.0, 1.0, len(p))
    m = float((z * p).sum())
    diff = z - m
    var = float((diff ** 2 * p).sum())
    sd = np.sqrt(var)
    skew = float((diff ** 3 * p).sum() / (sd ** 3)) if sd > 1e-8 else 0.0
    nz = p[p > 0]
    return np.array([
        m,
        sd,
        skew,
        float((p ** 2).sum()),
        1.0 - 1.0 / (1.0 + var),
        float(-(nz * np.log2(nz)).sum()),
    ], dtype=np.float32)


def rgb_features(rgb: np.ndarray, mask: np.ndarray | None = None, bins: int = 16) -> np.ndarray:
    """Vector đặc trưng RGB của 1 ảnh: [histogram 3 kênh | 6 thống kê x 3 kênh]."""
    px = rgb[mask] if (mask is not None and mask.any()) else rgb.reshape(-1, 3)
    hists, stats = [], []

    for c in range(3):
        fine = np.bincount(px[:, c], minlength=256).astype(np.float64)   # histogram 256 mức
        fine /= max(fine.sum(), 1.0)
        hists.append(np.histogram(np.arange(256), bins=bins, range=(0, 256), weights=fine)[0])  # gộp về `bins` bin
        stats.append(histogram_stats(fine))

    return np.concatenate(hists + stats).astype(np.float32)


def feature_names(bins: int = 16) -> list[str]:
    return (
        [f"{c}_bin{b:02d}" for c in CHANNELS for b in range(bins)]
        + [f"{c}_{s}" for c in CHANNELS for s in STAT_NAMES]
    )


def extract_rgb_features(
    df: pd.DataFrame,
    use_mask: tuple[bool, ...] | list[bool] = (True, False),
    bins: int = 16,
    n_jobs: int = 16,
) -> dict[bool, np.ndarray]:
    """Đọc mỗi ảnh 1 lần, trích đặc trưng RGB cho các chế độ mask.
    Trả về dict {use_mask: ma trận (N_ảnh, 3*bins + 18)}.
    """
    need_mask = any(use_mask)

    def _process(img_path: str, mask_path: str) -> list[np.ndarray]:
        rgb = read_rgb(img_path)
        mask = read_mask(mask_path) if need_mask else None
        return [rgb_features(rgb, mask if m else None, bins=bins) for m in use_mask]

    jobs = Parallel(n_jobs=n_jobs, batch_size=64, prefer="threads", return_as="generator")(
        delayed(_process)(i, m) for i, m in zip(df.image_path, df.mask_path)
    )
    rows = list(tqdm(jobs, total=len(df), desc="Đặc trưng màu", unit="ảnh"))
    return {m: np.stack([r[j] for r in rows]) for j, m in enumerate(use_mask)}


def plot_color_features(image_path: str, mask_path: str, bins: int = 16, title: str = ""):
    """Minh hoạ: ảnh gốc | sau tách nền Otsu | histogram RGB (liền: mask, đứt: cả ảnh)."""
    import matplotlib.pyplot as plt

    rgb, mask = read_rgb(image_path), read_mask(mask_path)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))

    ax[0].imshow(rgb)
    ax[0].set_title(title, fontsize=9)
    ax[0].axis("off")

    ax[1].imshow(np.where(mask[..., None], rgb, 0))
    ax[1].set_title("Sau tách nền (Otsu)", fontsize=9)
    ax[1].axis("off")

    f_mask = rgb_features(rgb, mask, bins)
    f_full = rgb_features(rgb, None, bins)
    colors = {"R": "tab:red", "G": "tab:green", "B": "tab:blue"}

    for c, name in enumerate(CHANNELS):
        ax[2].plot(f_mask[c * bins:(c + 1) * bins], color=colors[name], label=name)
        ax[2].plot(f_full[c * bins:(c + 1) * bins], color=colors[name], ls=":", alpha=0.7)

    ax[2].set_title(f"Histogram RGB ({bins} bin/kênh)", fontsize=9)
    ax[2].set_xlabel("Bin")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return fig
