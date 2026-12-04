"""Đặc trưng màu HSV: histogram 3D (H, S, V) + 6 thống kê của histogram từng kênh (1746 chiều với 12 bin).

Ảnh RGB được đổi sang HSV bằng ``cv2.COLOR_RGB2HSV_FULL``: H (sắc độ, góc 0-360° co về 0-255),
S (độ bão hoà), V (độ sáng) đều là số nguyên 0..255. Chỉ tính trên pixel trong mask (nếu có):

1. Histogram 3D: mỗi kênh chia ``bins`` khoảng đều nhau, đếm số pixel rơi vào từng ô (h, s, v),
   chuẩn hoá tổng = 1. Giữ được tổ hợp giữa 3 kênh (vd. "vàng *và* tối" khác "vàng *và* sáng").
   Với 12 bin: mỗi bin H rộng 30°                                            -> 12 x 12 x 12 = 1728 chiều
2. 6 thống kê tính trên histogram mịn 256 mức của từng kênh H, S, V, z ∈ [0, 1]
   (Gonzalez & Woods, *Digital Image Processing*, phần mô tả kết cấu bằng thống kê):
       mean m = Σ z·p(z)               std σ = sqrt(Σ (z - m)²·p(z))       skewness = μ3 / σ³
       energy = Σ p(z)²                smoothness = 1 - 1 / (1 + σ²)       entropy = -Σ p(z)·log2 p(z)
                                                                               -> 3 x 6 = 18 chiều

Tổng: bins³ + 18 (12 bin -> **1746 chiều**).

Lưu ý: H là góc trên vòng tròn màu (0 và 255 nằm sát nhau, đều là đỏ) nhưng mean / std / skewness tính
như số thường. Vỏ chuối nằm trong dải xanh lá - vàng - nâu, xa chỗ nối vòng nên ảnh hưởng không đáng kể.
Pixel gần xám / trắng (S ≈ 0) có H = 0; điều này chủ yếu gặp ở nền khi không dùng mask.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog
from tqdm.auto import tqdm

from .preprocess import read_mask, read_rgb

HSV_CHANNELS = ["H", "S", "V"]
STAT_NAMES = ["mean", "std", "skewness", "energy", "smoothness", "entropy"]

# HOG: ảnh 128x128, cell 16x16 -> lưới 8x8 cell, block 2x2 cell -> 7x7 block x 4 cell x 9 hướng = 1764 chiều
HOG_SIZE = 128
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
HOG_STAT_NAMES = [f"ori_{b:02d}" for b in range(9)] + [f"mag_{s}" for s in STAT_NAMES] + ["edge_density"]
EDGE_THRESHOLD = 32        # độ lớn gradient (thang 0-255) để coi 1 pixel là cạnh
ERODE_ITERATIONS = 3       # co mask 3 pixel: bỏ viền quả (chỗ nền vừa bị tô trắng tạo cạnh giả)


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


def to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 -> HSV uint8, cả 3 kênh 0..255 (H dùng đủ 0-255 thay vì 0-179 của COLOR_RGB2HSV)."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)


def _hsv_pixels(rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Các pixel HSV (N x 3) trong mask; mask None hoặc rỗng -> cả ảnh."""
    hsv = to_hsv(rgb)
    return hsv[mask] if (mask is not None and mask.any()) else hsv.reshape(-1, 3)


def hsv_hist(rgb: np.ndarray, mask: np.ndarray | None = None, bins: int = 12) -> np.ndarray:
    """Histogram 3D (H, S, V), mỗi kênh ``bins`` khoảng đều, chuẩn hoá tổng = 1 -> bins³ chiều."""
    q = (_hsv_pixels(rgb, mask).astype(np.int64) * bins) >> 8               # 0..255 -> 0..bins-1
    joint = np.bincount((q[:, 0] * bins + q[:, 1]) * bins + q[:, 2], minlength=bins ** 3).astype(np.float64)
    return (joint / max(joint.sum(), 1.0)).astype(np.float32)


def hsv_stats(rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """6 thống kê trên histogram 256 mức của từng kênh H, S, V -> 18 chiều [H x 6, S x 6, V x 6]."""
    px = _hsv_pixels(rgb, mask)
    stats = []
    for c in range(3):
        fine = np.bincount(px[:, c], minlength=256).astype(np.float64)
        stats.append(histogram_stats(fine / max(fine.sum(), 1.0)))
    return np.concatenate(stats).astype(np.float32)


def prepare_hog(rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Tô trắng nền ngoài mask (nếu mask khác rỗng) rồi resize về HOG_SIZE x HOG_SIZE."""
    if mask is not None and mask.any():
        rgb = np.where(mask[..., None], rgb, 255).astype(np.uint8)
    return cv2.resize(rgb, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA)


def hog_features(rgb: np.ndarray, mask: np.ndarray | None = None, color_mode: str = "gray") -> np.ndarray:
    """Vector HOG 1764 chiều. gray: HOG trên ảnh xám; rgb: mỗi pixel lấy gradient của kênh mạnh nhất."""
    img = prepare_hog(rgb, mask)
    if color_mode == "gray":
        return hog(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), **HOG_PARAMS).astype(np.float32)
    if color_mode == "rgb":
        return hog(img, channel_axis=-1, **HOG_PARAMS).astype(np.float32)
    raise ValueError(f"color_mode phải là 'gray' hoặc 'rgb', nhận {color_mode!r}")


def hog_stats(rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """16 thống kê gradient trong mask: [9 bin hướng toàn cục | 6 thống kê độ lớn | mật độ cạnh].

    Khác HOG (phụ thuộc vị trí cell), các thống kê này mô tả kết cấu chung của vỏ: đốm nâu, vết nhăn làm
    gradient mạnh và nhiều hướng hơn vỏ trơn.
    """
    g = cv2.cvtColor(prepare_hog(rgb, mask), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)                       # sai phân [-1, 0, 1] như HOG
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang %= 180.0

    region = np.ones(g.shape, bool)
    if mask is not None and mask.any():
        small = cv2.resize(mask.astype(np.uint8), (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_NEAREST)
        small = cv2.erode(small, np.ones((3, 3), np.uint8), iterations=ERODE_ITERATIONS).astype(bool)
        if small.any():
            region = small
    m, a = mag[region], ang[region]

    ori = np.histogram(a, bins=9, range=(0, 180), weights=m)[0]
    ori = ori / ori.sum() if ori.sum() > 0 else np.zeros(9)
    fine = np.bincount(np.clip(m, 0, 255).astype(np.uint8), minlength=256).astype(np.float64)
    return np.concatenate([ori, histogram_stats(fine / max(fine.sum(), 1.0)),
                           [(m > EDGE_THRESHOLD).mean()]]).astype(np.float32)


def feature_names(bins: int = 12) -> list[str]:
    return (
        [f"h{h:02d}_s{s:02d}_v{v:02d}" for h in range(bins) for s in range(bins) for v in range(bins)]
        + [f"{c}_{s}" for c in HSV_CHANNELS for s in STAT_NAMES]
    )


def extract_hsv_features(
    df: pd.DataFrame,
    use_mask: tuple[bool, ...] | list[bool] = (True, False),
    bins: int = 12,
    n_jobs: int = 16,
) -> dict[bool, np.ndarray]:
    """Đọc mỗi ảnh 1 lần, trích đặc trưng HSV cho các chế độ mask.
    Trả về dict {use_mask: ma trận (N_ảnh, bins³ + 18)}.
    """
    need_mask = any(use_mask)

    def _process(img_path: str, mask_path: str) -> list[np.ndarray]:
        rgb = read_rgb(img_path)
        mask = read_mask(mask_path) if need_mask else None
        return [np.concatenate([hsv_hist(rgb, mask if m else None, bins), hsv_stats(rgb, mask if m else None)]) for m in use_mask]

    jobs = Parallel(n_jobs=n_jobs, batch_size=64, prefer="threads", return_as="generator")(
        delayed(_process)(i, m) for i, m in zip(df.image_path, df.mask_path)
    )
    rows = list(tqdm(jobs, total=len(df), desc="Đặc trưng HSV", unit="ảnh"))
    return {m: np.stack([r[j] for r in rows]) for j, m in enumerate(use_mask)}


def plot_color_features(image_path: str, mask_path: str, bins: int = 12, title: str = ""):
    """Minh hoạ: ảnh gốc | sau tách nền Otsu | phân bố H, S, V lấy từ histogram 3D (liền: mask, chấm: cả ảnh)."""
    import matplotlib.pyplot as plt

    rgb, mask = read_rgb(image_path), read_mask(mask_path)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))

    ax[0].imshow(rgb)
    ax[0].set_title(title, fontsize=9)
    ax[0].axis("off")

    ax[1].imshow(np.where(mask[..., None], rgb, 0))
    ax[1].set_title("Sau tách nền (Otsu)", fontsize=9)
    ax[1].axis("off")

    colors = {"H": "tab:purple", "S": "tab:orange", "V": "tab:gray"}
    for m, ls in [(mask, "-"), (None, ":")]:
        joint = hsv_hist(rgb, m, bins).reshape(bins, bins, bins)
        for c, name in enumerate(HSV_CHANNELS):
            marginal = joint.sum(axis=tuple(a for a in range(3) if a != c))   # cộng 2 trục còn lại
            ax[2].plot(marginal, color=colors[name], ls=ls, label=name if ls == "-" else None)

    ax[2].set_title(f"Histogram 3D {bins}³ chiếu lên từng kênh", fontsize=9)
    ax[2].set_xlabel("Bin")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return fig
