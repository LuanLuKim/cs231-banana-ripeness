"""5 khối đặc trưng cho nhánh SVM. Mọi khối chỉ tính trên pixel trong mask (nếu có; mask rỗng -> cả ảnh).

| Khối        | Số chiều | Nội dung                                                                     |
|-------------|----------|------------------------------------------------------------------------------|
| hsv_hist    | 1728     | Histogram 3D (H, S, V), mỗi kênh 12 khoảng đều (bin H rộng 30°), tổng = 1     |
| hsv_stats   | 18       | 6 thống kê trên histogram 256 mức của từng kênh H, S, V                      |
| hog_gray    | 1764     | HOG trên ảnh xám 128x128 (nền ngoài mask tô trắng)                           |
| hog_rgb     | 1764     | HOG, mỗi pixel lấy gradient của kênh màu mạnh nhất                           |
| hog_stats   | 16       | 9 bin hướng gradient toàn cục + 6 thống kê độ lớn gradient + mật độ cạnh     |

HSV: ``cv2.COLOR_RGB2HSV_FULL`` -> H (sắc độ, góc 0-360° co về 0-255), S (độ bão hoà), V (độ sáng) đều 0..255.
Histogram 3D đếm theo tổ hợp (h, s, v), nên phân biệt được vd. vàng sáng (vỏ chín) với vàng tối (đốm nâu).

6 thống kê của 1 histogram chuẩn hoá p(z), z ∈ [0, 1] (Gonzalez & Woods, *Digital Image Processing*):
    mean m = Σ z·p(z)               std σ = sqrt(Σ (z - m)²·p(z))       skewness = μ3 / σ³
    energy = Σ p(z)²                smoothness = 1 - 1 / (1 + σ²)       entropy = -Σ p(z)·log2 p(z)

HOG: ảnh 128x128, 9 hướng, cell 16x16, block 2x2, L2-Hys -> 7 x 7 block x 4 cell x 9 = 1764 chiều.
Thống kê HOG tính từ gradient [-1, 0, 1] của ảnh xám, trong mask đã co 3 pixel (bỏ viền quả, nơi nền tô trắng
tạo cạnh giả). Khác HOG (phụ thuộc vị trí cell), chúng mô tả kết cấu chung của vỏ: đốm nâu, vết nhăn làm
gradient mạnh và nhiều hướng hơn vỏ trơn.

Lưu ý: H là góc trên vòng tròn màu (0 và 255 nằm sát nhau, đều là đỏ) nhưng mean / std / skewness tính
như số thường. Vỏ chuối nằm trong dải xanh lá - vàng - nâu, xa chỗ nối vòng nên ảnh hưởng không đáng kể.
Pixel gần xám / trắng (S ≈ 0) có H = 0; điều này chủ yếu gặp ở nền khi không dùng mask.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog
from tqdm.auto import tqdm

from .preprocess import CLASS_NAMES, read_mask, read_rgb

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


BLOCKS = ("hsv_hist", "hsv_stats", "hog_gray", "hog_rgb", "hog_stats")


def block_vector(block: str, rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Vector của 1 khối trong BLOCKS cho 1 ảnh."""
    if block == "hsv_hist":
        return hsv_hist(rgb, mask)
    if block == "hsv_stats":
        return hsv_stats(rgb, mask)
    if block in ("hog_gray", "hog_rgb"):
        return hog_features(rgb, mask, block.split("_")[1])
    if block == "hog_stats":
        return hog_stats(rgb, mask)
    raise ValueError(f"Khối không hợp lệ {block!r}, chọn trong {BLOCKS}")


def _cache_path(cache_dir, block: str, use_mask: bool) -> Path:
    return Path(cache_dir) / f"{block}_{'mask' if use_mask else 'nomask'}.npz"


def extract_features(
    df: pd.DataFrame,
    blocks,
    use_mask=(True, False),
    cache_dir=None,
    n_jobs: int = -1,
) -> dict[tuple[str, bool], np.ndarray]:
    """Trích các khối ``blocks`` cho mọi ảnh của ``df`` và mọi chế độ ``use_mask``.

    Trả về dict {(khối, use_mask): ma trận (số ảnh x số chiều của khối)}. Mỗi ảnh và mask chỉ đọc 1 lần cho mọi
    khối còn thiếu. Có ``cache_dir``: mỗi khối lưu ``<khối>_<mask|nomask>.npz`` kèm ``image_id``; lần sau chỉ dùng
    lại khi ``image_id`` khớp đúng thứ tự của ``df``, ngược lại tính lại và ghi đè.
    """
    for b in blocks:
        if b not in BLOCKS:
            raise ValueError(f"Khối không hợp lệ {b!r}, chọn trong {BLOCKS}")
    keys = [(b, m) for b in blocks for m in use_mask]
    ids = np.asarray(df.image_id.astype(str), dtype=str)
    feats, todo = {}, []
    for key in keys:
        path = _cache_path(cache_dir, *key) if cache_dir is not None else None
        if path is not None and path.exists():
            saved = np.load(path, allow_pickle=False)
            if np.array_equal(saved["image_id"], ids):
                feats[key] = saved["X"]
                continue
        todo.append(key)

    if todo:
        need_mask = any(m for _, m in todo)

        def _process(img_path: str, mask_path: str) -> list[np.ndarray]:
            rgb = read_rgb(img_path)
            mask = read_mask(mask_path) if need_mask else None
            return [block_vector(b, rgb, mask if m else None) for b, m in todo]

        jobs = Parallel(n_jobs=n_jobs, batch_size=32, prefer="threads", return_as="generator")(
            delayed(_process)(i, m) for i, m in zip(df.image_path, df.mask_path)
        )
        rows = list(tqdm(jobs, total=len(df), desc="Đặc trưng", unit="ảnh"))
        for j, key in enumerate(todo):
            X = np.stack([r[j] for r in rows]).astype(np.float32)
            if not np.isfinite(X).all():
                raise ValueError(f"Khối {key[0]} ({'mask' if key[1] else 'nomask'}) có NaN / inf")
            feats[key] = X
            if cache_dir is not None:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                np.savez(_cache_path(cache_dir, *key), X=X, image_id=ids)

    return {key: feats[key] for key in keys}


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


def plot_hog_examples(df: pd.DataFrame, n_per_class: int = 1, seed: int = 42):
    """Minh hoạ HOG: hàng trên ảnh đã tô trắng nền + resize, hàng dưới ảnh HOG (gray), ``n_per_class`` ảnh mỗi lớp."""
    import matplotlib.pyplot as plt

    rows = [r for label in CLASS_NAMES
            for r in df[df.label == label].sample(n_per_class, random_state=seed, replace=True).itertuples()]
    fig, axes = plt.subplots(2, len(rows), figsize=(3 * len(rows), 6), squeeze=False)
    for j, row in enumerate(rows):
        img = prepare_hog(read_rgb(row.image_path), read_mask(row.mask_path))
        _, vis = hog(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), visualize=True, **HOG_PARAMS)
        axes[0, j].imshow(img)
        axes[0, j].set_title(f"{row.dataset} | {row.label}", fontsize=8)
        axes[1, j].imshow(vis, cmap="gray")
        axes[1, j].set_title(f"HOG (cell {HOG_PARAMS['pixels_per_cell'][0]}px)", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    return fig
