"""Tiền xử lý: ảnh gốc của 3 dataset -> ảnh 224x224 + mask + manifest.csv (dùng chung cho cả nhóm).

Các bước của ``preprocess(...)``:

1. Thu thập: quét thư mục, nhãn = tên thư mục cha (ánh xạ về 4 lớp chung), bỏ ảnh augmented / synthetic.
2. Vân tay: mỗi ảnh tính MD5 (trùng tuyệt đối) và dHash 16x16 = 256 bit (gần giống).
3. Loại trùng:
   - MD5 trùng mà khác nhãn -> bỏ hết (không biết nhãn nào đúng); MD5 trùng cùng nhãn -> giữ 1.
   - dHash khác <= ``dup_thr`` bit và cùng nhãn -> giữ 1 ảnh độ phân giải cao nhất.
   - dHash gần giống nhưng khác nhãn -> KHÔNG tự xoá, ghi ra ``cross_label_pairs.csv`` để xem tay.
4. Gom nhóm: ảnh khác nhau <= ``group_thr`` bit (bất kể nhãn) thuộc cùng 1 nhóm -> cả nhóm nằm cùng 1 tập.
5. Chia tập theo nhóm, phân tầng theo (nhãn, dataset):
   - ``split_mixed``    : train ~5/7, val ~1/7, test ~1/7 trên cả 3 dataset.
   - ``split_external`` : BananaImageBD = ``external`` (kiểm định ngoài), 2 dataset còn lại chia như trên.
   - ``cv_fold_*``      : 5 fold theo nhóm trên tập train (để chọn tham số), -1 với ảnh không thuộc train.
   Kiểm tra: không nhóm / MD5 nào nằm ở 2 tập, ảnh val/test/external cách mọi ảnh train > ``group_thr`` bit.
6. Lưu ảnh: pad thành hình vuông (lặp pixel biên, không méo quả) -> resize ``image_size`` -> PNG,
   và mask tách nền Otsu trên kênh Saturation (HSV).

"Nhóm" là nhóm ảnh gần trùng theo dHash, KHÔNG phải ID từng quả chuối (các dataset không có ID quả).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

CLASS_NAMES = ["Unripe", "Half_Ripe", "Ripe", "Overripe"]

# tên thư mục gốc (viết thường) -> nhãn chung. Ánh xạ giữa các dataset là XẤP XỈ (nhất là Class A-D).
LABEL_MAP = {
    # BananaID
    "unripe": "Unripe", "half ripe": "Half_Ripe", "half_ripe": "Half_Ripe", "ripe": "Ripe", "overripe": "Overripe",
    # BananaImageBD
    "green": "Unripe", "semi ripe": "Half_Ripe", "semi-ripe": "Half_Ripe", "semi_ripe": "Half_Ripe",
    # BananaRipeness_GitHub
    "class a": "Unripe", "class b": "Half_Ripe", "class c": "Ripe", "class d": "Overripe",
}
EXCLUDED_DIRS = ["augmented", "augmentation", "synthetic", "varying illumination"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------------------
# 1. Thu thập
def collect_images(dataset_dirs: dict[str, str]) -> pd.DataFrame:
    """Bảng ``dataset, src_path, raw_label, label`` của mọi ảnh độ chín gốc."""
    rows = []
    for dataset, root in dataset_dirs.items():
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"{dataset}: không thấy thư mục {root}")
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            folders = [x.lower() for x in p.relative_to(root).parts[:-1]]
            if any(ex in f for f in folders for ex in EXCLUDED_DIRS):
                continue
            raw = p.parent.name.lower().strip()
            if raw in LABEL_MAP:
                rows.append({"dataset": dataset, "src_path": str(p), "raw_label": raw, "label": LABEL_MAP[raw]})
    if not rows:
        raise RuntimeError("Không thu thập được ảnh nào, kiểm tra lại dataset_dirs")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Vân tay
def read_rgb(path) -> np.ndarray:
    """Đọc ảnh thành RGB uint8 (đọc qua bytes để chạy được cả đường dẫn có dấu)."""
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Không đọc được ảnh {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    """Mask đã lưu -> mảng bool (True = chuối)."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) > 127


def dhash(gray: np.ndarray, size: int = 16) -> np.ndarray:
    """dHash: thu nhỏ thành (size x size+1), so sánh từng cặp pixel kề nhau -> size*size bit."""
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def _fingerprint(path: str):
    try:
        data = Path(path).read_bytes()
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return hashlib.md5(data).hexdigest(), dhash(gray), bgr.shape[1], bgr.shape[0]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3-4. Loại trùng và gom nhóm
def hamming_pairs(H: np.ndarray, max_bits: int):
    """Mọi cặp (i, j) với i < j có số bit khác nhau <= ``max_bits``. Trả về (I, J, số bit)."""
    if len(H) < 2:
        e = np.array([], dtype=int)
        return e, e, e
    n_bits = H.shape[1]
    nn = NearestNeighbors(radius=max_bits / n_bits + 1e-9, metric="hamming", algorithm="brute").fit(H)
    dist, idx = nn.radius_neighbors(H)
    I, J, D = [], [], []
    for i, (d, nb) in enumerate(zip(dist, idx)):
        keep = nb > i
        I.append(np.full(int(keep.sum()), i))
        J.append(nb[keep])
        D.append(np.rint(d[keep] * n_bits).astype(int))
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def connected_groups(n: int, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Union-find: id nhóm cho n phần tử, nối các cặp (I[k], J[k])."""
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(I, J):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    return np.array([find(i) for i in range(n)])


def remove_duplicates(df: pd.DataFrame, H: np.ndarray, dup_thr: int):
    """Trả về (df còn lại, H còn lại, bảng ảnh bị bỏ, bảng cặp gần giống khác nhãn)."""
    removed = []

    def drop(mask, reason):
        nonlocal df, H
        removed.append(df.loc[mask, ["dataset", "src_path", "label"]].assign(reason=reason))
        df, H = df[~mask].reset_index(drop=True), H[~mask]

    drop((df.groupby("md5")["label"].transform("nunique") > 1).to_numpy(), "md5 trùng, khác nhãn")
    drop(df.duplicated("md5").to_numpy(), "md5 trùng, cùng nhãn")

    I, J, _ = hamming_pairs(H, dup_thr)
    label = df["label"].to_numpy()
    same = label[I] == label[J]
    comp = connected_groups(len(df), I[same], J[same])
    order = pd.DataFrame({"comp": comp, "area": (df.w * df.h).to_numpy()}).sort_values(
        ["comp", "area"], ascending=[True, False], kind="stable")
    keep = order.drop_duplicates("comp").index.to_numpy()
    drop(~np.isin(np.arange(len(df)), keep), "gần giống, cùng nhãn")

    I, J, D = hamming_pairs(H, dup_thr)
    label = df["label"].to_numpy()
    cross = label[I] != label[J]
    cross_pairs = pd.DataFrame({
        "path_a": df.src_path.to_numpy()[I[cross]], "label_a": label[I[cross]],
        "path_b": df.src_path.to_numpy()[J[cross]], "label_b": label[J[cross]], "hamming": D[cross]})
    return df, H, pd.concat(removed, ignore_index=True), cross_pairs


# ---------------------------------------------------------------------------
# 5. Chia tập
def _first_fold(pool, strata, groups, n_splits, seed):
    """Tách ``pool`` thành (phần còn lại, 1 fold ~ 1/n_splits) theo nhóm, phân tầng theo strata."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, fold = next(sgkf.split(np.zeros(len(pool)), strata[pool], groups[pool]))
    return pool[rest], pool[fold]


def split_train_val_test(df: pd.DataFrame, pool: np.ndarray, seed: int) -> np.ndarray:
    """Chia các dòng ``pool`` thành train / val / test (test ~1/7, val ~1/6 phần còn lại)."""
    strata = (df.label + "|" + df.dataset).to_numpy()
    groups = df["group"].to_numpy()
    rest, test = _first_fold(pool, strata, groups, 7, seed)
    train, val = _first_fold(rest, strata, groups, 6, seed)
    out = np.full(len(df), "", dtype=object)
    out[train], out[val], out[test] = "train", "val", "test"
    return out


def cv_folds(df: pd.DataFrame, split: np.ndarray, seed: int, n_folds: int = 5) -> np.ndarray:
    """Fold 0..4 cho ảnh train (theo nhóm), -1 cho ảnh khác."""
    folds = np.full(len(df), -1, dtype=int)
    train = np.flatnonzero(split == "train")
    strata = (df.label + "|" + df.dataset).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(train)), strata[train], df["group"].to_numpy()[train])):
        folds[train[idx]] = k
    return folds


def check_no_leakage(df: pd.DataFrame, split: np.ndarray, H: np.ndarray, group_thr: int, name: str) -> pd.DataFrame:
    """Báo lỗi nếu 1 nhóm / 1 MD5 nằm ở 2 tập, hoặc ảnh ngoài train gần giống ảnh train."""
    tmp = pd.DataFrame({"group": df.group, "md5": df.md5, "split": split})
    assert (tmp.groupby("group")["split"].nunique() == 1).all(), f"[{name}] có nhóm nằm ở 2 tập"
    assert (tmp.groupby("md5")["split"].nunique() == 1).all(), f"[{name}] có MD5 nằm ở 2 tập"
    train = np.flatnonzero(split == "train")
    nn = NearestNeighbors(n_neighbors=1, metric="hamming", algorithm="brute").fit(H[train])
    rows = []
    for part in ("val", "test", "external"):
        idx = np.flatnonzero(split == part)
        if len(idx):
            d = nn.kneighbors(H[idx])[0][:, 0] * H.shape[1]
            assert d.min() > group_thr, f"[{name}] {part} còn ảnh gần giống ảnh train"
            rows.append({"cach_chia": name, "tap": part, "so_anh": len(idx), "bit_gan_train_nhat": int(d.min())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Ảnh + mask
def pad_square(rgb: np.ndarray) -> np.ndarray:
    """Pad thành hình vuông bằng cách lặp pixel biên (không làm méo quả chuối)."""
    h, w = rgb.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(rgb, top, s - h - top, left, s - w - left, cv2.BORDER_REPLICATE)


def otsu_mask(rgb: np.ndarray, min_area: float = 0.02, max_area: float = 0.95):
    """Tách nền bằng ngưỡng Otsu trên kênh Saturation (nền trắng / xám có S thấp, vỏ chuối S cao).

    Kênh S -> làm mờ Gaussian 5x5 -> Otsu -> mở rồi đóng (elip 5x5) -> giữ thành phần liên thông
    >= 10% thành phần lớn nhất -> lấp lỗ. Diện tích ngoài [min_area, max_area] -> coi là thất bại, dùng cả ảnh.
    Trả về (mask uint8 0/255, có thất bại hay không).
    """
    s = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        m = np.isin(lab, np.flatnonzero(areas >= 0.10 * areas.max()) + 1).astype(np.uint8) * 255
    # lấp lỗ: loang từ 4 góc (nền), phần không loang tới được là bên trong quả
    flood, ff = m.copy(), np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    for x, y in [(0, 0), (m.shape[1] - 1, 0), (0, m.shape[0] - 1), (m.shape[1] - 1, m.shape[0] - 1)]:
        if flood[y, x] == 0:
            cv2.floodFill(flood, ff, (x, y), 255)
    m = m | cv2.bitwise_not(flood)
    failed = not (min_area <= (m > 0).mean() <= max_area)
    return (np.full_like(m, 255) if failed else m), failed


def mean_hue(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Hue trung bình (độ, 0-360) của pixel đủ màu (S > 60, V > 50) trong mask."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] > 60) & (hsv[..., 2] > 50) & mask
    return float(hsv[..., 0][m].mean() * 2) if m.sum() >= 8 else float("nan")


def _save_one(src, img_out, mask_out, size):
    rgb = pad_square(read_rgb(src))
    if rgb.shape[0] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    mask, failed = otsu_mask(rgb)
    for p in (img_out, mask_out):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(img_out, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    cv2.imwrite(mask_out, mask)
    return float((mask > 0).mean()), failed, mean_hue(rgb, mask > 0)


# ---------------------------------------------------------------------------
def preprocess(dataset_dirs: dict[str, str], output_dir: str, image_size: int = 224, dup_thr: int = 6,
               group_thr: int = 16, external_dataset: str = "BananaImageBD", seed: int = 42,
               n_jobs: int = -1) -> pd.DataFrame:
    """Chạy toàn bộ tiền xử lý, lưu vào ``output_dir`` và trả về manifest (1 dòng / ảnh).

    ``output_dir`` sau khi chạy::

        manifest.csv              đường dẫn ảnh / mask (tương đối), nhãn, nhóm, tập, fold, thông tin mask
        removed.csv               ảnh bị bỏ và lý do
        cross_label_pairs.csv     cặp ảnh gần giống nhưng khác nhãn (xem tay)
        images/<dataset>/<label>/<image_id>.png
        masks/<dataset>/<label>/<image_id>.png
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    parallel = Parallel(n_jobs=n_jobs, batch_size=32)

    df = collect_images(dataset_dirs)
    print(f"[1] Thu thập: {len(df)} ảnh |", df.dataset.value_counts().to_dict())

    fps = parallel(delayed(_fingerprint)(p) for p in df.src_path)
    ok = np.array([f is not None for f in fps])
    df = df[ok].reset_index(drop=True)
    fps = [f for f in fps if f is not None]
    df["md5"], df["w"], df["h"] = [f[0] for f in fps], [f[2] for f in fps], [f[3] for f in fps]
    H = np.stack([f[1] for f in fps])
    print(f"[2] Đọc được {len(df)} ảnh, lỗi {int((~ok).sum())}")

    df, H, removed, cross_pairs = remove_duplicates(df, H, dup_thr)
    removed.to_csv(out / "removed.csv", index=False)
    cross_pairs.to_csv(out / "cross_label_pairs.csv", index=False)
    print(f"[3] Loại trùng: bỏ {len(removed)} ảnh, còn {len(df)} | {len(cross_pairs)} cặp gần giống khác nhãn")

    df["group"] = connected_groups(len(df), *hamming_pairs(H, group_thr)[:2])
    print(f"[4] {df.group.nunique()} nhóm, nhóm lớn nhất {df.group.value_counts().iloc[0]} ảnh")

    mixed = split_train_val_test(df, np.arange(len(df)), seed)
    is_ext = df["group"].isin(set(df.loc[df.dataset == external_dataset, "group"])).to_numpy()
    external = split_train_val_test(df, np.flatnonzero(~is_ext), seed)
    external[is_ext] = "external"
    for name, split in [("mixed", mixed), ("external", external)]:
        df[f"split_{name}"] = split
        df[f"cv_fold_{name}"] = cv_folds(df, split, seed)
        print(check_no_leakage(df, split, H, group_thr, name).to_string(index=False))
    print("[5] Chia tập xong, không rò rỉ")

    df["label_idx"] = df.label.map({c: i for i, c in enumerate(CLASS_NAMES)}).astype(int)
    df["image_id"] = df.dataset + "_" + df.md5.str[:12]
    df["image_path"] = "images/" + df.dataset + "/" + df.label + "/" + df.image_id + ".png"
    df["mask_path"] = "masks/" + df.dataset + "/" + df.label + "/" + df.image_id + ".png"
    res = parallel(delayed(_save_one)(s, str(out / i), str(out / m), image_size)
                   for s, i, m in zip(df.src_path, df.image_path, df.mask_path))
    df["mask_area"], df["mask_failed"], df["hue"] = zip(*res)
    print(f"[6] Đã lưu {len(df)} ảnh + mask | mask thất bại {df.mask_failed.mean():.1%}")

    cols = ["image_id", "dataset", "label", "label_idx", "raw_label", "image_path", "mask_path", "group",
            "split_mixed", "cv_fold_mixed", "split_external", "cv_fold_external",
            "mask_area", "mask_failed", "hue", "md5", "w", "h", "src_path"]
    manifest = df[cols]
    manifest.to_csv(out / "manifest.csv", index=False)
    return manifest


def load_manifest(data_dir: str) -> pd.DataFrame:
    """Đọc manifest.csv, đổi đường dẫn ảnh / mask thành đường dẫn đầy đủ theo ``data_dir``."""
    df = pd.read_csv(Path(data_dir) / "manifest.csv")
    for col in ("image_path", "mask_path"):
        df[col] = [str(Path(data_dir) / p) for p in df[col]]
    return df


def show_masks(manifest: pd.DataFrame, n_per_class: int = 3, seed: int = 42):
    """Lưới ảnh mẫu (mỗi dataset x mỗi lớp) với viền mask màu đỏ, để kiểm tra Otsu bằng mắt.
    ``manifest`` lấy từ ``load_manifest`` (đường dẫn đầy đủ)."""
    import matplotlib.pyplot as plt
    sample = manifest.groupby(["dataset", "label"]).sample(n_per_class, replace=True, random_state=seed)
    datasets = sorted(manifest.dataset.unique())
    ncols = len(CLASS_NAMES) * n_per_class
    fig, axes = plt.subplots(len(datasets), ncols, figsize=(1.6 * ncols, 1.9 * len(datasets)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, ds in enumerate(datasets):
        for c, label in enumerate(CLASS_NAMES):
            rows = sample[(sample.dataset == ds) & (sample.label == label)]
            for k, row in enumerate(rows.itertuples()):
                img = read_rgb(row.image_path)
                contours, _ = cv2.findContours(read_mask(row.mask_path).astype(np.uint8),
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                ax = axes[r, c * n_per_class + k]
                ax.imshow(cv2.drawContours(img.copy(), contours, -1, (255, 0, 0), 2))
                ax.set_title(f"{ds[:10]} | {label}" + (" | LỖI" if row.mask_failed else ""), fontsize=6)
    fig.tight_layout()
    return fig
