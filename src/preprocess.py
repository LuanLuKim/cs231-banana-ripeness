"""Tiền xử lý: ảnh gốc của 3 dataset -> ảnh 224x224 + mask + manifest.csv (dùng chung cho cả nhóm).

Hàm chính ``preprocess(...)`` chạy lần lượt 6 bước:

1. Thu thập   : quét thư mục, nhãn = tên thư mục cha (ánh xạ về 4 lớp chung), bỏ ảnh augmented / synthetic.
2. Vân tay    : mỗi ảnh tính MD5 (trùng y hệt) và dHash 16x16 = 256 bit (trông gần giống).
3. Loại trùng :
   - cùng MD5 nhưng khác nhãn -> bỏ hết (không biết nhãn nào đúng); cùng MD5, cùng nhãn -> giữ 1;
   - dHash khác <= ``dup_thr`` bit và cùng nhãn -> giữ 1 ảnh độ phân giải cao nhất;
   - dHash gần giống nhưng khác nhãn -> KHÔNG tự xoá, ghi ra ``cross_label_pairs.csv`` để xem tay.
4. Gom nhóm   : 2 ảnh thuộc cùng 1 nhóm nếu
   - dHash khác <= ``group_thr`` bit (bất kể nhãn), hoặc
   - là 2 góc chụp của cùng 1 quả BananaID (ID quả lấy từ tên file ``<Giống>_<Nhãn>_<Góc>_<ID>``).
   Cả nhóm luôn nằm cùng 1 tập -> không rò rỉ.
5. Chia tập theo nhóm, phân tầng theo (nhãn, dataset):
   - ``split_mixed``    : train ~5/7, val ~1/7, test ~1/7 trên cả 3 dataset;
   - ``split_external`` : BananaImageBD = ``external`` (kiểm định ngoài), 2 dataset còn lại chia như trên;
   - ``cv_fold_*``      : 5 fold theo nhóm trên tập train (để chọn tham số), -1 với ảnh không thuộc train.
6. Lưu ảnh    : pad thành hình vuông (lặp pixel biên, không méo quả) -> resize -> PNG,
   và mask tách nền bằng ngưỡng Otsu trên kênh Saturation (HSV).

BananaImageBD và BananaRipeness_GitHub không có ID quả nên chỉ tách được ảnh gần trùng, không đảm bảo tách theo quả.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph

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

# BananaID đặt tên ảnh "<Giống>_<Nhãn>_<Góc>_<ID>", vd. Saba_Overripe_Bottom_0010.jpg (490 quả x 4 góc).
FRUIT_NAME = re.compile(r"^([A-Za-z]+)_(.+?)_(?:top|bottom|left|right)_(\d+)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Đọc ảnh
def read_rgb(path) -> np.ndarray:
    """Đọc ảnh thành RGB uint8 (đọc qua bytes để chạy được cả đường dẫn có dấu)."""
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Không đọc được ảnh {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    """Mask đã lưu -> mảng bool (True = chuối)."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) > 127


# ---------------------------------------------------------------------------
# 1. Thu thập
def collect_images(dataset_dirs: dict[str, str]) -> pd.DataFrame:
    """Bảng ``dataset, src_path, raw_label, label`` của mọi ảnh độ chín gốc."""
    rows = []
    for dataset, root in dataset_dirs.items():
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"{dataset}: không thấy thư mục {root}")
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            folders = str(path.relative_to(root).parent).lower()
            if any(word in folders for word in EXCLUDED_DIRS):
                continue
            raw_label = path.parent.name.lower().strip()
            if raw_label in LABEL_MAP:
                rows.append({"dataset": dataset, "src_path": str(path),
                             "raw_label": raw_label, "label": LABEL_MAP[raw_label]})
    if not rows:
        raise RuntimeError("Không thu thập được ảnh nào, kiểm tra lại dataset_dirs")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Vân tay
def dhash(gray: np.ndarray, size: int = 16) -> np.ndarray:
    """dHash: thu nhỏ thành size x (size+1), so sánh từng cặp pixel kề nhau theo hàng -> size*size bit."""
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def fingerprint(path: str):
    """(md5, dHash, rộng, cao) của 1 ảnh; None nếu không đọc được."""
    data = Path(path).read_bytes()
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return hashlib.md5(data).hexdigest(), dhash(gray), bgr.shape[1], bgr.shape[0]


# ---------------------------------------------------------------------------
# 3-4. Loại trùng và gom nhóm
def near_pairs(H: np.ndarray, max_bits: int):
    """Mọi cặp ảnh (I[k], J[k]), I < J, có dHash khác nhau <= ``max_bits`` bit."""
    # khoảng cách "hamming" của sklearn = tỉ lệ bit khác nhau, nên bán kính = max_bits / số bit
    graph = radius_neighbors_graph(H, radius=max_bits / H.shape[1] + 1e-9, metric="hamming")
    I, J = sparse.triu(graph, k=1).nonzero()
    return I, J


def connected_groups(n: int, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Id nhóm cho n ảnh: 2 ảnh cùng nhóm nếu nối được với nhau qua các cặp (I[k], J[k])."""
    graph = sparse.coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def drop_rows(df, H, drop, reason, removed):
    """Bỏ các dòng ``drop`` (mảng bool) khỏi df và H, ghi lại vào danh sách ``removed``."""
    removed.append(df.loc[drop, ["dataset", "src_path", "label"]].assign(reason=reason))
    return df[~drop].reset_index(drop=True), H[~drop]


def remove_duplicates(df: pd.DataFrame, H: np.ndarray, dup_thr: int):
    """Trả về (df còn lại, H còn lại, bảng ảnh bị bỏ, bảng cặp gần giống khác nhãn)."""
    removed = []

    # a. cùng MD5 nhưng khác nhãn: không biết nhãn nào đúng -> bỏ cả hai
    md5_many_labels = (df.groupby("md5")["label"].transform("nunique") > 1).to_numpy()
    df, H = drop_rows(df, H, md5_many_labels, "md5 trùng, khác nhãn", removed)

    # b. cùng MD5, cùng nhãn: giữ ảnh đầu tiên
    df, H = drop_rows(df, H, df.duplicated("md5").to_numpy(), "md5 trùng, cùng nhãn", removed)

    # c. gần giống (<= dup_thr bit) và cùng nhãn: mỗi cụm giữ ảnh có độ phân giải lớn nhất
    I, J = near_pairs(H, dup_thr)
    labels = df["label"].to_numpy()
    same_label = labels[I] == labels[J]
    cluster = connected_groups(len(df), I[same_label], J[same_label])
    by_size = pd.DataFrame({"cluster": cluster, "area": df.w * df.h}).sort_values("area", ascending=False)
    keep = by_size.drop_duplicates("cluster").index
    df, H = drop_rows(df, H, ~df.index.isin(keep), "gần giống, cùng nhãn", removed)

    # d. gần giống nhưng khác nhãn: chỉ ghi ra để xem tay
    I, J = near_pairs(H, dup_thr)
    labels = df["label"].to_numpy()
    cross = labels[I] != labels[J]
    I, J = I[cross], J[cross]
    cross_pairs = pd.DataFrame({
        "path_a": df.src_path.to_numpy()[I], "label_a": labels[I],
        "path_b": df.src_path.to_numpy()[J], "label_b": labels[J],
        "hamming": (H[I] != H[J]).sum(axis=1)})
    return df, H, pd.concat(removed, ignore_index=True), cross_pairs


def fruit_id(dataset: str, src_path: str):
    """ID quả chuối "BananaID|giống|nhãn|số" lấy từ tên file. Dataset khác hoặc tên không khớp -> None."""
    if dataset != "BananaID":
        return None
    m = FRUIT_NAME.match(Path(src_path).stem)
    return f"BananaID|{m[1].lower()}|{m[2].lower()}|{int(m[3])}" if m else None


def make_groups(df: pd.DataFrame, H: np.ndarray, group_thr: int) -> np.ndarray:
    """Id nhóm: nối các cặp ảnh gần trùng (<= ``group_thr`` bit) và các ảnh cùng ``fruit_id``."""
    I, J = near_pairs(H, group_thr)
    # mỗi quả: nối ảnh đầu tiên với các ảnh còn lại của quả đó.
    # .indices = vị trí dòng của từng quả; ảnh không có ID quả (None) bị groupby bỏ qua
    for rows in df.groupby("fruit_id").indices.values():
        I = np.append(I, np.full(len(rows) - 1, rows[0]))
        J = np.append(J, rows[1:])
    return connected_groups(len(df), I, J)


# ---------------------------------------------------------------------------
# 5. Chia tập
def take_one_fold(rows, strata, groups, n_splits, seed):
    """Tách ``rows`` thành (phần còn lại, 1 phần ~1/n_splits): lấy fold đầu tiên của StratifiedGroupKFold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, fold = next(sgkf.split(rows, strata[rows], groups[rows]))
    return rows[rest], rows[fold]


def split_train_val_test(df: pd.DataFrame, rows: np.ndarray, seed: int) -> np.ndarray:
    """Chia các dòng ``rows`` thành train / val / test: test = 1/7, val = 1/6 phần còn lại (~1/7 tổng)."""
    strata = (df.label + "|" + df.dataset).to_numpy()
    groups = df["group"].to_numpy()
    rest, test = take_one_fold(rows, strata, groups, 7, seed)
    train, val = take_one_fold(rest, strata, groups, 6, seed)
    split = np.full(len(df), "", dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    return split


def cv_folds(df: pd.DataFrame, split: np.ndarray, seed: int, n_folds: int = 5) -> np.ndarray:
    """Fold 0..4 cho ảnh train (theo nhóm, phân tầng theo nhãn x dataset), -1 cho ảnh khác."""
    folds = np.full(len(df), -1, dtype=int)
    train = np.flatnonzero(split == "train")
    strata = (df.label + "|" + df.dataset).to_numpy()[train]
    groups = df["group"].to_numpy()[train]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, fold) in enumerate(sgkf.split(train, strata, groups)):
        folds[train[fold]] = k
    return folds


def check_no_leakage(df: pd.DataFrame, split: np.ndarray, H: np.ndarray, group_thr: int, name: str) -> pd.DataFrame:
    """Báo lỗi nếu 1 nhóm / 1 MD5 / 1 quả nằm ở 2 tập, hoặc ảnh ngoài train gần giống ảnh train."""
    tmp = pd.DataFrame({"group": df.group, "md5": df.md5, "fruit": df.fruit_id, "split": split})
    for col in ["group", "md5", "fruit"]:
        assert (tmp.groupby(col)["split"].nunique() == 1).all(), f"[{name}] có {col} nằm ở 2 tập"

    nn = NearestNeighbors(n_neighbors=1, metric="hamming").fit(H[split == "train"])
    rows = []
    for part in ["val", "test", "external"]:
        if (split == part).any():
            bits = nn.kneighbors(H[split == part])[0][:, 0] * H.shape[1]
            assert bits.min() > group_thr, f"[{name}] tập {part} còn ảnh gần giống ảnh train"
            rows.append({"cach_chia": name, "tap": part, "so_anh": int((split == part).sum()),
                         "bit_gan_train_nhat": int(bits.min())})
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

    Các bước: kênh S -> làm mờ Gaussian 5x5 -> Otsu -> mở rồi đóng (elip 5x5) -> giữ các vùng liên thông
    >= 10% vùng lớn nhất -> lấp lỗ. Diện tích ngoài [min_area, max_area] -> coi là thất bại, dùng cả ảnh.
    Trả về (mask uint8 0/255, có thất bại hay không).
    """
    s = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]                     # bỏ nhãn 0 = nền
        big = np.flatnonzero(areas >= 0.10 * areas.max()) + 1
        m = np.isin(labels, big)
    m = ndimage.binary_fill_holes(m > 0).astype(np.uint8) * 255

    failed = not (min_area <= (m > 0).mean() <= max_area)
    return (np.full_like(m, 255) if failed else m), failed


def mean_hue(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Hue trung bình (độ, 0-360) của pixel đủ màu (S > 60, V > 50) trong mask."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    colorful = (hsv[..., 1] > 60) & (hsv[..., 2] > 50) & mask
    return float(hsv[..., 0][colorful].mean() * 2) if colorful.sum() >= 8 else float("nan")


def save_image_and_mask(src, image_out, mask_out, size):
    """Đọc ảnh gốc -> pad vuông -> resize -> lưu ảnh và mask. Trả về (diện tích mask, mask thất bại, hue)."""
    rgb = pad_square(read_rgb(src))
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    mask, failed = otsu_mask(rgb)
    Path(image_out).parent.mkdir(parents=True, exist_ok=True)
    Path(mask_out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(image_out, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(mask_out, mask)
    return float((mask > 0).mean()), failed, mean_hue(rgb, mask > 0)


# ---------------------------------------------------------------------------
def preprocess(dataset_dirs: dict[str, str], output_dir: str, image_size: int = 224, dup_thr: int = 6,
               group_thr: int = 16, external_dataset: str = "BananaImageBD", seed: int = 42,
               n_jobs: int = -1) -> pd.DataFrame:
    """Chạy toàn bộ tiền xử lý, lưu vào ``output_dir`` và trả về manifest (1 dòng / ảnh).

    ``output_dir`` sau khi chạy::

        manifest.csv              đường dẫn ảnh / mask (tương đối), nhãn, nhóm, ID quả, tập, fold, thông tin mask
        removed.csv               ảnh bị bỏ và lý do
        cross_label_pairs.csv     cặp ảnh gần giống nhưng khác nhãn (xem tay)
        images/<dataset>/<label>/<image_id>.png
        masks/<dataset>/<label>/<image_id>.png
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    parallel = Parallel(n_jobs=n_jobs, batch_size=32)

    # 1. Thu thập
    df = collect_images(dataset_dirs)
    print(f"[1] Thu thập: {len(df)} ảnh |", df.dataset.value_counts().to_dict())

    # 2. Vân tay
    fps = parallel(delayed(fingerprint)(p) for p in df.src_path)
    readable = np.array([f is not None for f in fps])
    df = df[readable].reset_index(drop=True)
    fps = [f for f in fps if f is not None]
    df["md5"] = [f[0] for f in fps]
    df["w"] = [f[2] for f in fps]
    df["h"] = [f[3] for f in fps]
    H = np.stack([f[1] for f in fps])                           # ma trận số ảnh x 256 bit
    print(f"[2] Đọc được {len(df)} ảnh, lỗi {int((~readable).sum())}")

    # 3. Loại trùng
    df, H, removed, cross_pairs = remove_duplicates(df, H, dup_thr)
    removed.to_csv(out / "removed.csv", index=False)
    cross_pairs.to_csv(out / "cross_label_pairs.csv", index=False)
    print(f"[3] Loại trùng: bỏ {len(removed)} ảnh, còn {len(df)} | {len(cross_pairs)} cặp gần giống khác nhãn")

    # 4. Gom nhóm
    df["fruit_id"] = [fruit_id(d, p) for d, p in zip(df.dataset, df.src_path)]
    df["group"] = make_groups(df, H, group_thr)
    n_bananaid, n_with_id = int((df.dataset == "BananaID").sum()), int(df.fruit_id.notna().sum())
    print(f"[4] {df.group.nunique()} nhóm, nhóm lớn nhất {df.group.value_counts().iloc[0]} ảnh | "
          f"BananaID: {df.fruit_id.nunique()} quả, {n_with_id}/{n_bananaid} ảnh có ID quả")
    if n_with_id < n_bananaid:
        print(f"    CẢNH BÁO: {n_bananaid - n_with_id} ảnh BananaID không tách được ID quả từ tên file")

    # 5. Chia tập
    all_rows = np.arange(len(df))
    mixed = split_train_val_test(df, all_rows, seed)
    # nhóm nào có ảnh của dataset ngoài thì cả nhóm sang "external", để không rò rỉ
    is_external = df["group"].isin(df.loc[df.dataset == external_dataset, "group"]).to_numpy()
    external = split_train_val_test(df, all_rows[~is_external], seed)
    external[is_external] = "external"
    for name, split in [("mixed", mixed), ("external", external)]:
        df[f"split_{name}"] = split
        df[f"cv_fold_{name}"] = cv_folds(df, split, seed)
        print(check_no_leakage(df, split, H, group_thr, name).to_string(index=False))
    print("[5] Chia tập xong, không rò rỉ")

    # 6. Lưu ảnh + mask
    df["label_idx"] = df.label.map(CLASS_NAMES.index)
    df["image_id"] = df.dataset + "_" + df.md5.str[:12]
    df["image_path"] = "images/" + df.dataset + "/" + df.label + "/" + df.image_id + ".png"
    df["mask_path"] = "masks/" + df.dataset + "/" + df.label + "/" + df.image_id + ".png"
    info = parallel(delayed(save_image_and_mask)(src, str(out / img), str(out / msk), image_size)
                    for src, img, msk in zip(df.src_path, df.image_path, df.mask_path))
    df["mask_area"], df["mask_failed"], df["hue"] = zip(*info)
    print(f"[6] Đã lưu {len(df)} ảnh + mask | mask thất bại {df.mask_failed.mean():.1%}")

    cols = ["image_id", "dataset", "label", "label_idx", "raw_label", "image_path", "mask_path", "group", "fruit_id",
            "split_mixed", "cv_fold_mixed", "split_external", "cv_fold_external",
            "mask_area", "mask_failed", "hue", "md5", "w", "h", "src_path"]
    manifest = df[cols]
    manifest.to_csv(out / "manifest.csv", index=False)
    return manifest


def load_manifest(data_dir: str) -> pd.DataFrame:
    """Đọc manifest.csv, đổi đường dẫn ảnh / mask thành đường dẫn đầy đủ theo ``data_dir``."""
    df = pd.read_csv(Path(data_dir) / "manifest.csv")
    df["image_path"] = [str(Path(data_dir) / p) for p in df.image_path]
    df["mask_path"] = [str(Path(data_dir) / p) for p in df.mask_path]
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
