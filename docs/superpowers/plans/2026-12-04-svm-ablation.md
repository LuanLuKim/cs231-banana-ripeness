# Nhánh SVM: 4 mô hình ablation (màu / HOG / màu+HOG / +thống kê) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thay 2 notebook SVM hiện tại (`svm_color` RGB, `hog_svm`) bằng 4 notebook riêng — `svm_color`, `svm_hog`, `svm_hog_color`, `svm_full_plus` — dùng chung code trong `src/`, mỗi notebook train cả có mask và không mask, để đo đóng góp của màu, hình dạng và thống kê.

**Architecture:** `src/features.py` tính 5 khối đặc trưng (histogram 3D HSV, thống kê HSV, HOG gray, HOG rgb, thống kê HOG) và cache ra `.npz`. `src/svm.py` (mới) chứa định nghĩa mô hình → khối, bộ cân bằng khối, GridSearchCV và vòng lặp thí nghiệm trả về `results.csv` đúng định dạng `src/evaluate.py`. Mỗi notebook chỉ đặt tham số, gọi `src`, vẽ hình và xem kết quả.

**Tech Stack:** Python 3.12, numpy, opencv, scikit-image (`hog`), scikit-learn (`SVC`, `GridSearchCV`, `PredefinedSplit`), joblib, tqdm, pytest.

**Spec:** Không có file spec riêng; các quyết định đã chốt với người dùng trong hội thoại ngày 2026-12-04, chép lại ở mục *Quyết định đã chốt* dưới đây.

## Quyết định đã chốt (spec)

| # | Quyết định |
|---|---|
| D1 | 4 mô hình, **mỗi mô hình 1 notebook riêng** trong `notebooks/<tên>/<tên>.ipynb` + `README.md` |
| D2 | `svm_color` = chỉ histogram 3D HSV 12×12×12 = 1728 chiều (**bỏ** 18 thống kê) |
| D3 | `svm_hog` = chỉ HOG 1764 chiều (gray và rgb như notebook `hog_svm` cũ) |
| D4 | `svm_hog_color` = HOG + histogram 3D HSV |
| D5 | `svm_full_plus` = HOG + histogram 3D HSV + khối *plus* = 18 thống kê HSV + 16 thống kê HOG |
| D6 | 16 thống kê HOG = 9 bin hướng gradient toàn cục + 6 thống kê độ lớn gradient + 1 mật độ cạnh, tính trong mask |
| D7 | Mỗi notebook train **cả** `use_mask=True` và `use_mask=False`, có bảng so sánh mask / không mask |
| D8 | Không dùng `C ≥ 10` ở bất kỳ lưới nào (Kaggle chạy quá chậm) |
| D9 | Ghép khối có cân bằng: mỗi khối đóng góp ngang nhau vào khoảng cách |
| D10 | 4 notebook SVM chạy **trên máy local** với data thật; `resnet18` và `compare` chạy trên Kaggle |

## Global Constraints

- Commit chỉ gồm `src/`, `notebooks/`, `README.md` (và `.gitignore` nếu cần). Không commit `tests/`, `docs/`, script phụ.
- Tác giả commit: `LuanLuKim <kimluanlu95@gmail.com>`, **không** có dòng `Co-Authored-By` / `Claude-Session`. Push bằng `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push`.
- Không ghi tên thành viên trong repo; gọi phần việc theo tên mô hình.
- Notebook clone nhánh `main` (không còn `simplify`).
- Comment, docstring, README, log in ra: tiếng Việt, cùng giọng văn hiện có.
- Định dạng `results.csv` giữ nguyên các cột bắt buộc trong docstring `src/evaluate.py`; cột thêm được phép.
- `SVC(class_weight="balanced", cache_size=500, max_iter=1_000_000, random_state=42)`; scoring `f1_macro`; CV = `PredefinedSplit(cv_fold_<scheme>)`.
- Lưới tham số (D8): linear `C ∈ {0.001, 0.01, 0.1, 1}`; RBF `C ∈ {0.3, 1, 3}` × `gamma ∈ {"scale", 1e-4, 1e-3}`.
- HOG cố định: ảnh 128×128, 9 hướng, cell 16×16, block 2×2, `block_norm="L2-Hys"` → 1764 chiều.
- Histogram HSV: `cv2.COLOR_RGB2HSV_FULL` (H, S, V đều 0..255), `bins=12`.

## Review Focus

1. Ảnh có mask rỗng (Otsu thất bại, ~0,2% ảnh) → mọi khối tính trên cả ảnh, vector đúng độ dài, không NaN. Test: `test_blocks_empty_mask` (Task 1, Task 2).
2. Ảnh phẳng một màu (gradient = 0) → thống kê HOG hữu hạn: histogram hướng toàn 0, skewness 0, mật độ cạnh 0. Test: `test_hog_stats_flat_image` (Task 2).
3. Cache đặc trưng cũ sau khi manifest đổi (khác số ảnh / thứ tự) → phải tính lại, không dùng nhầm. Test: `test_cache_invalidated_by_ids` (Task 3).
4. Tham số tốt nhất nằm ở mép lưới (do bỏ `C ≥ 10`, vd. RBF chọn `C=3`) → có cột `best_at_edge=True` và log cảnh báo, để biết lưới đang chặn. Test: `test_run_flags_grid_edge` (Task 4).
5. NaN / inf trong ma trận đặc trưng làm `SVC` lỗi khó hiểu → `extract_features` kiểm tra `np.isfinite` và báo tên khối. Test: `test_blocks_finite` (Task 3).

---

## File Structure

| File | Trách nhiệm |
|---|---|
| `src/features.py` (sửa) | 5 khối đặc trưng + trích song song + cache `.npz` + hình minh hoạ |
| `src/svm.py` (tạo) | Mô hình → khối, `BlockWeights`, lưới tham số, `fit_svm`, `run_experiments`, bảng mask/không mask |
| `notebooks/svm_color/` (sửa) | Notebook + README cho D2 |
| `notebooks/svm_hog/` (đổi tên từ `hog_svm/`) | Notebook + README cho D3 |
| `notebooks/svm_hog_color/` (tạo) | Notebook + README cho D4 |
| `notebooks/svm_full_plus/` (tạo) | Notebook + README cho D5 |
| `notebooks/compare.ipynb`, `notebooks/resnet18/resnet18.ipynb` (sửa) | Clone `main`; compare đọc 5 file kết quả, thêm bảng mask |
| `README.md` (sửa) | Bảng mô hình, cấu trúc thư mục, mục "Nhánh SVM" dùng chung |
| `tests/test_pipeline.py` (sửa, **không commit**) | Test các khối và `src/svm.py` |

---

### Task 1: Khối màu HSV tách riêng (histogram 3D và thống kê)

**Files:**
- Modify: `src/features.py` (thay `hsv_features` hiện tại)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `to_hsv(rgb: np.ndarray) -> np.ndarray` (giữ nguyên)
  - `histogram_stats(p: np.ndarray) -> np.ndarray` (giữ nguyên, 6 giá trị)
  - `hsv_hist(rgb, mask=None, bins=12) -> np.ndarray` — `float32`, dài `bins**3`, tổng = 1
  - `hsv_stats(rgb, mask=None) -> np.ndarray` — `float32`, dài 18, thứ tự `[H×6, S×6, V×6]`
  - `STAT_NAMES` (giữ nguyên), `HSV_CHANNELS = ["H", "S", "V"]`

- [ ] **Step 1: Viết test**

```python
def test_hsv_blocks():
    rgb = np.random.default_rng(0).integers(0, 256, (50, 60, 3), dtype=np.uint8)
    h = hsv_hist(rgb)
    assert h.shape == (12 ** 3,) and h.dtype == np.float32 and np.isclose(h.sum(), 1.0)
    assert hsv_stats(rgb).shape == (18,)
    yellow = np.full((10, 10, 3), (230, 200, 40), np.uint8)       # H ≈ 51° -> bin H thứ 1 (30-60°)
    assert np.argmax(hsv_hist(yellow)) // 144 == 1

def test_blocks_empty_mask():
    rgb = np.random.default_rng(1).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    empty = np.zeros((40, 40), bool)
    assert np.allclose(hsv_hist(rgb, empty), hsv_hist(rgb, None))
    assert np.isfinite(hsv_stats(rgb, empty)).all()
```

- [ ] **Step 2: Chạy, xác nhận FAIL** — `python -m pytest -q tests/test_pipeline.py -k "hsv_blocks or empty_mask"` → `ImportError: cannot import name 'hsv_hist'`.
- [ ] **Step 3: Viết `hsv_hist`, `hsv_stats`** trong `src/features.py`, tách từ `hsv_features` hiện có (lượng tử hoá `(v * bins) >> 8`, `np.bincount` 3D; thống kê trên histogram 256 mức từng kênh). Mask rỗng hoặc `None` → dùng cả ảnh. Xoá `hsv_features`.
- [ ] **Step 4: Chạy lại** → PASS.
- [ ] **Step 5: Commit** — `git add src/features.py` · `"features: tách histogram 3D HSV và 18 thống kê HSV thành 2 khối"`.

---

### Task 2: Khối HOG và thống kê HOG

**Files:**
- Modify: `src/features.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - Hằng số `HOG_SIZE = 128`, `HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")`
  - `prepare_hog(rgb, mask=None) -> np.ndarray` — tô trắng nền ngoài mask (nếu mask khác rỗng), resize 128×128 `INTER_AREA` (chép từ notebook `hog_svm`)
  - `hog_features(rgb, mask=None, color_mode="gray") -> np.ndarray` — `float32`, dài 1764; `color_mode ∈ {"gray", "rgb"}` (`"rgb"`: `channel_axis=-1`)
  - `hog_stats(rgb, mask=None) -> np.ndarray` — `float32`, dài 16: `[9 bin hướng | 6 thống kê độ lớn | mật độ cạnh]`
  - `HOG_STAT_NAMES` (16 tên: `ori_00..ori_08`, `mag_<STAT_NAMES>`, `edge_density`)

**Thuật toán `hog_stats`** (signature không tự quyết định được):
1. `g = gray(prepare_hog(rgb, mask))` dạng `float32`; `gx, gy = cv2.Sobel(g, CV_32F, 1, 0, ksize=1), cv2.Sobel(g, CV_32F, 0, 1, ksize=1)` (sai phân `[-1, 0, 1]` như HOG); `mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)`; `ang %= 180`.
2. Vùng tính: mask resize 128×128 `INTER_NEAREST`, rồi `cv2.erode` kernel 3×3, `iterations=3` (bỏ viền quả vừa bị tô trắng nền). Mask `None`, rỗng, hoặc rỗng sau khi erode → cả ảnh.
3. 9 bin hướng trên `[0, 180)`, trọng số = `mag`, chuẩn hoá tổng = 1 (tổng 0 → toàn 0).
4. `histogram_stats` của histogram 256 mức của `clip(mag, 0, 255).astype(uint8)`.
5. Mật độ cạnh = tỉ lệ pixel trong vùng có `mag > 32`.

- [ ] **Step 1: Viết test**

```python
def test_hog_blocks():
    rgb = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    for mode in ("gray", "rgb"):
        assert hog_features(rgb, None, mode).shape == (1764,)
    s = hog_stats(rgb)
    assert s.shape == (16,) and np.isclose(s[:9].sum(), 1.0) and 0 <= s[15] <= 1

def test_hog_stats_flat_image():
    s = hog_stats(np.full((224, 224, 3), 128, np.uint8))
    assert np.isfinite(s).all() and s[:9].sum() == 0 and s[15] == 0

def test_hog_stats_spots_raise_edges():                       # đốm nâu -> nhiều cạnh hơn vỏ trơn
    smooth = np.full((224, 224, 3), (230, 200, 40), np.uint8)
    spotty = smooth.copy()
    for x in range(20, 200, 25):
        cv2.circle(spotty, (x, x), 6, (90, 60, 20), -1)
    full = np.ones((224, 224), bool)
    assert hog_stats(spotty, full)[15] > hog_stats(smooth, full)[15]
```

Thêm vào `test_blocks_empty_mask`: `assert hog_stats(rgb, empty).shape == (16,) and np.isfinite(hog_stats(rgb, empty)).all()`.

- [ ] **Step 2: Chạy, xác nhận FAIL** (ImportError).
- [ ] **Step 3: Viết `prepare_hog`, `hog_features`, `hog_stats`** theo Interfaces và thuật toán trên.
- [ ] **Step 4: Chạy lại** → PASS.
- [ ] **Step 5: Commit** — `"features: thêm HOG và 16 thống kê HOG (hướng, độ lớn gradient, mật độ cạnh)"`.

---

### Task 3: Trích mọi khối song song và cache

**Files:**
- Modify: `src/features.py` (thay `extract_hsv_features`; sửa `plot_color_features`)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: các hàm khối của Task 1–2.
- Produces:
  - `BLOCKS = ("hsv_hist", "hsv_stats", "hog_gray", "hog_rgb", "hog_stats")`
  - `block_vector(block: str, rgb, mask) -> np.ndarray` — điều phối tới hàm khối tương ứng
  - `extract_features(df, blocks, use_mask=(True, False), cache_dir=None, n_jobs=-1) -> dict[tuple[str, bool], np.ndarray]` — khoá `(block, use_mask)`, ma trận `(len(df), dim)` `float32`. Đọc mỗi ảnh + mask **1 lần** cho mọi khối còn thiếu (joblib threads, thanh `tqdm` "Đặc trưng"). Kiểm tra `np.isfinite` từng ma trận, lỗi thì `ValueError` nêu tên khối.
  - Cache: nếu `cache_dir` khác `None`, mỗi khoá lưu `cache_dir/<block>_<mask|nomask>.npz` gồm `X` và `image_id`; khi đọc, chỉ dùng nếu `image_id` khớp đúng thứ tự `df.image_id`, ngược lại tính lại và ghi đè.
  - `plot_color_features(image_path, mask_path, bins=12, title="")` — giữ hình hiện có, đổi sang gọi `hsv_hist`.
  - `plot_hog_examples(df, n_per_class=1, seed=42)` — hình 2 hàng (ảnh đã `prepare_hog` / ảnh HOG `visualize=True`), 1 ảnh mỗi lớp, chép từ cell minh hoạ của `hog_svm`. Trả về `fig`.

- [ ] **Step 1: Viết test** (dùng fixture `data` sẵn có)

```python
def test_extract_and_cache(data, tmp_path):
    out, _ = data
    df = load_manifest(str(out))
    feats = extract_features(df, ["hsv_hist", "hog_stats"], use_mask=[True, False], cache_dir=tmp_path, n_jobs=1)
    assert feats["hsv_hist", True].shape == (len(df), 1728) and feats["hog_stats", False].shape == (len(df), 16)
    assert (tmp_path / "hsv_hist_mask.npz").exists()
    again = extract_features(df, ["hsv_hist"], use_mask=[True], cache_dir=tmp_path, n_jobs=1)
    assert np.array_equal(again["hsv_hist", True], feats["hsv_hist", True])

def test_cache_invalidated_by_ids(data, tmp_path):
    out, _ = data
    df = load_manifest(str(out))
    extract_features(df, ["hsv_stats"], use_mask=[True], cache_dir=tmp_path, n_jobs=1)
    sub = df.iloc[::-1].head(20).reset_index(drop=True)          # khác số ảnh và thứ tự
    X = extract_features(sub, ["hsv_stats"], use_mask=[True], cache_dir=tmp_path, n_jobs=1)["hsv_stats", True]
    assert X.shape == (20, 18)

def test_blocks_finite(data):
    out, _ = data
    feats = extract_features(load_manifest(str(out)), list(BLOCKS), use_mask=[True], n_jobs=1)
    assert all(np.isfinite(X).all() for X in feats.values())
```

Sửa `test_svm_and_evaluate`: lấy `X` từ `extract_features(df, ["hsv_hist"], use_mask=[True], n_jobs=1)["hsv_hist", True]`.

- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Viết `BLOCKS`, `block_vector`, `extract_features`, `plot_hog_examples`; sửa `plot_color_features`.** Cập nhật docstring đầu module: 5 khối, số chiều từng khối.
- [ ] **Step 4: Chạy toàn bộ** `MPLBACKEND=Agg python -m pytest -q tests` → PASS.
- [ ] **Step 5: Commit** — `"features: trích 5 khối đặc trưng 1 lần đọc ảnh, cache .npz theo image_id"`.

---

### Task 4: `src/svm.py` — mô hình, cân bằng khối, thí nghiệm

**Files:**
- Create: `src/svm.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `extract_features` dict từ Task 3; `evaluate` từ `src/evaluate.py`.
- Produces:
  - `MODELS: dict[str, list[str]]` — khối của từng mô hình, `"hog"` là chỗ thay bằng `hog_gray` / `hog_rgb`:
    `{"svm_color": ["hsv_hist"], "svm_hog": ["hog"], "svm_hog_color": ["hog", "hsv_hist"], "svm_full_plus": ["hog", "hsv_hist", "plus"]}`; `"plus"` = `hsv_stats` ‖ `hog_stats` ghép thành **1 khối** 34 chiều.
  - `uses_hog(model: str) -> bool`
  - `build_matrix(feats, model, use_mask, hog_mode=None) -> tuple[np.ndarray, tuple[int, ...]]` — ma trận ghép và kích thước từng khối theo thứ tự `MODELS[model]`.
  - `class BlockWeights(BaseEstimator, TransformerMixin)` với tham số `sizes: tuple[int, ...]`; `transform` nhân cột của khối `b` với `w_b = sqrt(D / (k * d_b))` (`D` = tổng số chiều, `k` = số khối). Một khối → `w = 1` (không đổi gì).
  - `PARAM_GRID = {"linear": {"C": [0.001, 0.01, 0.1, 1]}, "rbf": {"C": [0.3, 1, 3], "gamma": ["scale", 1e-4, 1e-3]}}`
  - `MAX_ITER = 1_000_000`
  - `fit_svm(X, y, folds, kernel, sizes, n_jobs=-1, desc="", seed=42) -> GridSearchCV` — `Pipeline(StandardScaler, BlockWeights(sizes), SVC(...))`, thanh tiến trình theo số lần fit (chuyển `tqdm_joblib` từ notebook `svm_color` sang đây).
  - `run_experiments(df, feats, model, use_mask=(True, False), kernels=("linear", "rbf"), schemes=("mixed", "external"), hog_modes=("gray", "rgb"), n_jobs=-1, seed=42) -> tuple[pd.DataFrame, dict]` — 1 dòng / (cách chia, cấu hình, tập đánh giá), y như vòng lặp notebook hiện tại. `config = f"{kernel}_{hog_mode}_{mask}"` nếu mô hình có HOG, ngược lại `f"{kernel}_{mask}"` (`mask` = `mask|nomask`). Cột thêm: `kernel, use_mask, hog_mode, n_features, best_params, cv_f1, cv_f1_std, n_iter, converged, best_at_edge, fit_seconds`. Dict thứ hai: `preds[(config, scheme)] = dự đoán trên mọi ảnh`. Log 1 dòng / cấu hình (như hiện tại) và cảnh báo khi `not converged` hoặc `best_at_edge`.
  - `best_at_edge` = `True` nếu `C` tốt nhất bằng min hoặc max của lưới, hoặc `gamma` số tốt nhất bằng min hoặc max của các giá trị số.
  - `mask_table(results, split="test", scheme="mixed") -> pd.DataFrame` — macro-F1, hàng = (kernel[, hog_mode]), cột = `use_mask`.

- [ ] **Step 1: Viết test**

```python
def test_block_weights_equalize():
    X = np.ones((3, 110), np.float32)
    w = BlockWeights(sizes=(100, 10)).fit(X).transform(X)
    assert np.isclose((w[0, :100] ** 2).sum(), (w[0, 100:] ** 2).sum())   # 2 khối đóng góp ngang nhau
    assert np.isclose((w[0] ** 2).sum(), 110)                             # tổng thang đo giữ nguyên
    assert np.allclose(BlockWeights(sizes=(110,)).fit(X).transform(X), X)

def test_build_matrix_full_plus():
    n = 5
    feats = {(b, True): np.zeros((n, d), np.float32) for b, d in
             [("hsv_hist", 1728), ("hsv_stats", 18), ("hog_gray", 1764), ("hog_stats", 16)]}
    X, sizes = build_matrix(feats, "svm_full_plus", True, "gray")
    assert sizes == (1764, 1728, 34) and X.shape == (n, 3526)

def test_run_flags_grid_edge(data):
    out, _ = data
    df = load_manifest(str(out))
    feats = extract_features(df, ["hsv_hist"], use_mask=[True], n_jobs=1)
    res, preds = run_experiments(df, feats, "svm_color", use_mask=[True], kernels=["linear"], schemes=["mixed"], n_jobs=1)
    assert {"best_at_edge", "converged", "n_features", "hog_mode"} <= set(res.columns)
    assert set(res.config) == {"linear_mask"} and ("linear_mask", "mixed") in preds
    assert res.f1_macro.min() > 0.8                                        # dữ liệu giả dễ
```

- [ ] **Step 2: Chạy, xác nhận FAIL** (`ModuleNotFoundError: src.svm`).
- [ ] **Step 3: Viết `src/svm.py`** theo Interfaces; docstring module giải thích ngắn: cân bằng khối, lưới không có `C ≥ 10`, `max_iter` là ngưỡng an toàn.
- [ ] **Step 4: Chạy toàn bộ test** → PASS.
- [ ] **Step 5: Commit** — `"svm: module dùng chung cho 4 mô hình SVM (ghép khối có cân bằng, GridSearch, results.csv)"`.

---

### Task 5: Bốn notebook SVM

**Files:**
- Modify: `notebooks/svm_color/svm_color.ipynb`, `notebooks/svm_color/README.md`
- Rename + rewrite: `git mv notebooks/hog_svm notebooks/svm_hog` → `svm_hog.ipynb`, `README.md`
- Create: `notebooks/svm_hog_color/svm_hog_color.ipynb` + `README.md`, `notebooks/svm_full_plus/svm_full_plus.ipynb` + `README.md`

**Interfaces:**
- Consumes: `extract_features`, `plot_color_features`, `plot_hog_examples` (Task 3); `MODELS`, `uses_hog`, `run_experiments`, `mask_table` (Task 4); `summary_table`, `plot_confusion`, `top_confusions` (`src/evaluate.py`).

Khung chung (4 notebook giống nhau, chỉ khác `MODEL` và cell minh hoạ):

| Cell | Nội dung |
|---|---|
| Tiêu đề | Mô hình, khối đặc trưng, số chiều, cách chạy local / Kaggle |
| Setup | Nếu có `/kaggle`: clone `main` vào `/tmp/code` (như hiện tại). Ngược lại: `sys.path.insert(0, "../..")`. Xoá `src.*` khỏi `sys.modules` |
| Tham số | `MODEL = "<tên>"`; `ON_KAGGLE`; `DATA_DIR` = đường dẫn Kaggle hiện có, hoặc `"../../outputs/kaggle_preprocessing/banana_preprocessed"` khi chạy local; `OUTPUT_DIR` = `/kaggle/working/<MODEL>` hoặc `../../outputs/<MODEL>`; `CACHE_DIR` = `None` trên Kaggle, `"../../outputs/features"` khi chạy local (4 notebook dùng chung cache); `USE_MASK = [True, False]`, `KERNELS`, `SCHEMES`, `HOG_MODES = ["gray", "rgb"]` (chỉ notebook có HOG), `N_JOBS = -1`, `SEED = 42` |
| Đọc dữ liệu | `load_manifest`, 2 bảng crosstab (giữ nguyên) |
| Đặc trưng | `extract_features(df, <các khối cần cho MODEL>, USE_MASK, CACHE_DIR, N_JOBS)`, in shape + thời gian; `svm_color` in thêm tỉ lệ ô histogram 3D luôn bằng 0 |
| Minh hoạ | `svm_color`: `plot_color_features` mỗi lớp; `svm_hog`: `plot_hog_examples` → `hog_examples.png`; 2 notebook kết hợp: cả hai |
| Train | `results, PREDS = run_experiments(...)`; lưu `results.csv` |
| Kết quả | `summary_table` (test mixed, external) + **`mask_table`** cho test và external (D7) |
| Tốt nhất theo val | Ma trận nhầm lẫn → `confusion_best.png`, F1 từng lớp, `top_confusions`, ảnh bị nhầm (giữ cell hiện có) |

README mỗi notebook: chạy local / Kaggle; khối đặc trưng và số chiều; số lần chạy (`svm_color` 8; `svm_hog`, `svm_hog_color`, `svm_full_plus` mỗi notebook 16 = 2 cách chia × 2 kernel × 2 HOG × 2 mask); tên cấu hình; file output. Phần giải thích dùng chung (lưới tham số, cân bằng khối, điều kiện dừng, hai cách chia) viết **1 lần** ở `README.md` gốc (Task 6) và link tới đó. Giữ mục *Công trình liên quan* của `svm_color` / `hog_svm` cũ trong README tương ứng.

- [ ] **Step 1: Viết 4 notebook + 4 README** theo khung trên.
- [ ] **Step 2: Kiểm tra cú pháp** — mọi cell code `ast.parse` được (bỏ dòng `!`/`%`); JSON đọc được bằng `json.load`.
- [ ] **Step 3: Chạy thử cả 4 notebook trên dữ liệu giả** — tạo dữ liệu bằng `make_fake` + `preprocess` vào thư mục scratch, chạy `jupyter nbconvert --to notebook --execute` (hoặc `papermill`) với `DATA_DIR` trỏ tới đó, `KERNELS=["linear"]`, `SCHEMES=["mixed"]` để nhanh. Expected: chạy hết, mỗi notebook ra `results.csv` có đủ cột của Task 4, cột `model` đúng tên.
- [ ] **Step 4: Commit** — `git add notebooks/svm_color notebooks/svm_hog notebooks/svm_hog_color notebooks/svm_full_plus` (kèm phần xoá `notebooks/hog_svm`) · `"notebooks: 4 notebook SVM (color, hog, hog_color, full_plus), train cả có mask và không mask"`.

---

### Task 6: Compare, ResNet18 và README gốc

**Files:**
- Modify: `notebooks/compare.ipynb`, `notebooks/resnet18/resnet18.ipynb` (chỉ dòng clone), `README.md`

- [ ] **Step 1: `resnet18.ipynb` và `compare.ipynb`: clone `-b main`** thay vì `-b simplify`.
- [ ] **Step 2: `compare.ipynb`**: tiêu đề "So sánh 5 mô hình"; `RESULT_FILES` có 5 khoá `svm_color`, `svm_hog`, `svm_hog_color`, `svm_full_plus`, `resnet18` (ví dụ đường dẫn `/kaggle/input/<notebook>/<tên>/results.csv`); thêm mục "Có mask và không mask": với mỗi mô hình SVM, chọn cấu hình tốt nhất theo val (mixed) **riêng cho từng giá trị `use_mask`**, bảng macro-F1 test và external (hàng = mô hình, cột = mask / không mask). ResNet18 không có cột `use_mask` → bỏ qua ở bảng này.
- [ ] **Step 3: `README.md`**: bảng mô hình (5 dòng); cây thư mục (`src/svm.py`, 4 thư mục notebook SVM); bảng phương pháp (thêm dòng HOG stats, ghép khối có cân bằng; dòng đặc trưng màu = histogram 3D HSV); mục mới **"Nhánh SVM"**: 4 mô hình × khối (bảng D2–D5), cân bằng khối `w_b = sqrt(D / (k·d_b))`, lưới tham số (không có `C ≥ 10`, lý do), `max_iter`, chạy local với cache `outputs/features/`, thứ tự chạy (4 SVM local → `resnet18` Kaggle → `compare` Kaggle, upload 4 `results.csv` làm Kaggle Dataset).
- [ ] **Step 4: Kiểm tra** — `compare.ipynb` chạy được với 4 `results.csv` giả từ Task 5 Step 3 (ResNet để trống): ra bảng tốt nhất và bảng mask.
- [ ] **Step 5: Commit** — `"compare: 5 mô hình + bảng có/không mask; resnet18, compare clone main; README nhánh SVM"`.

---

### Task 7: Chạy thật trên máy local (khi có data)

Không viết code. Làm khi người dùng đưa data vào `outputs/kaggle_preprocessing/banana_preprocessed`.

- [ ] **Step 1: Đo tốc độ** — 1 lần fit / tham số trên fold 0 (script đo trong scratchpad, đổi sang khối mới) cho cả 4 mô hình. Báo thời gian; nếu tổng ước tính > ~2 giờ thì hỏi người dùng trước khi chạy đủ.
- [ ] **Step 2: Chạy đủ 4 notebook** theo thứ tự `svm_color` → `svm_hog` → `svm_hog_color` → `svm_full_plus` (cache đặc trưng dùng lại giữa các notebook).
- [ ] **Step 3: Báo kết quả** — bảng tốt nhất theo val; các dòng `best_at_edge` / `converged=False`, nếu có.
- [ ] **Step 4: Push** (`git push` theo Global Constraints) **sau khi người dùng đồng ý**, để họ chạy `resnet18` và `compare` trên Kaggle.
