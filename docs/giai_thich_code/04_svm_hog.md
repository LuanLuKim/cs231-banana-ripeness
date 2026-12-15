# SVM tuyến tính trên HOG

[Mục lục](README.md) · [Notebook gốc](../../notebooks/svm_hog/svm_hog.ipynb)

## Học được gì từ hình dạng và bề mặt?

SVM HOG là thí nghiệm bỏ tín hiệu sắc màu để đo lượng thông tin còn lại trong hướng thay đổi sáng–tối của ảnh. Vành quả, vết nhăn và đốm có thể tạo gradient. Ở chế độ mask, nền được tô trắng rồi mới chuyển sang xám. Đường giáp giữa quả và nền trắng vẫn ảnh hưởng đến HOG. Trên BD, cấu hình thắng theo validation gán 714/813 ảnh là xanh và chỉ nhận đúng 2/198 ảnh chín. Kết quả này cho thấy giới hạn của biểu diễn đang thử trong nguồn ảnh đó. [Kết quả SVM HOG](../../notebooks/svm_hog/svm_hog.ipynb)

### Một ảnh tạo ra 1.764 số như thế nào?

1. Chuyển 128 × 128 RGB thành một kênh xám. Ở mỗi vùng, gradient mô tả độ mạnh và hướng thay đổi cường độ sáng.
2. Mỗi cell 16 × 16 pixel gom phiếu theo **9 hướng không dấu** trong khoảng 0–180°. Trên ảnh có 8 × 8 cell.
3. Mỗi block gom 2 × 2 cell. Trượt một cell mỗi bước, ta có (8−2+1)² = 49 block chồng lấn. Mỗi block chứa 2 × 2 × 9 = 36 số.
4. Chuẩn hóa block bằng L2-Hys rồi nối chúng theo trật tự không gian. Kết quả có 49 × 36 = **1.764** số. Một cột sau chuẩn hóa vẫn mang thông tin của một vùng và một dải hướng nhất định.

### Phần kế thừa và phần nhóm tự chọn

| Tham số | Mã nhóm chạy | Mặc định skimage 0.25.2 | Căn cứ |
|---|---|---|---|
| orientations | 9 | 9 | Khớp cấu hình hướng unsigned của Dalal & Triggs. |
| pixels_per_cell | (16,16) | (8,8) | Nhóm tăng cell để giảm số chiều trên ảnh vuông 128. Nếu dùng cell 8 và giữ block 2, số chiều tăng từ 1.764 lên 15² × 36 = 8.100. Không thấy phép dò kích thước cell trong notebook. |
| cells_per_block | (2,2) | (3,3) | Bốn cell mỗi block, phù hợp thiết kế R-HOG tham khảo của Dalal & Triggs. |
| block_norm | L2-Hys | L2-Hys | Chuẩn hóa cục bộ để giảm ảnh hưởng thay đổi tương phản. |
| feature_vector, visualize | Mặc định True, False khi trích. visualize=True ở hình minh họa | True, False | Vector 1D đưa vào SVM. Ảnh trực quan hóa là đầu ra phụ để xem hướng. |

Dalal & Triggs xây dựng HOG cho bài toán phát hiện người. Zhuang và cộng sự sử dụng HOG mô tả hình dạng cục bộ của vỏ chuối, đồng thời khảo sát màu và kết cấu. Các nguồn này giải thích lý do thử HOG. Kích thước ảnh, mask và số chiều của phép thử hiện tại đến từ notebook của nhóm. [Bài HOG gốc](https://www.cs.princeton.edu/courses/archive/fall13/cos429/papers/Dalal05.pdf) · [Zhuang và cộng sự](https://www.mdpi.com/1424-8220/19/13/2910) · [skimage.feature.hog 0.25.2](https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.hog)

Trong mixed, toàn ảnh, CV chọn C=0,001 và macro-F1 test đạt 0,607. Quy tắc chọn C, lý do loại C=1 và cách đọc SD dùng chung với SVM HSV. [Tham số SVM và số đo thời gian](03_svm_hsv.md)

## Đối chiếu theo từng cell

[Tính HOG](#cell-15) · [Đọc ảnh và mask](#cell-17) · [Huấn luyện](#cell-23) · [Phân tích lỗi](#cell-28)

Số cell bắt đầu từ 1, tính cả các cell Markdown. Số dòng bắt đầu từ 1 bên trong từng cell. Bảng giữ nguyên mã thực thi, rút chú thích ở cuối dòng khi đã giải nghĩa. Các dòng nối cùng biểu thức được đọc chung.

<a id="cell-3"></a>

### Cell 3 · Tham số của HOG

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4 | <code>MODEL      = &quot;svm_hog&quot;</code> | Định danh SVM HOG, phân biệt các file xuất với SVM màu. |
| 5 | <code>DATA_DIR   = &quot;/kaggle/input/notebooks/kimlunl/cs231-r12-data-preprocessing/banana_preprocessed&quot;</code> | Đọc bộ ảnh, mask và manifest từ output Kaggle của tiền xử lý. Thay đường dẫn khi đổi môi trường. |
| 6 | <code>OUTPUT_DIR = f&quot;/kaggle/working/{MODEL}&quot;</code> | Dành một thư mục kết quả riêng theo MODEL để các notebook không ghi đè nhau. |
| 8 | <code>USE_MASK = [True, False]</code> | Cả hai chế độ đều được huấn luyện lại. Đối chứng toàn ảnh cho biết tách nền ảnh hưởng bao nhiêu. |
| 9 | <code>SCHEMES  = [&quot;mixed&quot;, &quot;external&quot;]</code> | Lặp trên hai cách chia của cùng manifest để đo hiệu năng khi đổi nguồn. |
| 10 | <code>SVM_SIZE = 128</code> | Cạnh ảnh đầu vào của SVM là 128 pixel. Chuẩn hóa kích thước để ba SVM xử lý cùng độ phân giải với chi phí thấp. |
| 13 | <code>ORIENTATIONS    = 9</code> | Chia các hướng gradient không dấu 0–180° vào chín khoảng, mỗi khoảng rộng 20°. |
| 14 | <code>PIXELS_PER_CELL = 16</code> | Cạnh cell là 16 pixel. Ở ảnh 128 px, mỗi chiều có tám cell. Giá trị này do nhóm đặt để giảm chiều và chi phí. |
| 15 | <code>CELLS_PER_BLOCK = 2</code> | Ghép hai cell theo mỗi trục thành một block, tức bốn cell để chuẩn hóa tương phản cục bộ. |
| 18 | <code>PARAM_GRID = {&quot;C&quot;: [0.0001, 0.001, 0.01, 0.1]}</code> | Bốn ứng viên C cách nhau theo bậc 10. C càng lớn càng phạt các mẫu vi phạm biên. Nhóm xác nhận đã loại C = 1 vì train quá lâu. CV chỉ so bốn giá trị ghi ở đây. |
| 19 | <code>MAX_ITER   = 1e6</code> | Cho phép tối đa một triệu vòng giải để giảm nguy cơ dừng trước hội tụ. Đây là trần, thời điểm dừng thực tế còn do tiêu chí dung sai. |
| 20 | <code>N_JOBS     = -1</code> | Joblib dùng các CPU mà môi trường cấp cho trích đặc trưng và tìm C. Đây là tham số tài nguyên. |
| 21 | <code>N_LATENCY  = 200</code> | Đo tối đa 200 lượt dự đoán đơn để ước lượng thời gian của pipeline khi đầu vào đã là vector. |
| 22 | <code>SEED       = 42</code> | Giữ mốc ngẫu nhiên 42 cho các thao tác có dùng seed. Đổi seed có thể đổi mẫu minh họa và độ lệch bootstrap. |

<a id="cell-4"></a>

### Cell 4 · Thư viện

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 6 | <code>import contextlib</code> | Cung cấp contextmanager dùng để thay callback joblib có thời hạn ở bước tìm C. |
| 7 | <code>import json</code> | Mã hóa ma trận nhầm lẫn và tham số thành JSON để có thể đặt vào một ô CSV hoặc lưu cấu hình demo. |
| 8 | <code>import os</code> | Nối đường dẫn, tạo thư mục và xem số lõi CPU. |
| 9 | <code>import time</code> | Đo thời gian trích đặc trưng, fit và predict bằng bộ đếm thời gian. |
| 11 | <code>import cv2</code> | OpenCV giải mã ảnh, resize và đổi hệ màu. |
| 12 | <code>import joblib</code> | Truy cập callback của joblib và tuần tự hóa pipeline đã fit. |
| 13 | <code>import matplotlib.pyplot as plt</code> | Tạo hình minh họa đặc trưng, lỗi dự đoán và ma trận nhầm lẫn. |
| 14 | <code>import numpy as np</code> | Thao tác trên pixel, vector đặc trưng, chỉ số ảnh và các ma trận bootstrap. |
| 15 | <code>import pandas as pd</code> | Đọc manifest, lọc theo split, ghép các bản ghi thí nghiệm và xuất CSV. |
| 16 | <code>from joblib import Parallel, delayed</code> | delayed mô tả công việc cho một ảnh, Parallel thực thi danh sách công việc. |
| 17 | <code>from skimage.feature import hog</code> | Nhập hàm tính histogram hướng gradient của scikit-image cho cả đặc trưng và hình minh họa. |
| 18 | <code>from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support</code> | Nhập các hàm tính tỷ lệ đúng, đếm cặp thật–đoán và tính precision/recall/F1 theo lớp. |
| 19 | <code>from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit</code> | GridSearchCV chấm từng C, ParameterGrid đếm số tổ hợp, PredefinedSplit giữ đúng fold theo nhóm trong manifest. |
| 20 | <code>from sklearn.pipeline import Pipeline</code> | Pipeline buộc các bước biến đổi và phân loại được fit lại cùng nhau trong mỗi fold. |
| 21 | <code>from sklearn.preprocessing import StandardScaler</code> | Lớp chuẩn hóa học trung bình và độ lệch chuẩn từng cột đặc trưng từ dữ liệu huấn luyện. |
| 22 | <code>from sklearn.svm import LinearSVC</code> | Bộ phân loại SVM tuyến tính của scikit-learn dùng bộ giải LIBLINEAR. |
| 23 | <code>from tqdm.auto import tqdm</code> | Thanh tiến độ phù hợp môi trường notebook. |
| 25 | <code>os.makedirs(OUTPUT_DIR, exist_ok=True)</code> | Tạo thư mục đầu ra nếu chưa tồn tại. Cho phép chạy lại cell khi thư mục đã có. |
| 26 | <code>print(&quot;Số lõi CPU:&quot;, os.cpu_count())</code> | In số CPU hệ thống báo cho Python. Số in ra trong các notebook SVM là 4. |

<a id="cell-7"></a>

### Cell 7 · Đọc ảnh, mask và manifest

Mã thực thi và vị trí từng dòng trùng với [cell 7 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-7). Xem bảng tại đó để đọc từng dòng 7–31.

<a id="cell-9"></a>

### Cell 9 · Độ đo, bootstrap, ma trận nhầm lẫn

Mã thực thi và vị trí từng dòng trùng với [cell 9 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-9). Xem bảng tại đó để đọc từng dòng 9–109.

<a id="cell-11"></a>

### Cell 11 · Phân bố nhãn của mixed

Mã thực thi và vị trí từng dòng trùng với [cell 11 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-11). Xem bảng tại đó để đọc từng dòng 2–7.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
6082 ảnh
label        Unripe  Half_Ripe  Ripe  Overripe
split_mixed
test            309        201   195       184
train          1430       1037   922       910
val             300        210   192       192
```

</details>

<a id="cell-12"></a>

### Cell 12 · Phân bố nguồn của external

Mã thực thi và vị trí từng dòng trùng với [cell 12 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-12). Xem bảng tại đó để đọc từng dòng 3–3.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
dataset         BananaID  BananaImageBD  BananaRipeness_GitHub
split_external
external               0            813                      0
test                 248              0                    507
train               1435              0                   2297
val                  276              0                    506
```

</details>

<a id="cell-15"></a>

### Cell 15 · Cách tính HOG

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 6–9 | <code>HOG_PARAMS = dict(orientations=ORIENTATIONS,</code><br><code>pixels_per_cell=(PIXELS_PER_CELL, PIXELS_PER_CELL),</code><br><code>cells_per_block=(CELLS_PER_BLOCK, CELLS_PER_BLOCK),</code><br><code>block_norm=&quot;L2-Hys&quot;)</code> | Lập cấu hình của skimage.hog. orientations chia hướng gradient, pixels_per_cell định lưới không gian, cells_per_block định vùng chuẩn hóa, L2-Hys chuẩn hóa L2 rồi cắt ngưỡng 0,2 và chuẩn hóa lại. |
| 12–14 | <code>def prepare(rgb, mask=None):</code><br><code>&quot;&quot;&quot;Tô trắng nền ngoài mask (nếu mask khác rỗng). Ảnh và mask đã là SVM_SIZE x SVM_SIZE (read_small).&quot;&quot;&quot;</code><br><code>if mask is not None and mask.any():</code> | Hàm chuẩn bị ảnh cho HOG chỉ tô nền khi mask tồn tại và có ít nhất một pixel True. |
| 16–17 | <code>rgb = np.where(mask[..., None], rgb, 255).astype(np.uint8)</code><br><code>return rgb</code> | Giữ RGB trong vùng chuối và đặt cả ba kênh ngoài vùng bằng 255 rồi trả ảnh uint8. Biên giữa quả và nền trắng vẫn có thể tạo gradient. |
| 20–24 | <code>def hog_features(rgb, mask=None):</code><br><code>&quot;&quot;&quot;Vector HOG 1764 chiều trên ảnh xám.&quot;&quot;&quot;</code><br><code>gray = cv2.cvtColor(prepare(rgb, mask), cv2.COLOR_RGB2GRAY)</code><br><code>return hog(gray, **HOG_PARAMS).astype(np.float32)</code> | Tô nền theo chế độ, đổi RGB thành ảnh xám rồi chạy hog với từ điển tham số. Kết quả một ảnh là một vector float32 1.764 chiều. |

<a id="cell-17"></a>

### Cell 17 · Đọc và biến đổi từng ảnh

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>BLOCKS = [&quot;hog&quot;]</code> | Chỉ đưa khối HOG vào danh sách cần tính của notebook này. |
| 3 | <code>KEYS = [(block, use_mask) for block in BLOCKS for use_mask in USE_MASK]</code> | Tạo một khóa cho từng cặp (tên khối, có mask). Nhờ khóa, FEATS phân biệt hai chế độ dùng chung ảnh. |
| 6–7 | <code>def block_vector(block, rgb, mask):</code><br><code>&quot;&quot;&quot;Vector của 1 khối cho 1 ảnh (mask None -&gt; cả ảnh).&quot;&quot;&quot;</code> | Hàm chuyển tên khối thành phép biến đổi cho một ảnh RGB. |
| 8–9 | <code>if block == &quot;hog&quot;:</code><br><code>return hog_features(rgb, mask)</code> | Nếu tên khối là hog, trả vector hướng gradient của ảnh, áp dụng đúng mask đang xét. |
| 10 | <code>raise ValueError(f&quot;Khối không hợp lệ {block!r}&quot;)</code> | Dừng và in tên khối khi nhận cấu hình chưa được hỗ trợ. |
| 13–15 | <code>def read_small(image_path, mask_path):</code><br><code>&quot;&quot;&quot;Đọc ảnh + mask 224 x 224 rồi thu về SVM_SIZE x SVM_SIZE (mọi đặc trưng SVM dùng chung kích thước này).&quot;&quot;&quot;</code><br><code>size = (SVM_SIZE, SVM_SIZE)</code> | Hàm nhận hai đường dẫn và đặt kích thước đích chung thành hình vuông. |
| 17 | <code>rgb = cv2.resize(read_rgb(image_path), size, interpolation=cv2.INTER_AREA)</code> | Đọc RGB và resize bằng INTER_AREA để tổng hợp vùng pixel khi thu nhỏ. |
| 18 | <code>mask = cv2.resize(read_mask(mask_path).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) &gt; 0</code> | Đọc mask, đổi bool sang uint8 để resize, chọn pixel gần nhất giữ giá trị nhị phân rồi so với 0 để lấy lại bool. |
| 19 | <code>return rgb, mask</code> | Trả một cặp RGB và mask đã khớp kích thước. |
| 22–24 | <code>def image_features(image_path, mask_path):</code><br><code>&quot;&quot;&quot;Đọc 1 ảnh + mask 1 lần, tính mọi (khối, use_mask) theo thứ tự KEYS.&quot;&quot;&quot;</code><br><code>rgb, mask = read_small(image_path, mask_path)</code> | Hàm cho một hàng manifest chỉ đọc một lần cả ảnh và mask. |
| 25 | <code>return [block_vector(block, rgb, mask if use_mask else None) for block, use_mask in KEYS]</code> | Đi qua từng khóa, truyền mask nếu cấu hình yêu cầu hoặc None nếu dùng toàn ảnh. Thứ tự trả về trùng với KEYS. |
| 29 | <code>row = df.iloc[0]</code> | Lấy hàng đầu để kiểm tra nhanh trước khi tính tất cả. |
| 30–31 | <code>for (block, use_mask), v in zip(KEYS, image_features(row.image_path, row.mask_path)):</code><br><code>print(f&quot;{block:10s} use_mask={use_mask}: {v.shape[0]} chiều&quot;)</code> | Tính đặc trưng của một ảnh và in tên khối, chế độ mask, số chiều thực. Giúp phát hiện nhầm kích thước trước khi chạy dài. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
hog        use_mask=True: 1764 chiều
hog        use_mask=False: 1764 chiều
```

</details>

<a id="cell-18"></a>

### Cell 18 · Tạo ma trận đặc trưng

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 3 | <code>t0 = time.time()</code> | Ghi thời điểm bắt đầu giai đoạn trích đặc trưng. |
| 4–5 | <code>jobs = Parallel(n_jobs=N_JOBS, batch_size=32, return_as=&quot;generator&quot;)(</code><br><code>delayed(image_features)(i, m) for i, m in zip(df.image_path, df.mask_path))</code> | Tạo một tác vụ cho mỗi cặp đường dẫn. Joblib gom 32 tác vụ mỗi lô để giảm chi phí điều phối, trả generator theo thứ tự giao việc. |
| 6 | <code>out = list(tqdm(jobs, total=len(df), desc=&quot;Đặc trưng&quot;, unit=&quot;ảnh&quot;))</code> | Đọc generator, cập nhật tiến độ theo tổng số ảnh và gom kết quả thành danh sách theo thứ tự manifest. |
| 9 | <code>FEATS = {key: np.stack([o[k] for o in out]) for k, key in enumerate(KEYS)}</code> | Với mỗi khóa thứ k, lấy vector thứ k của mọi ảnh và xếp thành ma trận N×D. |
| 10 | <code>del out</code> | Bỏ danh sách trung gian sau khi đã tạo các ma trận để giải phóng tham chiếu bộ nhớ. |
| 11 | <code>print(f&quot;Đặc trưng xong trong {time.time() - t0:.0f}s&quot;)</code> | In thời gian thực tế của bước trích đặc trưng. |
| 12–14 | <code>for (block, use_mask), X in FEATS.items():</code><br><code>assert np.isfinite(X).all(), f&quot;{block} use_mask={use_mask} có NaN / inf&quot;</code><br><code>print(f&quot;  {block:10s} use_mask={use_mask}: {X.shape}&quot;)</code> | Kiểm tra mọi phần tử ma trận hữu hạn rồi in kích thước. NaN hoặc vô cực sẽ làm đầu vào SVM không hợp lệ. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Đặc trưng xong trong 189s
  hog        use_mask=True: (6082, 1764)
  hog        use_mask=False: (6082, 1764)
```

</details>

<a id="cell-19"></a>

### Cell 19 · Minh họa đặc trưng HOG

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 3–4 | <code>fig, axes = plt.subplots(2, len(CLASS_NAMES), figsize=(3 * len(CLASS_NAMES), 6))</code><br><code>for j, label in enumerate(CLASS_NAMES):</code> | Cấp hai hàng hình, mỗi lớp một cột. j là vị trí cột tương ứng với nhãn đang xét. |
| 5 | <code>row = df[df.label == label].sample(1, random_state=SEED).iloc[0]</code> | Chọn một ảnh của lớp với seed cố định để có thể so lại minh họa. |
| 6 | <code>img = prepare(*read_small(row.image_path, row.mask_path))</code> | Đọc đúng cặp ảnh/mask, rồi chuẩn bị phiên bản tô trắng nền. |
| 7 | <code>_, vis = hog(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), visualize=True, **HOG_PARAMS)</code> | Yêu cầu visualize=True để hàm trả vector và ảnh mô tả hướng gradient. Dấu _ bỏ vector vì ở đây chỉ cần hình. |
| 8–11 | <code>axes[0, j].imshow(img)</code><br><code>axes[0, j].set_title(f&quot;{row.dataset} &#124; {label}&quot;, fontsize=8)</code><br><code>axes[1, j].imshow(vis, cmap=&quot;gray&quot;)</code><br><code>axes[1, j].set_title(f&quot;HOG (cell {PIXELS_PER_CELL}px)&quot;, fontsize=8)</code> | Hàng trên hiển thị ảnh đầu vào với nguồn và nhãn. Hàng dưới vẽ cường độ hướng gradient bằng thang xám và ghi kích thước cell. |
| 12–16 | <code>for ax in axes.ravel():</code><br><code>ax.axis(&quot;off&quot;)</code><br><code>plt.tight_layout()</code><br><code>fig.savefig(f&quot;{OUTPUT_DIR}/hog_examples.png&quot;, dpi=120)</code><br><code>plt.show()</code> | Ẩn trục cho từng khung, căn bố cục, lưu hog_examples.png 120 dpi và hiện hình. |

<a id="cell-21"></a>

### Cell 21 · Chọn ma trận HOG

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4–6 | <code>def build_matrix(use_mask):</code><br><code>&quot;&quot;&quot;Ma trận đặc trưng (số ảnh x số chiều) của 1 cấu hình.&quot;&quot;&quot;</code><br><code>return FEATS[&quot;hog&quot;, use_mask]</code> | Lấy đúng FEATS của khối hog ứng với chế độ mask. Mỗi hàng có 1.764 giá trị. |

<a id="cell-22"></a>

### Cell 22 · Tiến độ và chọn C bên trong train

Mã thực thi và vị trí từng dòng trùng với [cell 22 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-22). Xem bảng tại đó để đọc từng dòng 5–41.

<a id="cell-23"></a>

### Cell 23 · Bốn lượt fit, đo tốc độ và tạo results.csv

Mã thực thi và vị trí từng dòng trùng với [cell 23 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-23). Xem bảng tại đó để đọc từng dòng 5–76.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
mixed    linear_mask        CV 0.523 | val 0.532 | test 0.516 | C = 0.001 | iter 6 | fit 209s (refit 16.1s) | đoán 0.76 ms/ảnh
mixed    linear_nomask      CV 0.592 | val 0.613 | test 0.607 | C = 0.001 | iter 6 | fit 150s (refit 14.5s) | đoán 0.77 ms/ảnh
external linear_mask        CV 0.531 | val 0.524 | test 0.539 | external 0.212 | C = 0.001 | iter 6 | fit 259s (refit 12.7s) | đoán 0.76 ms/ảnh
external linear_nomask      CV 0.599 | val 0.617 | test 0.619 | external 0.164 | C = 0.001 | iter 6 | fit 126s (refit 11.3s) | đoán 0.76 ms/ảnh
Đã lưu /kaggle/working/svm_hog/results.csv | tổng 12.4 phút
run     external linear_mask  external linear_nomask  mixed linear_mask  \
C
0.0001                  6.84                    6.53               8.35
0.0010                 12.25                   11.53              15.77
0.0100                 23.88                   20.93              29.34
0.1000                112.90                   38.49              73.63
run     mixed linear_nomask
C
0.0001                 8.20
0.0010                14.00
0.0100                26.75
0.1000                44.55
```

</details>

<a id="cell-25"></a>

### Cell 25 · Hai bảng điểm

Mã thực thi và vị trí từng dòng trùng với [cell 25 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-25). Xem bảng tại đó để đọc từng dòng 2–5.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Test cùng miền (mixed)
     model         config       accuracy precision_macro   recall_macro  \
0  svm_hog  linear_nomask  0.629 ± 0.016   0.606 ± 0.017  0.610 ± 0.016
1  svm_hog    linear_mask  0.541 ± 0.017   0.514 ± 0.017  0.520 ± 0.016
        f1_macro
0  0.607 ± 0.017
1  0.516 ± 0.016
Kiểm định ngoài (external, BananaImageBD)
     model         config       accuracy precision_macro   recall_macro  \
0  svm_hog    linear_mask  0.260 ± 0.015   0.236 ± 0.018  0.255 ± 0.012
1  svm_hog  linear_nomask  0.273 ± 0.016   0.299 ± 0.044  0.266 ± 0.008
        f1_macro
0  0.212 ± 0.013
1  0.164 ± 0.012
```

</details>

<a id="cell-26"></a>

### Cell 26 · So sánh mask

Mã thực thi và vị trí từng dòng trùng với [cell 26 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-26). Xem bảng tại đó để đọc từng dòng 4–14.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Test (mixed)
use_mask  False  True
kernel
linear    0.607  0.516
External (BananaImageBD)
use_mask  False  True
kernel
linear    0.164  0.212
```

</details>

<a id="cell-28"></a>

### Cell 28 · Chọn cấu hình và vẽ ma trận

Mã thực thi và vị trí từng dòng trùng với [cell 28 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-28). Xem bảng tại đó để đọc từng dòng 2–17.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Cấu hình tốt nhất theo val: linear_nomask
```

</details>

<a id="cell-29"></a>

### Cell 29 · F1 theo lớp

Mã thực thi và vị trí từng dòng trùng với [cell 29 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-29). Xem bảng tại đó để đọc từng dòng 2–5.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
           F1 test  F1 external
Unripe       0.756        0.413
Half_Ripe    0.435        0.064
Ripe         0.605        0.019
Overripe     0.632        0.161
```

</details>

<a id="cell-30"></a>

### Cell 30 · Cặp lớp nhầm phổ biến

Mã thực thi và vị trí từng dòng trùng với [cell 30 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-30). Xem bảng tại đó để đọc từng dòng 2–2.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
        that       doan  so_anh  ti_le_trong_lop
0  Half_Ripe     Unripe      53            0.264
1     Unripe  Half_Ripe      45            0.146
2       Ripe   Overripe      38            0.195
3  Half_Ripe       Ripe      35            0.174
4  Half_Ripe   Overripe      32            0.159
```

</details>

<a id="cell-32"></a>

### Cell 32 · Truy ngược từ một cặp nhầm đến ảnh

Mã thực thi và vị trí từng dòng trùng với [cell 32 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-32). Xem bảng tại đó để đọc từng dòng 2–15.

<a id="cell-34"></a>

### Cell 34 · Xuất mô hình HOG

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>import platform</code> | Lấy phiên bản trình thông dịch để ghi lại môi trường tạo mô hình. |
| 4 | <code>import sklearn</code> | Truy cập sklearn.__version__ dùng khi lưu metadata. |
| 6 | <code>best_rows = results.query(&quot;config == @BEST and scheme == &#x27;mixed&#x27;&quot;)</code> | Lấy các dòng val/test của BEST trong mixed, cùng chia sẻ tham số của một lượt fit. |
| 7 | <code>best_C = json.loads(best_rows.best_params.iloc[0])[&quot;C&quot;]</code> | Giải mã JSON để khôi phục đúng C đã được CV chọn. |
| 8 | <code>best_mask = bool(best_rows.use_mask.iloc[0])</code> | Đọc trạng thái mask của cấu hình thắng. |
| 9 | <code>is_train = df.split_mixed.to_numpy() == &quot;train&quot;</code> | Tạo mặt nạ hàng train mixed. Các ảnh val và test vẫn chỉ dùng đánh giá. |
| 10 | <code>X_all = build_matrix(best_mask)</code> | Chuẩn bị ma trận của mọi ảnh để sau khi fit có thể đối chiếu toàn bộ nhãn dự đoán. |
| 13–14 | <code>final = Pipeline([</code><br><code>(&quot;scaler&quot;, StandardScaler()),</code> | Dựng lại pipeline cho lần huấn luyện dùng xuất file, gồm bộ chuẩn hóa học trên các hàng train. |
| 15–17 | <code>(&quot;svm&quot;, LinearSVC(loss=&quot;squared_hinge&quot;, dual=&quot;auto&quot;, class_weight=&quot;balanced&quot;, C=best_C,</code><br><code>max_iter=int(MAX_ITER), random_state=SEED)),</code><br><code>])</code> | Dùng đúng C thắng, loss, dual, cân bằng lớp, giới hạn số vòng và seed như lượt tìm kiếm. |
| 18–20 | <code>t0 = time.perf_counter()</code><br><code>final.fit(X_all[is_train], y[is_train])</code><br><code>print(f&quot;Huấn luyện lại {BEST} (C = {best_C}) trên {is_train.sum()} ảnh train: {time.perf_counter() - t0:.1f}s&quot;)</code> | Đo thời gian và fit trên phần train mixed. In tên cấu hình, số ảnh và thời gian riêng lần huấn luyện lại. |
| 23–24 | <code>agree = (final.predict(X_all) == PREDS[BEST, &quot;mixed&quot;]).mean()</code><br><code>print(f&quot;Trùng với dự đoán đã báo cáo: {agree:.2%}&quot;)</code> | So sánh dự đoán mới và dự đoán đã báo cáo theo từng ảnh, in tỷ lệ trùng. Nhãn trùng không chứng minh các hệ số giống hệt. |
| 25–26 | <code>if agree &lt; 1:</code><br><code>print(&quot;  CẢNH BÁO: mô hình lưu khác mô hình đã báo cáo, kiểm tra lại trước khi dùng cho demo&quot;)</code> | Nếu có ít nhất một nhãn khác, in cảnh báo để kiểm tra trước khi dùng demo. |
| 27 | <code>demo_model = final</code> | Dùng pipeline vừa fit làm đối tượng để ghi joblib. |
| 30 | <code>import skimage</code> | Nhập scikit-image để lưu phiên bản bộ trích đặc trưng. |
| 32–35 | <code>features = [</code><br><code>{&quot;block&quot;: &quot;hog&quot;, &quot;dim&quot;: int(FEATS[&quot;hog&quot;, best_mask].shape[1]), &quot;skimage_hog&quot;: HOG_PARAMS,</code><br><code>&quot;gray&quot;: &quot;cv2.COLOR_RGB2GRAY&quot;, &quot;note&quot;: &quot;use_mask -&gt; tô trắng (255) nền ngoài mask trước khi đổi sang xám&quot;},</code><br><code>]</code> | Mô tả khối HOG gồm số chiều thực, tham số skimage, đổi xám RGB2GRAY và quy tắc làm trắng nền trước đổi xám. |
| 36–37 | <code>versions = {&quot;python&quot;: platform.python_version(), &quot;scikit-learn&quot;: sklearn.__version__,</code><br><code>&quot;numpy&quot;: np.__version__, &quot;opencv&quot;: cv2.__version__, &quot;scikit-image&quot;: skimage.__version__}</code> | Ghi thêm phiên bản scikit-image bên cạnh Python, NumPy, sklearn và OpenCV. |
| 40 | <code>name = f&quot;{MODEL}_{BEST}_mixed&quot;</code> | Tạo tên file kết hợp họ mô hình, cấu hình thắng và cách chia mixed. |
| 41 | <code>joblib.dump(demo_model, f&quot;{OUTPUT_DIR}/{name}.joblib&quot;)</code> | Lưu bộ chuẩn hóa và SVM đã học vào một file joblib. Bước đọc ảnh/trích đặc trưng vẫn nằm ngoài pipeline này. |
| 43–45 | <code>config = {</code><br><code>&quot;model&quot;: MODEL, &quot;config&quot;: BEST, &quot;scheme&quot;: &quot;mixed&quot;, &quot;C&quot;: best_C,</code><br><code>&quot;model_file&quot;: f&quot;{name}.joblib&quot;,</code> | Bắt đầu từ điển metadata và gắn mô hình, cấu hình, scheme, C, tên file trọng số để có thể ghép đúng cặp file. |
| 46 | <code>&quot;class_names&quot;: CLASS_NAMES,</code> | Ghi danh sách nhãn để demo ánh xạ chỉ số dự đoán 0–3 về độ chín. |
| 47–52 | <code>&quot;input&quot;: {</code><br><code>&quot;image&quot;: &quot;ảnh 224 x 224 (pad vuông -&gt; resize) + mask Otsu kênh S, như notebook preprocessing&quot;,</code><br><code>&quot;svm_size&quot;: SVM_SIZE,</code><br><code>&quot;resize_image&quot;: &quot;cv2.INTER_AREA&quot;, &quot;resize_mask&quot;: &quot;cv2.INTER_NEAREST&quot;,</code><br><code>&quot;use_mask&quot;: best_mask,</code><br><code>},</code> | Mô tả quá trình tạo đầu vào gồm ảnh pad/resize, cạnh 128, phép nội suy riêng cho ảnh và mask, cùng cờ có cần dùng mask. |
| 53–54 | <code>&quot;features&quot;: features,</code><br><code>&quot;n_features&quot;: int(X_all.shape[1]),</code> | Ghi thứ tự các khối đặc trưng và tổng số cột đầu vào pipeline. |
| 55 | <code>&quot;f1_macro&quot;: {r.split: round(float(r.f1_macro), 4) for r in best_rows.itertuples()},</code> | Lưu F1 macro val/test mixed, làm tròn bốn số lẻ theo tên split. |
| 56–57 | <code>&quot;versions&quot;: versions,</code><br><code>}</code> | Gắn môi trường tạo mô hình và đóng cấu trúc metadata. |
| 58–59 | <code>with open(f&quot;{OUTPUT_DIR}/{name}_config.json&quot;, &quot;w&quot;, encoding=&quot;utf-8&quot;) as f:</code><br><code>json.dump(config, f, ensure_ascii=False, indent=2)</code> | Ghi JSON UTF-8, giữ nguyên chữ Việt và thụt hai dấu cách để dễ kiểm tra bằng mắt. |
| 60–61 | <code>print(f&quot;Đã lưu {OUTPUT_DIR}/{name}.joblib và {name}_config.json&quot;)</code><br><code>print(json.dumps(config, ensure_ascii=False, indent=2))</code> | In vị trí hai file rồi hiển thị lại nội dung JSON đã chuẩn bị. |
