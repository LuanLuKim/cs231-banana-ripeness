# SVM tuyến tính trên HOG và HSV

[Mục lục](README.md) · [Notebook gốc](../../notebooks/svm_hog_color/svm_hog_color.ipynb)

## Phép thử kết hợp hai nguồn thông tin

Một ảnh có hai cách mô tả. HOG giữ bố cục không gian của gradient nhưng bỏ sắc màu. Histogram HSV giữ phân bố màu nhưng bỏ vị trí. Ghép cả hai trả lời câu hỏi có thu thêm thông tin hữu ích cho cùng SVM tuyến tính hay không. Zhuang và cộng sự đã dùng cả màu và HOG trên vỏ chuối. Công thức cân bằng khối và cách ghép cụ thể bên dưới là thiết kế của nhóm. [Zhuang và cộng sự](https://www.mdpi.com/1424-8220/19/13/2910) · [README của mô hình](../../notebooks/svm_hog_color/README.md)

### Tại sao nhân trọng số cho từng khối?

Mỗi ảnh thành 3.492 số, gồm 1.764 cột HOG trước và 1.728 cột HSV sau. StandardScaler xử lý từng cột trên tập train. Tiếp theo, với k = 2 khối và D = 3.492, BlockWeights nhân từng cột của khối b với wᵦ = √(D/(k × dᵦ)). HOG nhận khoảng 0,995 và HSV khoảng 1,005. Do dᵦ × wᵦ² = D/k = 1.746, hai khối có cùng tổng trọng số bình phương. Tổng đóng góp thực của một ảnh còn phụ thuộc giá trị từng cột, các cột hằng và hệ số SVM đã học. Vì số chiều hai khối vốn gần nhau nên hệ số hiệu chỉnh khá nhỏ.

Tại sao đặt bước cân bằng sau scaler? Nếu nhân trước rồi mới chia mỗi cột cho độ lệch chuẩn tương ứng, phần lớn tác dụng của hệ số sẽ bị triệt tiêu. Khi xuất demo, code gộp phép nhân vào scale_ của một bản sao scaler. Điều này cho phép tải pipeline chỉ dùng các lớp chuẩn của sklearn. Cell 37 đối chiếu nhãn trước và sau khi gộp, log cho biết trùng 100% trên các ảnh đã kiểm tra.

### Kết quả trả lời thế nào?

Trong mixed, cấu hình không mask đạt macro-F1 validation 0,855 với C=0,001, nhưng test chỉ đạt 0,825 so với 0,835 của HSV. Trên BananaImageBD, cặp số không mask là 0,294 và 0,314. Khi có mask, thứ tự đảo lại, tổ hợp đạt 0,508 so với 0,496 của HSV. Các điểm này cho thấy lợi ích của việc thêm HOG phụ thuộc chế độ tách nền và tập đánh giá. Dữ liệu chưa cho biết liệu hiệu nhỏ giữa hai SVM có ý nghĩa thống kê khi so trên cùng ảnh hay không. [Bảng đối chiếu](07_so_sanh.md)

Kích thước 128, 12 bin mỗi kênh, 9 hướng, cell 16, block 2, lựa chọn L2-Hys và lưới C có cùng căn cứ như hai mô hình thành phần. Cả ba notebook dùng bốn C. Nhóm xác nhận bỏ C=1 vì thời gian huấn luyện quá lâu. [Tham số màu và SVM](03_svm_hsv.md) · [Tham số HOG](04_svm_hog.md)

## Đối chiếu theo từng cell

[Ghép HOG và HSV](#cell-19) · [Cân bằng hai khối](#cell-24) · [Huấn luyện](#cell-26) · [Xuất mô hình](#cell-37)

Số cell bắt đầu từ 1, tính cả các cell Markdown. Số dòng bắt đầu từ 1 bên trong từng cell. Bảng giữ nguyên mã thực thi, rút chú thích ở cuối dòng khi đã giải nghĩa. Các dòng nối cùng biểu thức được đọc chung.

<a id="cell-3"></a>

### Cell 3 · Tham số của SVM kết hợp

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4 | <code>MODEL      = &quot;svm_hog_color&quot;</code> | Gán tên riêng cho mô hình sử dụng đồng thời HOG và HSV. |
| 5 | <code>DATA_DIR   = &quot;/kaggle/input/notebooks/kimlunl/cs231-r12-data-preprocessing/banana_preprocessed&quot;</code> | Đọc bộ ảnh, mask và manifest từ output Kaggle của tiền xử lý. Thay đường dẫn khi đổi môi trường. |
| 6 | <code>OUTPUT_DIR = f&quot;/kaggle/working/{MODEL}&quot;</code> | Dành một thư mục kết quả riêng theo MODEL để các notebook không ghi đè nhau. |
| 8 | <code>USE_MASK = [True, False]</code> | Cả hai chế độ đều được huấn luyện lại. Đối chứng toàn ảnh cho biết tách nền ảnh hưởng bao nhiêu. |
| 9 | <code>SCHEMES  = [&quot;mixed&quot;, &quot;external&quot;]</code> | Lặp trên hai cách chia của cùng manifest để đo hiệu năng khi đổi nguồn. |
| 10 | <code>SVM_SIZE = 128</code> | Cạnh ảnh đầu vào của SVM là 128 pixel. Chuẩn hóa kích thước để ba SVM xử lý cùng độ phân giải với chi phí thấp. |
| 12 | <code>HSV_BINS = 12</code> | Chia mỗi trục H, S, V thành 12 khoảng. Ba chỉ số cùng nhau xác định một trong 12³ = 1.728 ô. |
| 15 | <code>ORIENTATIONS    = 9</code> | Chia các hướng gradient không dấu 0–180° vào chín khoảng, mỗi khoảng rộng 20°. |
| 16 | <code>PIXELS_PER_CELL = 16</code> | Cạnh cell là 16 pixel. Ở ảnh 128 px, mỗi chiều có tám cell. Giá trị này do nhóm đặt để giảm chiều và chi phí. |
| 17 | <code>CELLS_PER_BLOCK = 2</code> | Ghép hai cell theo mỗi trục thành một block, tức bốn cell để chuẩn hóa tương phản cục bộ. |
| 20 | <code>PARAM_GRID = {&quot;C&quot;: [0.0001, 0.001, 0.01, 0.1]}</code> | Bốn ứng viên C cách nhau theo bậc 10. C càng lớn càng phạt các mẫu vi phạm biên. Nhóm xác nhận đã loại C = 1 vì train quá lâu. CV chỉ so bốn giá trị ghi ở đây. |
| 21 | <code>MAX_ITER   = 1e6</code> | Cho phép tối đa một triệu vòng giải để giảm nguy cơ dừng trước hội tụ. Đây là trần, thời điểm dừng thực tế còn do tiêu chí dung sai. |
| 22 | <code>N_JOBS     = -1</code> | Joblib dùng các CPU mà môi trường cấp cho trích đặc trưng và tìm C. Đây là tham số tài nguyên. |
| 23 | <code>N_LATENCY  = 200</code> | Đo tối đa 200 lượt dự đoán đơn để ước lượng thời gian của pipeline khi đầu vào đã là vector. |
| 24 | <code>SEED       = 42</code> | Giữ mốc ngẫu nhiên 42 cho các thao tác có dùng seed. Đổi seed có thể đổi mẫu minh họa và độ lệch bootstrap. |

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
| 18 | <code>from sklearn.base import BaseEstimator, TransformerMixin</code> | Nhập lớp nền và mixin để BlockWeights có giao diện fit/transform và tham gia Pipeline, GridSearchCV. |
| 19 | <code>from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support</code> | Nhập các hàm tính tỷ lệ đúng, đếm cặp thật–đoán và tính precision/recall/F1 theo lớp. |
| 20 | <code>from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit</code> | GridSearchCV chấm từng C, ParameterGrid đếm số tổ hợp, PredefinedSplit giữ đúng fold theo nhóm trong manifest. |
| 21 | <code>from sklearn.pipeline import Pipeline</code> | Pipeline buộc các bước biến đổi và phân loại được fit lại cùng nhau trong mỗi fold. |
| 22 | <code>from sklearn.preprocessing import StandardScaler</code> | Lớp chuẩn hóa học trung bình và độ lệch chuẩn từng cột đặc trưng từ dữ liệu huấn luyện. |
| 23 | <code>from sklearn.svm import LinearSVC</code> | Bộ phân loại SVM tuyến tính của scikit-learn dùng bộ giải LIBLINEAR. |
| 24 | <code>from tqdm.auto import tqdm</code> | Thanh tiến độ phù hợp môi trường notebook. |
| 26 | <code>os.makedirs(OUTPUT_DIR, exist_ok=True)</code> | Tạo thư mục đầu ra nếu chưa tồn tại. Cho phép chạy lại cell khi thư mục đã có. |
| 27 | <code>print(&quot;Số lõi CPU:&quot;, os.cpu_count())</code> | In số CPU hệ thống báo cho Python. Số in ra trong các notebook SVM là 4. |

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

### Cell 15 · Histogram HSV ba chiều

Mã thực thi và vị trí từng dòng trùng với [cell 15 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-15). Xem bảng tại đó để đọc từng dòng 6–28.

<a id="cell-17"></a>

### Cell 17 · Cách tính HOG

Mã thực thi và vị trí từng dòng trùng với [cell 15 của SVM tuyến tính trên HOG](04_svm_hog.md#cell-15). Xem bảng tại đó để đọc từng dòng 6–24.

<a id="cell-19"></a>

### Cell 19 · Khối HOG và HSV

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>BLOCKS = [&quot;hog&quot;, &quot;hsv_hist&quot;]</code> | Cố định thứ tự khối HOG trước, HSV sau. Thứ tự này cần được giữ khi dự đoán cho demo. |
| 3 | <code>KEYS = [(block, use_mask) for block in BLOCKS for use_mask in USE_MASK]</code> | Tạo một khóa cho từng cặp (tên khối, có mask). Nhờ khóa, FEATS phân biệt hai chế độ dùng chung ảnh. |
| 6–7 | <code>def block_vector(block, rgb, mask):</code><br><code>&quot;&quot;&quot;Vector của 1 khối cho 1 ảnh (mask None -&gt; cả ảnh).&quot;&quot;&quot;</code> | Hàm chuyển tên khối thành phép biến đổi cho một ảnh RGB. |
| 8–9 | <code>if block == &quot;hog&quot;:</code><br><code>return hog_features(rgb, mask)</code> | Nếu tên khối là hog, trả vector hướng gradient của ảnh, áp dụng đúng mask đang xét. |
| 10–11 | <code>if block == &quot;hsv_hist&quot;:</code><br><code>return hsv_hist(rgb, mask)</code> | Khối hsv_hist gọi bộ đếm HSV với mask được truyền. |
| 12 | <code>raise ValueError(f&quot;Khối không hợp lệ {block!r}&quot;)</code> | Dừng và in tên khối khi nhận cấu hình chưa được hỗ trợ. |
| 15–17 | <code>def read_small(image_path, mask_path):</code><br><code>&quot;&quot;&quot;Đọc ảnh + mask 224 x 224 rồi thu về SVM_SIZE x SVM_SIZE (mọi đặc trưng SVM dùng chung kích thước này).&quot;&quot;&quot;</code><br><code>size = (SVM_SIZE, SVM_SIZE)</code> | Hàm nhận hai đường dẫn và đặt kích thước đích chung thành hình vuông. |
| 19 | <code>rgb = cv2.resize(read_rgb(image_path), size, interpolation=cv2.INTER_AREA)</code> | Đọc RGB và resize bằng INTER_AREA để tổng hợp vùng pixel khi thu nhỏ. |
| 20 | <code>mask = cv2.resize(read_mask(mask_path).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) &gt; 0</code> | Đọc mask, đổi bool sang uint8 để resize, chọn pixel gần nhất giữ giá trị nhị phân rồi so với 0 để lấy lại bool. |
| 21 | <code>return rgb, mask</code> | Trả một cặp RGB và mask đã khớp kích thước. |
| 24–26 | <code>def image_features(image_path, mask_path):</code><br><code>&quot;&quot;&quot;Đọc 1 ảnh + mask 1 lần, tính mọi (khối, use_mask) theo thứ tự KEYS.&quot;&quot;&quot;</code><br><code>rgb, mask = read_small(image_path, mask_path)</code> | Hàm cho một hàng manifest chỉ đọc một lần cả ảnh và mask. |
| 27 | <code>return [block_vector(block, rgb, mask if use_mask else None) for block, use_mask in KEYS]</code> | Đi qua từng khóa, truyền mask nếu cấu hình yêu cầu hoặc None nếu dùng toàn ảnh. Thứ tự trả về trùng với KEYS. |
| 31 | <code>row = df.iloc[0]</code> | Lấy hàng đầu để kiểm tra nhanh trước khi tính tất cả. |
| 32–33 | <code>for (block, use_mask), v in zip(KEYS, image_features(row.image_path, row.mask_path)):</code><br><code>print(f&quot;{block:10s} use_mask={use_mask}: {v.shape[0]} chiều&quot;)</code> | Tính đặc trưng của một ảnh và in tên khối, chế độ mask, số chiều thực. Giúp phát hiện nhầm kích thước trước khi chạy dài. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
hog        use_mask=True: 1764 chiều
hog        use_mask=False: 1764 chiều
hsv_hist   use_mask=True: 1728 chiều
hsv_hist   use_mask=False: 1728 chiều
```

</details>

<a id="cell-20"></a>

### Cell 20 · Tạo ma trận đặc trưng

Mã thực thi và vị trí từng dòng trùng với [cell 18 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-18). Xem bảng tại đó để đọc từng dòng 3–18.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Đặc trưng xong trong 107s
  hog        use_mask=True: (6082, 1764)
  hog        use_mask=False: (6082, 1764)
  hsv_hist   use_mask=True: (6082, 1728)
  hsv_hist   use_mask=False: (6082, 1728)
Tỉ lệ ô histogram 3D luôn bằng 0 (mask): 15%
```

</details>

<a id="cell-21"></a>

### Cell 21 · Đọc hình minh họa

Mã thực thi và vị trí từng dòng trùng với [cell 19 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-19). Xem bảng tại đó để đọc từng dòng 4–31.

<a id="cell-22"></a>

### Cell 22 · Minh họa đặc trưng HOG

Mã thực thi và vị trí từng dòng trùng với [cell 19 của SVM tuyến tính trên HOG](04_svm_hog.md#cell-19). Xem bảng tại đó để đọc từng dòng 3–16.

<a id="cell-24"></a>

### Cell 24 · Ghép ma trận và cân bằng khối

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 6–7 | <code>class BlockWeights(BaseEstimator, TransformerMixin):</code><br><code>&quot;&quot;&quot;Nhân cột của khối b với sqrt(D / (k * d_b)) để mỗi khối đóng góp ngang nhau vào khoảng cách.&quot;&quot;&quot;</code> | Định nghĩa bộ biến đổi tương thích sklearn để điều chỉnh thang đo của từng khối sau StandardScaler. |
| 9–10 | <code>def __init__(self, sizes=()):</code><br><code>self.sizes = sizes</code> | Nhận tuple chứa số cột từng khối từ build_matrix và giữ nó như một tham số của estimator. |
| 12–13 | <code>def fit(self, X, y=None):</code><br><code>total, k = sum(self.sizes), len(self.sizes)</code> | Khi fit, tính tổng số chiều D và số khối k. Công thức chỉ cần kích thước từng khối. |
| 15 | <code>self.weights_ = np.concatenate([np.full(d, np.sqrt(total / (k * d))) for d in self.sizes]).astype(np.float32)</code> | Với khối d cột, lặp trọng số √(D/(k·d)) đủ d lần rồi nối thành vector float32. Sau chuẩn hóa từng cột, tổng bình phương trọng số mỗi khối bằng D/k. |
| 16 | <code>return self</code> | Trả lại chính estimator đã có thuộc tính weights_ để sklearn nối tiếp các bước. |
| 18–19 | <code>def transform(self, X):</code><br><code>return X * self.weights_</code> | Khi transform, broadcasting nhân từng cột của X với đúng hệ số của khối chứa cột ấy. |
| 22–26 | <code>def build_matrix(use_mask):</code><br><code>&quot;&quot;&quot;Ghép các khối: HOG ‖ hsv_hist. Trả về (ma trận, số chiều từng khối).&quot;&quot;&quot;</code><br><code>parts = [FEATS[&quot;hog&quot;, use_mask],</code><br><code>FEATS[&quot;hsv_hist&quot;, use_mask]]</code><br><code>return np.hstack(parts), tuple(p.shape[1] for p in parts)</code> | Lấy hai ma trận đúng cùng hàng ảnh và chế độ mask. np.hstack nối ngang theo HOG → HSV. Trả thêm kích thước từng khối (1.764, 1.728) để tạo trọng số và ghi metadata. |

<a id="cell-25"></a>

### Cell 25 · Pipeline kết hợp

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 5–7 | <code>@contextlib.contextmanager</code><br><code>def tqdm_joblib(bar):</code><br><code>&quot;&quot;&quot;Trong khối `with`, mỗi lần joblib (GridSearchCV dùng bên trong) xong 1 việc thì cộng thanh tiến trình `bar`.&quot;&quot;&quot;</code> | Biến hàm bao quanh yield thành context manager để chạy thanh tiến độ trong câu lệnh with. |
| 9–12 | <code>class Callback(joblib.parallel.BatchCompletionCallBack):</code><br><code>def __call__(self, *args, **kwargs):</code><br><code>bar.update(self.batch_size)</code><br><code>return super().__call__(*args, **kwargs)</code> | Tạo callback kế thừa joblib. Mỗi lô hoàn thành tăng thanh theo số tác vụ trong lô rồi gọi callback gốc để joblib vẫn xử lý kết quả. |
| 14–15 | <code>original = joblib.parallel.BatchCompletionCallBack</code><br><code>joblib.parallel.BatchCompletionCallBack = Callback</code> | Lưu lớp callback cũ rồi thay tạm bằng lớp biết cập nhật thanh. |
| 16–20 | <code>try:</code><br><code>yield bar</code><br><code>finally:</code><br><code>joblib.parallel.BatchCompletionCallBack = original</code><br><code>bar.close()</code> | Cho phép khối fit chạy tại yield. Phần finally phục hồi lớp gốc và đóng thanh cả khi fit báo lỗi. |
| 23–24 | <code>def fit_svm(X, y, folds, sizes, desc=&quot;&quot;):</code><br><code>&quot;&quot;&quot;GridSearchCV chọn C (PARAM_GRID) trên các fold cho trước, chấm theo macro-F1.&quot;&quot;&quot;</code> | Thêm sizes vào các đầu vào của fit_svm để pipeline biết điểm phân cách giữa hai khối. |
| 26–27 | <code>model = Pipeline([</code><br><code>(&quot;scaler&quot;, StandardScaler()),</code> | Khởi tạo pipeline với StandardScaler. Mỗi fold học trung bình và độ lệch riêng từ phần train của fold rồi áp cho phần giữ lại. |
| 28 | <code>(&quot;blocks&quot;, BlockWeights(sizes)),</code> | Chèn BlockWeights giữa StandardScaler và LinearSVC. Nếu chuẩn hóa từng cột sau khi nhân trọng số, phép chuẩn hóa có thể triệt tiêu tác dụng của trọng số. |
| 33–35 | <code>(&quot;svm&quot;, LinearSVC(loss=&quot;squared_hinge&quot;, dual=&quot;auto&quot;, class_weight=&quot;balanced&quot;, max_iter=int(MAX_ITER),</code><br><code>random_state=SEED)),</code><br><code>])</code> | LinearSVC phạt bình phương phần vi phạm biên, tự chọn dạng bài toán, tăng trọng số lớp ít ảnh và dùng trần vòng lặp của nhóm. Seed truyền vào bộ giải khi có ngẫu nhiên. |
| 36 | <code>grid = {f&quot;svm__{name}&quot;: values for name, values in PARAM_GRID.items()}</code> | Tiền tố svm__ chỉ cho pipeline rằng tham số C thuộc bước mang tên svm. |
| 38 | <code>search = GridSearchCV(model, grid, scoring=&quot;f1_macro&quot;, cv=PredefinedSplit(folds), n_jobs=N_JOBS)</code> | Chấm từng cấu hình bằng F1 macro trên fold lấy từ manifest. n_jobs chi phối số tác vụ đồng thời. |
| 39 | <code>n_fits = len(ParameterGrid(grid)) * search.cv.get_n_splits()</code> | Bốn ứng viên nhân năm fold thành 20 lượt fit để chấm CV. Lượt refit trên toàn train được thực hiện thêm. |
| 40–42 | <code>with tqdm_joblib(tqdm(total=n_fits, desc=desc, leave=False)):</code><br><code>search.fit(X, y)</code><br><code>return search</code> | Thanh tạm có tổng bằng số lượt CV. Fit trên X,y nhận vào và trả đối tượng search chứa điểm từng C cùng pipeline đã refit. |

<a id="cell-26"></a>

### Cell 26 · Huấn luyện SVM kết hợp

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 5 | <code>RUNS = [(scheme, use_mask) for scheme in SCHEMES for use_mask in USE_MASK]</code> | Tích Descartes của hai cách chia và hai chế độ mask tạo bốn lần tìm C cho một loại đặc trưng. |
| 6 | <code>rows, PREDS = [], {}</code> | rows gom kết quả theo tập. PREDS giữ dự đoán theo cặp khóa để truy ảnh sai mà không cần huấn luyện lại. |
| 7 | <code>cv_times = []</code> | Tách lịch sử thời gian fit và điểm CV từng C khỏi bảng kết quả đánh giá cuối. |
| 8 | <code>t_all = time.perf_counter()</code> | Bắt đầu đồng hồ hiệu năng cho toàn bộ vòng chạy. |
| 10 | <code>for scheme, use_mask in tqdm(RUNS, desc=MODEL):</code> | Duyệt lần lượt từng cặp cách chia và chế độ mask với thanh tiến độ. |
| 11 | <code>split = df[f&quot;split_{scheme}&quot;].to_numpy()</code> | Chọn đúng cột split_mixed hoặc split_external theo lượt chạy. |
| 12 | <code>train = split == &quot;train&quot;</code> | Tạo vector bool chỉ đánh dấu ảnh được dùng học tham số. |
| 13 | <code>folds = df.loc[train, f&quot;cv_fold_{scheme}&quot;].to_numpy()</code> | Lấy fold của chính những ảnh train theo cùng thứ tự X[train]. Mỗi hàng thuộc một fold giữ lại. |
| 14 | <code>X, sizes = build_matrix(use_mask)</code> | Nhận cả X với 3.492 cột lẫn tuple kích thước từng khối. |
| 15 | <code>config = f&quot;linear_{&#x27;mask&#x27; if use_mask else &#x27;nomask&#x27;}&quot;</code> | Mã hóa tên cấu hình theo có/không mask. Tên được dùng lại khi ghép bảng. |
| 18 | <code>t0 = time.perf_counter()</code> | Bấm giờ trước và sau tìm C. Chỉ hàng train của X và y được truyền cho search. |
| 19 | <code>search = fit_svm(X[train], y[train], folds, sizes, desc=f&quot;{scheme} {config}&quot;)</code> | Chỉ truyền hàng train để fit và chấm CV. Truyền thêm sizes cho bước cân bằng khối. |
| 20 | <code>fit_seconds = time.perf_counter() - t0</code> | Bấm giờ trước và sau tìm C. Chỉ hàng train của X và y được truyền cho search. |
| 22–24 | <code>t0 = time.perf_counter()</code><br><code>pred = search.predict(X)</code><br><code>predict_ms = (time.perf_counter() - t0) * 1000 / len(X)</code> | Đo predict trên cả ma trận một lượt. Đổi giây thành mili giây và chia số ảnh để lấy bình quân theo lô. |
| 25–28 | <code>t0 = time.perf_counter()</code><br><code>for i in range(min(N_LATENCY, len(X))):</code><br><code>search.predict(X[i:i + 1])</code><br><code>predict_single_ms = (time.perf_counter() - t0) * 1000 / min(N_LATENCY, len(X))</code> | Đặt lại đồng hồ, dự đoán từng lát X[i:i+1] để giữ dạng 2D, rồi chia tổng thời gian cho số lần gọi. Tối đa 200 ảnh, đã trích đặc trưng. |
| 29 | <code>PREDS[config, scheme] = pred</code> | Lưu một dự đoán cho mỗi hàng manifest, dùng lại ở phần phân tích lỗi. |
| 31–33 | <code>cv = search.cv_results_</code><br><code>cv_times += [{&quot;run&quot;: f&quot;{scheme} {config}&quot;, &quot;C&quot;: p[&quot;svm__C&quot;], &quot;fit_s_per_fold&quot;: t, &quot;cv_f1&quot;: f}</code><br><code>for p, t, f in zip(cv[&quot;params&quot;], cv[&quot;mean_fit_time&quot;], cv[&quot;mean_test_score&quot;])]</code> | Lấy kết quả CV của từng C. Ghép tham số, thời gian fit bình quân mỗi fold và macro-F1 bình quân thành các bản ghi để so tốc độ. |
| 35 | <code>n_iter = int(np.max(search.best_estimator_.named_steps[&quot;svm&quot;].n_iter_))</code> | Lấy số vòng lặp của SVM đã refit ở cấu hình thắng, lấy giá trị lớn nhất nếu biểu diễn theo nhiều lớp. |
| 36 | <code>best_C = search.best_params_[&quot;svm__C&quot;]</code> | Truy xuất C thắng theo tiêu chí đã giao GridSearchCV. |
| 39–41 | <code>info = {</code><br><code>&quot;model&quot;: MODEL, &quot;config&quot;: config, &quot;scheme&quot;: scheme,</code><br><code>&quot;kernel&quot;: &quot;linear&quot;, &quot;use_mask&quot;: use_mask, &quot;n_features&quot;: X.shape[1],</code> | Tạo thông tin chung của lần chạy, gồm tên mô hình, cấu hình, giao thức, kernel, trạng thái mask và số cột của X. |
| 42 | <code>&quot;best_params&quot;: json.dumps({&quot;C&quot;: best_C}),</code> | Mã hóa C thắng thành chuỗi JSON để lưu trong CSV và đọc lại khi xuất demo. |
| 43–44 | <code>&quot;cv_f1&quot;: search.best_score_,</code><br><code>&quot;cv_f1_std&quot;: search.cv_results_[&quot;std_test_score&quot;][search.best_index_],</code> | Lưu trung bình và độ phân tán của điểm trên các fold cho đúng C thắng. SD này khác SD bootstrap trên bộ ảnh đánh giá. |
| 45 | <code>&quot;n_iter&quot;: n_iter, &quot;converged&quot;: n_iter &lt; MAX_ITER,</code> | So số vòng thực với giới hạn để tạo cờ chạm trần. Đây là kiểm tra thực dụng của notebook. |
| 46 | <code>&quot;best_at_edge&quot;: best_C in (min(PARAM_GRID[&quot;C&quot;]), max(PARAM_GRID[&quot;C&quot;])),</code> | Ghi cờ nếu C thắng là đầu hoặc cuối lưới để nhận ra phạm vi tìm kiếm có thể ảnh hưởng kết luận. |
| 48 | <code>&quot;solver&quot;: &quot;dual&quot; if train.sum() &lt; X.shape[1] else &quot;primal&quot;,</code> | Ghi nhãn primal/dual suy ra từ số hàng train và số chiều với cấu hình loss, penalty hiện dùng. Đây là nhãn do code tính. |
| 49–50 | <code>&quot;fit_seconds&quot;: round(fit_seconds, 1),</code><br><code>&quot;refit_seconds&quot;: round(search.refit_time_, 2),</code> | Ghi thời gian toàn grid gồm cả refit, đồng thời ghi riêng thời gian refit của C thắng. |
| 51–53 | <code>&quot;predict_ms_per_image&quot;: round(predict_ms, 4),</code><br><code>&quot;predict_single_ms&quot;: round(predict_single_ms, 3),</code><br><code>}</code> | Lưu hai loại độ trễ với số chữ số hiển thị khác nhau. Kết thúc bản ghi info. |
| 55–57 | <code>new_rows = [{**info, &quot;split&quot;: part, **evaluate(y[split == part], pred[split == part], seed=SEED)}</code><br><code>for part in (&quot;val&quot;, &quot;test&quot;, &quot;external&quot;) if (split == part).any()]</code><br><code>rows += new_rows</code> | Cho mỗi split thực sự tồn tại, lọc nhãn và dự đoán theo cùng mặt nạ rồi ghép chỉ số vào info. Không tạo dòng external cho mixed. |
| 60–62 | <code>f1s = &quot; &#124; &quot;.join(f&quot;{r[&#x27;split&#x27;]} {r[&#x27;f1_macro&#x27;]:.3f}&quot; for r in new_rows)</code><br><code>tqdm.write(f&quot;{scheme:8s} {config:18s} CV {info[&#x27;cv_f1&#x27;]:.3f} &#124; {f1s} &#124; C = {best_C} &#124; iter {n_iter} &#124; &quot;</code><br><code>f&quot;fit {fit_seconds:.0f}s (refit {search.refit_time_:.1f}s) &#124; đoán {predict_single_ms:.2f} ms/ảnh&quot;)</code> | Ghép điểm của các tập thành một dòng nhật ký kèm CV, C, số vòng và thời gian. Làm tròn ở đây chỉ để in. |
| 63–64 | <code>if not info[&quot;converged&quot;]:</code><br><code>tqdm.write(f&quot;  CẢNH BÁO: {scheme} {config} chạm MAX_ITER, SVM chưa hội tụ&quot;)</code> | In cảnh báo khi cờ hội tụ cho biết bộ giải đã dùng hết số vòng cho phép. |
| 65–66 | <code>if info[&quot;best_at_edge&quot;]:</code><br><code>tqdm.write(f&quot;  Lưu ý: {scheme} {config} chọn C = {best_C} ở mép lưới {PARAM_GRID[&#x27;C&#x27;]}&quot;)</code> | In nhắc nhở nếu C thắng ở biên. Lời nhắc không khởi chạy thêm phép thử. |
| 69–71 | <code>results = pd.DataFrame(rows)</code><br><code>results.to_csv(f&quot;{OUTPUT_DIR}/results.csv&quot;, index=False)</code><br><code>print(f&quot;Đã lưu {OUTPUT_DIR}/results.csv &#124; tổng {(time.perf_counter() - t_all) / 60:.1f} phút&quot;)</code> | Đổi rows thành DataFrame, ghi results.csv không lưu chỉ số hàng, in đường dẫn và phút đã chạy. |
| 74–76 | <code>cv_times = pd.DataFrame(cv_times)</code><br><code>cv_times.to_csv(f&quot;{OUTPUT_DIR}/cv_times.csv&quot;, index=False)</code><br><code>display(cv_times.pivot(index=&quot;C&quot;, columns=&quot;run&quot;, values=&quot;fit_s_per_fold&quot;).round(2))</code> | Xuất cv_times.csv rồi xoay bảng thành hàng C, cột lượt chạy. Từng ô trong bảng in là giây fit trung bình một fold. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
mixed    linear_mask        CV 0.774 | val 0.814 | test 0.767 | C = 0.001 | iter 31 | fit 256s (refit 33.5s) | đoán 0.78 ms/ảnh
mixed    linear_nomask      CV 0.830 | val 0.855 | test 0.825 | C = 0.001 | iter 33 | fit 293s (refit 39.5s) | đoán 0.78 ms/ảnh
external linear_mask        CV 0.778 | val 0.750 | test 0.805 | external 0.508 | C = 0.001 | iter 27 | fit 206s (refit 31.5s) | đoán 0.79 ms/ảnh
external linear_nomask      CV 0.832 | val 0.834 | test 0.841 | external 0.294 | C = 0.001 | iter 43 | fit 243s (refit 34.6s) | đoán 0.79 ms/ảnh
Đã lưu /kaggle/working/svm_hog_color/results.csv | tổng 16.6 phút
run     external linear_mask  external linear_nomask  mixed linear_mask  \
C
0.0001                  5.81                    8.45               7.61
0.0010                 16.55                   28.49              18.46
0.0100                 26.87                   41.10              32.66
0.1000                 66.75                   66.91              81.48
run     mixed linear_nomask
C
0.0001                 9.63
0.0010                27.75
0.0100                47.30
0.1000                85.80
```

</details>

<a id="cell-28"></a>

### Cell 28 · Hai bảng điểm

Mã thực thi và vị trí từng dòng trùng với [cell 25 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-25). Xem bảng tại đó để đọc từng dòng 2–5.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Test cùng miền (mixed)
           model         config       accuracy precision_macro   recall_macro  \
0  svm_hog_color  linear_nomask  0.838 ± 0.012   0.825 ± 0.013  0.826 ± 0.013
1  svm_hog_color    linear_mask  0.786 ± 0.014   0.772 ± 0.015  0.767 ± 0.015
        f1_macro
0  0.825 ± 0.013
1  0.767 ± 0.015
Kiểm định ngoài (external, BananaImageBD)
           model         config       accuracy precision_macro   recall_macro  \
0  svm_hog_color    linear_mask  0.523 ± 0.018   0.522 ± 0.017  0.522 ± 0.016
1  svm_hog_color  linear_nomask  0.319 ± 0.017   0.323 ± 0.020  0.315 ± 0.015
        f1_macro
0  0.508 ± 0.016
1  0.294 ± 0.016
```

</details>

<a id="cell-29"></a>

### Cell 29 · So sánh mask

Mã thực thi và vị trí từng dòng trùng với [cell 26 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-26). Xem bảng tại đó để đọc từng dòng 4–14.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Test (mixed)
use_mask  False  True
kernel
linear    0.825  0.767
External (BananaImageBD)
use_mask  False  True
kernel
linear    0.294  0.508
```

</details>

<a id="cell-31"></a>

### Cell 31 · Chọn cấu hình và vẽ ma trận

Mã thực thi và vị trí từng dòng trùng với [cell 28 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-28). Xem bảng tại đó để đọc từng dòng 2–17.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Cấu hình tốt nhất theo val: linear_nomask
```

</details>

<a id="cell-32"></a>

### Cell 32 · F1 theo lớp

Mã thực thi và vị trí từng dòng trùng với [cell 29 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-29). Xem bảng tại đó để đọc từng dòng 2–5.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
           F1 test  F1 external
Unripe       0.932        0.427
Half_Ripe    0.728        0.328
Ripe         0.765        0.116
Overripe     0.873        0.304
```

</details>

<a id="cell-33"></a>

### Cell 33 · Cặp lớp nhầm phổ biến

Mã thực thi và vị trí từng dòng trùng với [cell 30 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-30). Xem bảng tại đó để đọc từng dòng 2–2.

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
        that       doan  so_anh  ti_le_trong_lop
0  Half_Ripe       Ripe      33            0.164
1       Ripe  Half_Ripe      22            0.113
2  Half_Ripe     Unripe      22            0.109
3   Overripe       Ripe      21            0.114
4     Unripe  Half_Ripe      19            0.061
```

</details>

<a id="cell-35"></a>

### Cell 35 · Truy ngược từ một cặp nhầm đến ảnh

Mã thực thi và vị trí từng dòng trùng với [cell 32 của SVM tuyến tính trên histogram HSV](03_svm_hsv.md#cell-32). Xem bảng tại đó để đọc từng dòng 2–15.

<a id="cell-37"></a>

### Cell 37 · Xuất pipeline không phụ thuộc lớp tùy biến

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>import copy</code> | Dùng deepcopy để có bản riêng của scaler đã fit, không sửa bộ chuẩn hóa gốc khi kiểm tra tương đương. |
| 3 | <code>import platform</code> | Lấy phiên bản trình thông dịch để ghi lại môi trường tạo mô hình. |
| 5 | <code>import sklearn</code> | Truy cập sklearn.__version__ dùng khi lưu metadata. |
| 7 | <code>best_rows = results.query(&quot;config == @BEST and scheme == &#x27;mixed&#x27;&quot;)</code> | Lấy các dòng val/test của BEST trong mixed, cùng chia sẻ tham số của một lượt fit. |
| 8 | <code>best_C = json.loads(best_rows.best_params.iloc[0])[&quot;C&quot;]</code> | Giải mã JSON để khôi phục đúng C đã được CV chọn. |
| 9 | <code>best_mask = bool(best_rows.use_mask.iloc[0])</code> | Đọc trạng thái mask của cấu hình thắng. |
| 10 | <code>is_train = df.split_mixed.to_numpy() == &quot;train&quot;</code> | Tạo mặt nạ hàng train mixed. Các ảnh val và test vẫn chỉ dùng đánh giá. |
| 11 | <code>X_all, sizes = build_matrix(best_mask)</code> | Chuẩn bị X cho toàn bộ ảnh và nhớ chiều riêng từng khối. |
| 14–15 | <code>final = Pipeline([</code><br><code>(&quot;scaler&quot;, StandardScaler()),</code> | Dựng lại pipeline cho lần huấn luyện dùng xuất file, gồm bộ chuẩn hóa học trên các hàng train. |
| 16 | <code>(&quot;blocks&quot;, BlockWeights(sizes)),</code> | Thêm phép cân bằng vào pipeline refit để khớp với pipeline đã đánh giá. |
| 17–19 | <code>(&quot;svm&quot;, LinearSVC(loss=&quot;squared_hinge&quot;, dual=&quot;auto&quot;, class_weight=&quot;balanced&quot;, C=best_C,</code><br><code>max_iter=int(MAX_ITER), random_state=SEED)),</code><br><code>])</code> | Dùng đúng C thắng, loss, dual, cân bằng lớp, giới hạn số vòng và seed như lượt tìm kiếm. |
| 20–22 | <code>t0 = time.perf_counter()</code><br><code>final.fit(X_all[is_train], y[is_train])</code><br><code>print(f&quot;Huấn luyện lại {BEST} (C = {best_C}) trên {is_train.sum()} ảnh train: {time.perf_counter() - t0:.1f}s&quot;)</code> | Đo thời gian và fit trên phần train mixed. In tên cấu hình, số ảnh và thời gian riêng lần huấn luyện lại. |
| 25–26 | <code>agree = (final.predict(X_all) == PREDS[BEST, &quot;mixed&quot;]).mean()</code><br><code>print(f&quot;Trùng với dự đoán đã báo cáo: {agree:.2%}&quot;)</code> | So sánh dự đoán mới và dự đoán đã báo cáo theo từng ảnh, in tỷ lệ trùng. Nhãn trùng không chứng minh các hệ số giống hệt. |
| 27–28 | <code>if agree &lt; 1:</code><br><code>print(&quot;  CẢNH BÁO: mô hình lưu khác mô hình đã báo cáo, kiểm tra lại trước khi dùng cho demo&quot;)</code> | Nếu có ít nhất một nhãn khác, in cảnh báo để kiểm tra trước khi dùng demo. |
| 32–36 | <code>scaler = copy.deepcopy(final.named_steps[&quot;scaler&quot;])</code><br><code>scaler.scale_ = scaler.scale_ / final.named_steps[&quot;blocks&quot;].weights_</code><br><code>demo_model = Pipeline([(&quot;scaler&quot;, scaler), (&quot;svm&quot;, final.named_steps[&quot;svm&quot;])])</code><br><code>same = (demo_model.predict(X_all) == final.predict(X_all)).mean()</code><br><code>print(f&quot;Sau khi gộp BlockWeights vào StandardScaler: trùng {same:.2%} dự đoán&quot;)</code> | Sao chép scaler và chia scale_ cho trọng số khối. Với đầu vào x, (x−μ)/(σ/w) = w(x−μ)/σ. Pipeline demo dùng scaler đã gộp và SVM cũ. So nhãn trên toàn bộ X rồi in tỷ lệ trùng. |
| 40 | <code>import skimage</code> | Nhập scikit-image để lưu phiên bản bộ trích đặc trưng. |
| 42–47 | <code>features = [</code><br><code>{&quot;block&quot;: &quot;hog&quot;, &quot;dim&quot;: sizes[0], &quot;skimage_hog&quot;: HOG_PARAMS, &quot;gray&quot;: &quot;cv2.COLOR_RGB2GRAY&quot;,</code><br><code>&quot;note&quot;: &quot;use_mask -&gt; tô trắng (255) nền ngoài mask trước khi đổi sang xám&quot;},</code><br><code>{&quot;block&quot;: &quot;hsv_hist&quot;, &quot;dim&quot;: sizes[1], &quot;bins&quot;: HSV_BINS, &quot;color&quot;: &quot;cv2.COLOR_RGB2HSV_FULL&quot;,</code><br><code>&quot;note&quot;: &quot;histogram 3D (h, s, v) chuẩn hoá tổng = 1; use_mask -&gt; chỉ đếm pixel trong mask&quot;},</code><br><code>]</code> | Ghi hai phần của vector theo thứ tự HOG rồi HSV. Lưu số chiều thực, cấu hình HOG, quy ước màu, số bin và cách dùng mask tương ứng. |
| 48–49 | <code>versions = {&quot;python&quot;: platform.python_version(), &quot;scikit-learn&quot;: sklearn.__version__,</code><br><code>&quot;numpy&quot;: np.__version__, &quot;opencv&quot;: cv2.__version__, &quot;scikit-image&quot;: skimage.__version__}</code> | Ghi thêm phiên bản scikit-image bên cạnh Python, NumPy, sklearn và OpenCV. |
| 52 | <code>name = f&quot;{MODEL}_{BEST}_mixed&quot;</code> | Tạo tên file kết hợp họ mô hình, cấu hình thắng và cách chia mixed. |
| 53 | <code>joblib.dump(demo_model, f&quot;{OUTPUT_DIR}/{name}.joblib&quot;)</code> | Lưu bộ chuẩn hóa và SVM đã học vào một file joblib. Bước đọc ảnh/trích đặc trưng vẫn nằm ngoài pipeline này. |
| 55–57 | <code>config = {</code><br><code>&quot;model&quot;: MODEL, &quot;config&quot;: BEST, &quot;scheme&quot;: &quot;mixed&quot;, &quot;C&quot;: best_C,</code><br><code>&quot;model_file&quot;: f&quot;{name}.joblib&quot;,</code> | Bắt đầu từ điển metadata và gắn mô hình, cấu hình, scheme, C, tên file trọng số để có thể ghép đúng cặp file. |
| 58 | <code>&quot;class_names&quot;: CLASS_NAMES,</code> | Ghi danh sách nhãn để demo ánh xạ chỉ số dự đoán 0–3 về độ chín. |
| 59–64 | <code>&quot;input&quot;: {</code><br><code>&quot;image&quot;: &quot;ảnh 224 x 224 (pad vuông -&gt; resize) + mask Otsu kênh S, như notebook preprocessing&quot;,</code><br><code>&quot;svm_size&quot;: SVM_SIZE,</code><br><code>&quot;resize_image&quot;: &quot;cv2.INTER_AREA&quot;, &quot;resize_mask&quot;: &quot;cv2.INTER_NEAREST&quot;,</code><br><code>&quot;use_mask&quot;: best_mask,</code><br><code>},</code> | Mô tả quá trình tạo đầu vào gồm ảnh pad/resize, cạnh 128, phép nội suy riêng cho ảnh và mask, cùng cờ có cần dùng mask. |
| 65–66 | <code>&quot;features&quot;: features,</code><br><code>&quot;n_features&quot;: int(X_all.shape[1]),</code> | Ghi thứ tự các khối đặc trưng và tổng số cột đầu vào pipeline. |
| 67 | <code>&quot;f1_macro&quot;: {r.split: round(float(r.f1_macro), 4) for r in best_rows.itertuples()},</code> | Lưu F1 macro val/test mixed, làm tròn bốn số lẻ theo tên split. |
| 68–69 | <code>&quot;versions&quot;: versions,</code><br><code>}</code> | Gắn môi trường tạo mô hình và đóng cấu trúc metadata. |
| 70–71 | <code>with open(f&quot;{OUTPUT_DIR}/{name}_config.json&quot;, &quot;w&quot;, encoding=&quot;utf-8&quot;) as f:</code><br><code>json.dump(config, f, ensure_ascii=False, indent=2)</code> | Ghi JSON UTF-8, giữ nguyên chữ Việt và thụt hai dấu cách để dễ kiểm tra bằng mắt. |
| 72–73 | <code>print(f&quot;Đã lưu {OUTPUT_DIR}/{name}.joblib và {name}_config.json&quot;)</code><br><code>print(json.dumps(config, ensure_ascii=False, indent=2))</code> | In vị trí hai file rồi hiển thị lại nội dung JSON đã chuẩn bị. |
