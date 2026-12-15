# SVM tuyến tính trên histogram HSV

[Mục lục](README.md) · [Notebook gốc](../../notebooks/svm_color/svm_color.ipynb)

## Từ ảnh vỏ chuối đến một dự đoán

Histogram HSV trả lời câu hỏi “màu nào xuất hiện và chiếm bao nhiêu diện tích?”. Nó bỏ thông tin vị trí. Hai ảnh có các pixel giống nhau nhưng sắp xếp khác nhau sẽ có cùng histogram nếu vùng chọn như nhau. Hue thể hiện sắc màu, saturation thể hiện độ bão hòa, value thể hiện độ sáng. Một pixel vừa vàng, vừa bão hòa, vừa sáng được đếm vào **một ô kết hợp H–S–V**. Bài toán sau đó là dự đoán một trong bốn lớp từ các tỷ lệ màu này. Mendoza và Aguilera đã dùng màu, đốm nâu và kết cấu để khảo sát độ chín. Zhu và Spachos dùng SVM trên đặc trưng màu và kết cấu. Các bài này cung cấp cơ sở chọn tín hiệu và họ mô hình, còn histogram HSV 12³ là thiết kế của đồ án. [Mendoza & Aguilera](https://doi.org/10.1111/j.1365-2621.2004.tb09932.x) · [Zhu & Spachos](https://arxiv.org/abs/2101.01418)

**Căn cứ từ dữ liệu.** [Phân tích Fisher theo cặp lớp](01_eda.md#fisher-hsv) cho thấy tín hiệu màu thay đổi theo giai đoạn chín. Trên BananaImageBD, tỷ lệ xanh có điểm 1,3037 khi so Green với Semi-ripe, nhưng chỉ 0,0320 khi so Ripe với Overripe. Nhóm thử histogram để giữ thông tin về nhiều vùng màu. Trong [ô 25](../../notebooks/svm_color/svm_color.ipynb), SVM màu đạt macro-F1 0,835 khi dùng toàn ảnh và 0,774 khi dùng mask trên test mixed. Với mô hình huấn luyện theo cách chia external, các điểm trên BananaImageBD lần lượt là 0,314 và 0,496. Hai cặp điểm so tác động của mask trong từng giao thức. Cả bốn cấu hình đều dùng HSV.

**Ví dụ lượng tử hóa.** Pixel HSV_FULL (64, 128, 255) vào các khoảng (3, 6, 11) khi dùng 12 bin mỗi chiều. Chỉ số phẳng bắt đầu từ 0 là (3 × 12 + 6) × 12 + 11 = 515. Nếu có 40 trong 100 pixel được chọn rơi vào ô 515 thì đặc trưng ở đó là 0,40. Các pixel nền cũng tham gia phép đếm ở chế độ toàn ảnh. [OpenCV, quy ước HSV_FULL](https://docs.opencv.org/4.x/d8/d01/group__imgproc__color__conversions.html)

### Tham số của ba SVM và căn cứ

| Tham số | Giá trị thực thi | Vì sao có giá trị này? |
|---|---|---|
| HSV_BINS | 12 mỗi kênh, 1.728 chiều | H chia thành các khoảng xấp xỉ 30°. Khối màu ít hơn 57,8% số chiều so với 16³ = 4.096 ô. [So sánh kích thước 8, 12 và 16 khoảng](../../notebooks/README.md#hsv-bins). Chỉ 12 đã được chạy. |
| SVM_SIZE, mask | 128 × 128, thử cả True và False | Dùng cùng độ phân giải cho ba phương pháp, giảm công trích đặc trưng so với 224. Hai chế độ là một thí nghiệm về tác dụng của nền. |
| StandardScaler() | with_mean=True, with_std=True | Mặc định bộ chuẩn hóa theo từng cột. Tránh để bin có biên độ lớn chi phối hàm phạt. Học riêng trên phần train mỗi fold. |
| LinearSVC | penalty L2, squared_hinge, dual=auto, multi_class=ovr, tol=0.0001 | L2, mất mát bình phương phần vi phạm biên, chiến lược một-chống-còn-lại và dung sai đều khớp mặc định sklearn 1.6.1. Code truyền loss và dual tường minh. 4 lớp tạo 4 hàm điểm, predict lấy lớp có điểm cao nhất. |
| class_weight, max_iter | balanced, 1.000.000 | Hai thay đổi so với mặc định None và 1.000. Với balanced, trọng số lớp j là n/(4 × nⱼ) khi cả bốn lớp có mặt. Trần vòng lặp cao cho phép chờ hội tụ. Trần không phải số vòng đã chạy. |
| PARAM_GRID | 0.0001, 0.001, 0.01, 0.1 | Bốn mức kế tiếp cách nhau 10 lần. C điều khiển đánh đổi giữa chuẩn của trọng số và phạt vi phạm biên. C=1.0 là mặc định LinearSVC khi không truyền C. **Nhóm xác nhận đã loại C=1 do thời gian huấn luyện quá lâu.** Không có thời gian đo cho C=1 trong các bảng grid đã lưu của ba notebook. |
| CV, scoring, refit | 5 fold theo nhóm, f1_macro, refit=True | Dùng PredefinedSplit để ảnh cùng nhóm không đi vào hai fold. Macro-F1 cho mỗi lớp trọng số bằng nhau. refit=True là mặc định, fit lại cấu hình đứng đầu trên toàn bộ train. |
| Seed và tài nguyên | 42, n_jobs=−1, batch_size=32 của joblib, 200 dự đoán đơn | Seed và 200 là quy ước của nhóm. Nhiều worker và gom tác vụ ảnh thành lô phục vụ tốc độ. Lô 32 là đơn vị điều phối CPU, không tham gia bài toán tối ưu của SVM. |
| Bootstrap | 1.000 lần lấy mẫu ảnh có hoàn lại | Hàm nhóm viết ước lượng SD của điểm trên bộ ảnh đã chấm. Chọn B lớn hơn thường làm ước lượng ổn định hơn và tăng chi phí. B=1.000 là lựa chọn thực nghiệm. |

Các giá trị mặc định đối chiếu với phiên bản **scikit-learn 1.6.1** do cell xuất mô hình ghi lại. Dùng bộ giải tuyến tính cho phép làm việc trên vector đặc trưng và đối chiếu các loại đặc trưng với cùng một luật phân loại. Hai thư viện chuẩn hóa và chọn C cũng được gọi trong pipeline đó. [LinearSVC 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html) · [StandardScaler 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.StandardScaler.html) · [GridSearchCV 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.GridSearchCV.html) · [Fan và cộng sự, LIBLINEAR](https://www.jmlr.org/papers/v9/fan08a.html) · [Lý do nhóm ghi trong tài liệu dự án](../../notebooks/README.md)

**Chi phí cụ thể của lưới C.** Với HSV ở mixed, không mask, log cell 23 ghi 6,01 giây/fold tại C=0,0001, 22,11 giây tại 0,001, 158,20 giây tại 0,01 và 1.141,16 giây tại 0,1. Thời gian tăng khoảng 7,2 lần từ 0,01 lên 0,1 trong phép đo này. CV chọn C=0,01. Lý do loại C=1 do nhóm cung cấp, thời gian các C còn lại lấy từ log. Bốn C × năm fold tạo 20 lượt chấm cho mỗi cặp (scheme, mask), sau đó thêm một lượt refit. Thời gian thực trên CPU chạy song song khác tổng số giây cộng riêng từng fold.

**Luồng một hàng dữ liệu.** Manifest → đọc RGB và mask → 128 × 128 → histogram xác suất → chuẩn hóa bằng thống kê train → bốn điểm SVM → nhãn. Các file joblib chỉ lưu từ bước chuẩn hóa trở đi. Cấu hình JSON lưu thông tin để dựng lại đúng các bước trước đó.

## Đối chiếu theo từng cell

[Đọc ảnh](#cell-7) · [Tính điểm](#cell-9) · [Tạo histogram](#cell-15) · [Dò C](#cell-22) · [Đọc log](#cell-23) · [Lưu mô hình](#cell-34)

Số cell bắt đầu từ 1, tính cả các cell Markdown. Số dòng bắt đầu từ 1 bên trong từng cell. Bảng giữ nguyên mã thực thi, rút chú thích ở cuối dòng khi đã giải nghĩa. Các dòng nối cùng biểu thức được đọc chung.

<a id="cell-3"></a>

### Cell 3 · Cấu hình của lượt chạy

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4 | <code>MODEL      = &quot;svm_color&quot;</code> | Đặt tên phương pháp để ghép kết quả theo mô hình sau này. |
| 5 | <code>DATA_DIR   = &quot;/kaggle/input/notebooks/kimlunl/cs231-r12-data-preprocessing/banana_preprocessed&quot;</code> | Đọc bộ ảnh, mask và manifest từ output Kaggle của tiền xử lý. Thay đường dẫn khi đổi môi trường. |
| 6 | <code>OUTPUT_DIR = f&quot;/kaggle/working/{MODEL}&quot;</code> | Dành một thư mục kết quả riêng theo MODEL để các notebook không ghi đè nhau. |
| 8 | <code>USE_MASK = [True, False]</code> | Cả hai chế độ đều được huấn luyện lại. Đối chứng toàn ảnh cho biết tách nền ảnh hưởng bao nhiêu. |
| 9 | <code>SCHEMES  = [&quot;mixed&quot;, &quot;external&quot;]</code> | Lặp trên hai cách chia của cùng manifest để đo hiệu năng khi đổi nguồn. |
| 10 | <code>SVM_SIZE = 128</code> | Cạnh ảnh đầu vào của SVM là 128 pixel. Chuẩn hóa kích thước để ba SVM xử lý cùng độ phân giải với chi phí thấp. |
| 12 | <code>HSV_BINS = 12</code> | Chia mỗi trục H, S, V thành 12 khoảng. Ba chỉ số cùng nhau xác định một trong 12³ = 1.728 ô. |
| 15 | <code>PARAM_GRID = {&quot;C&quot;: [0.0001, 0.001, 0.01, 0.1]}</code> | Bốn ứng viên C cách nhau theo bậc 10. C càng lớn càng phạt các mẫu vi phạm biên. Nhóm xác nhận đã loại C = 1 vì train quá lâu. CV chỉ so bốn giá trị ghi ở đây. |
| 16 | <code>MAX_ITER   = 1e6</code> | Cho phép tối đa một triệu vòng giải để giảm nguy cơ dừng trước hội tụ. Đây là trần, thời điểm dừng thực tế còn do tiêu chí dung sai. |
| 17 | <code>N_JOBS     = -1</code> | Joblib dùng các CPU mà môi trường cấp cho trích đặc trưng và tìm C. Đây là tham số tài nguyên. |
| 18 | <code>N_LATENCY  = 200</code> | Đo tối đa 200 lượt dự đoán đơn để ước lượng thời gian của pipeline khi đầu vào đã là vector. |
| 19 | <code>SEED       = 42</code> | Giữ mốc ngẫu nhiên 42 cho các thao tác có dùng seed. Đổi seed có thể đổi mẫu minh họa và độ lệch bootstrap. |

<a id="cell-4"></a>

### Cell 4 · Thư viện và thư mục làm việc

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 5 | <code>import contextlib</code> | Cung cấp contextmanager dùng để thay callback joblib có thời hạn ở bước tìm C. |
| 6 | <code>import json</code> | Mã hóa ma trận nhầm lẫn và tham số thành JSON để có thể đặt vào một ô CSV hoặc lưu cấu hình demo. |
| 7 | <code>import os</code> | Nối đường dẫn, tạo thư mục và xem số lõi CPU. |
| 8 | <code>import time</code> | Đo thời gian trích đặc trưng, fit và predict bằng bộ đếm thời gian. |
| 10 | <code>import cv2</code> | OpenCV giải mã ảnh, resize và đổi hệ màu. |
| 11 | <code>import joblib</code> | Truy cập callback của joblib và tuần tự hóa pipeline đã fit. |
| 12 | <code>import matplotlib.pyplot as plt</code> | Tạo hình minh họa đặc trưng, lỗi dự đoán và ma trận nhầm lẫn. |
| 13 | <code>import numpy as np</code> | Thao tác trên pixel, vector đặc trưng, chỉ số ảnh và các ma trận bootstrap. |
| 14 | <code>import pandas as pd</code> | Đọc manifest, lọc theo split, ghép các bản ghi thí nghiệm và xuất CSV. |
| 15 | <code>from joblib import Parallel, delayed</code> | delayed mô tả công việc cho một ảnh, Parallel thực thi danh sách công việc. |
| 16 | <code>from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support</code> | Nhập các hàm tính tỷ lệ đúng, đếm cặp thật–đoán và tính precision/recall/F1 theo lớp. |
| 17 | <code>from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit</code> | GridSearchCV chấm từng C, ParameterGrid đếm số tổ hợp, PredefinedSplit giữ đúng fold theo nhóm trong manifest. |
| 18 | <code>from sklearn.pipeline import Pipeline</code> | Pipeline buộc các bước biến đổi và phân loại được fit lại cùng nhau trong mỗi fold. |
| 19 | <code>from sklearn.preprocessing import StandardScaler</code> | Lớp chuẩn hóa học trung bình và độ lệch chuẩn từng cột đặc trưng từ dữ liệu huấn luyện. |
| 20 | <code>from sklearn.svm import LinearSVC</code> | Bộ phân loại SVM tuyến tính của scikit-learn dùng bộ giải LIBLINEAR. |
| 21 | <code>from tqdm.auto import tqdm</code> | Thanh tiến độ phù hợp môi trường notebook. |
| 23 | <code>os.makedirs(OUTPUT_DIR, exist_ok=True)</code> | Tạo thư mục đầu ra nếu chưa tồn tại. Cho phép chạy lại cell khi thư mục đã có. |
| 24 | <code>print(&quot;Số lõi CPU:&quot;, os.cpu_count())</code> | In số CPU hệ thống báo cho Python. Số in ra trong các notebook SVM là 4. |

<a id="cell-7"></a>

### Cell 7 · Đọc ảnh, mask và manifest

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 7 | <code>CLASS_NAMES = [&quot;Unripe&quot;, &quot;Half_Ripe&quot;, &quot;Ripe&quot;, &quot;Overripe&quot;]</code> | Thứ tự nhãn là hợp đồng giữa chỉ số 0–3, cột ma trận, F1 từng lớp và nhãn hiển thị trong demo. |
| 10–11 | <code>def read_rgb(path):</code><br><code>&quot;&quot;&quot;Đọc ảnh thành RGB uint8 (đọc qua bytes để chạy được cả đường dẫn có dấu).&quot;&quot;&quot;</code> | Hàm nhận đường dẫn ảnh và trả về mảng RGB uint8. |
| 13 | <code>bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)</code> | Đọc byte của đường dẫn bằng NumPy rồi giải mã màu bằng OpenCV. Mảng hiện ở thứ tự kênh BGR. |
| 14–15 | <code>if bgr is None:</code><br><code>raise ValueError(f&quot;Không đọc được ảnh {path}&quot;)</code> | Nếu bộ giải mã trả None, dừng tại ảnh lỗi với đường dẫn để truy nguyên. |
| 16 | <code>return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)</code> | Hoán đổi thứ tự kênh sang RGB, hệ mà các hàm đặc trưng bên dưới nhận. |
| 19–20 | <code>def read_mask(path):</code><br><code>&quot;&quot;&quot;Mask đã lưu -&gt; mảng bool (True = chuối).&quot;&quot;&quot;</code> | Hàm nhận đường dẫn mask do preprocessing lưu. |
| 22 | <code>return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) &gt; 127</code> | Giải mã một kênh xám rồi so với 127. Mỗi pixel trở thành True hoặc False để lập chỉ mục ảnh. |
| 25–26 | <code>def load_manifest(data_dir):</code><br><code>&quot;&quot;&quot;Đọc manifest.csv, đổi đường dẫn ảnh / mask thành đường dẫn đầy đủ theo ``data_dir``.&quot;&quot;&quot;</code> | Hàm nhận thư mục chứa gói dữ liệu và chuẩn bị bảng chỉ mục. |
| 27 | <code>df = pd.read_csv(os.path.join(data_dir, &quot;manifest.csv&quot;))</code> | Đọc một hàng mỗi ảnh từ manifest.csv. |
| 29 | <code>df[&quot;image_path&quot;] = [os.path.join(data_dir, p) for p in df.image_path]</code> | Nối đường dẫn ảnh tương đối với thư mục gốc của input Kaggle. |
| 30 | <code>df[&quot;mask_path&quot;] = [os.path.join(data_dir, p) for p in df.mask_path]</code> | Thực hiện cùng phép nối cho đường dẫn mask. |
| 31 | <code>return df</code> | Trả bảng đã sẵn sàng để đọc từng cặp ảnh và mask theo cùng hàng. |

<a id="cell-9"></a>

### Cell 9 · Độ đo, bootstrap, ma trận nhầm lẫn

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 9 | <code>METRICS = [&quot;accuracy&quot;, &quot;precision_macro&quot;, &quot;recall_macro&quot;, &quot;f1_macro&quot;]</code> | Danh sách tên bốn chỉ số dùng nhất quán khi tính SD và in kết quả. |
| 10 | <code>ALL_LABELS = list(range(len(CLASS_NAMES)))</code> | Tạo danh sách chỉ số nhãn 0, 1, 2, 3 để giữ ma trận nhất quán dù có lớp vắng mặt. |
| 13–14 | <code>def scores(y_true, y_pred):</code><br><code>&quot;&quot;&quot;accuracy + precision / recall / F1 macro. Lớp không có ảnh thật nào thì bỏ khỏi trung bình macro.&quot;&quot;&quot;</code> | Hàm nhận hai vector nhãn cùng thứ tự ảnh và trả độ đo toàn tập. |
| 15 | <code>present = np.unique(y_true)</code> | Xác định tập lớp thực sự xuất hiện trong nhãn thật, để trung bình macro không bị pha bởi lớp không có mẫu. |
| 16–17 | <code>precision, recall, f1, _ = precision_recall_fscore_support(</code><br><code>y_true, y_pred, labels=present, average=&quot;macro&quot;, zero_division=0)</code> | Với mỗi lớp, tính precision, recall, F1 rồi lấy trung bình đều. Khi mẫu số bằng 0, quy ước trả 0. Dấu gạch dưới nhận phần support không dùng. |
| 18–19 | <code>return {&quot;accuracy&quot;: accuracy_score(y_true, y_pred),</code><br><code>&quot;precision_macro&quot;: precision, &quot;recall_macro&quot;: recall, &quot;f1_macro&quot;: f1}</code> | Tỷ lệ đúng tính trên từng ảnh. Ba chỉ số còn lại mang trọng số bằng nhau theo lớp và được trả theo khóa dùng trong CSV. |
| 22–27 | <code>def bootstrap_std(y_true, y_pred, n_boot=1000, seed=42):</code><br><code>&quot;&quot;&quot;Độ lệch chuẩn của 4 độ đo khi lấy mẫu lại (có hoàn lại) tập đánh giá ``n_boot`` lần.</code><br><code>Giống hệt việc gọi ``scores`` ``n_boot`` lần, nhưng tính bằng numpy cho mọi lần lấy mẫu cùng lúc</code><br><code>(ma trận nhầm lẫn của từng lần lấy mẫu -&gt; precision / recall / F1), nhanh hơn ~100 lần.</code><br><code>&quot;&quot;&quot;</code> | Khai báo phép bootstrap với 1.000 lần và seed mặc định 42 của hàm nhóm viết. Chuỗi mô tả nói rõ lấy mẫu có hoàn lại và cách vector hóa. |
| 28 | <code>y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)</code> | Đưa nhãn thật và dự đoán về ndarray để cùng lập chỉ mục bằng mảng hai chiều. |
| 29 | <code>k, n = len(CLASS_NAMES), len(y_true)</code> | k là số lớp, n là số ảnh của đúng tập đang đánh giá. |
| 30 | <code>rng = np.random.default_rng(seed)</code> | Tạo bộ sinh số ngẫu nhiên riêng cho việc lấy mẫu lại. |
| 32 | <code>idx = np.stack([rng.integers(0, n, n) for _ in range(n_boot)])</code> | Mỗi hàng lấy n chỉ số từ 0 đến n−1, có thể lặp. Cùng idx dùng cho cả nhãn thật và đoán để giữ cặp của từng ảnh. |
| 34 | <code>cell = y_true[idx] * k + y_pred[idx] + np.arange(n_boot)[:, None] * k * k</code> | Mã hóa bộ ba (lần bootstrap, lớp thật, lớp đoán) thành một số nguyên. Với k=4, mỗi lần có 16 vị trí riêng. |
| 35 | <code>cm = np.bincount(cell.ravel(), minlength=n_boot * k * k).reshape(n_boot, k, k).astype(float)</code> | Đếm tần số tất cả mã, điền đủ cả ô 0 rồi đổi hình dạng về (số lần, k, k). Ép float để tính tỷ số. |
| 38 | <code>tp, support, predicted = np.diagonal(cm, axis1=1, axis2=2), cm.sum(2), cm.sum(1)</code> | Đường chéo là TP. Tổng theo cột dự đoán (trục 2) cho số ảnh thật từng lớp. Tổng theo hàng thật (trục 1) cho số lần dự đoán từng lớp. |
| 39 | <code>present = support &gt; 0</code> | Ghi nhận lớp có ít nhất một ảnh thật trong mỗi mẫu bootstrap. |
| 40 | <code>precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted &gt; 0)</code> | Precision = số đúng của lớp chia số lần mô hình dự đoán lớp đó. Giữ 0 khi mẫu số bằng 0. |
| 41 | <code>recall = np.divide(tp, support, out=np.zeros_like(tp), where=support &gt; 0)</code> | Recall = số đúng của lớp chia số ảnh thực sự thuộc lớp đó. Chỉ chia ở vị trí có mẫu. |
| 42 | <code>f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=(support + predicted) &gt; 0)</code> | F1 = 2×TP/(số ảnh thật + số lần dự đoán). Tính theo lớp cho từng lần bootstrap. |
| 44–46 | <code>def macro(v):</code><br><code>return (v * present).sum(1) / present.sum(1)</code> | Hàm con nhân với mặt nạ lớp có mặt rồi lấy trung bình theo các lớp đó, riêng cho từng lần lặp. |
| 48–49 | <code>values = {&quot;accuracy&quot;: tp.sum(1) / n, &quot;precision_macro&quot;: macro(precision),</code><br><code>&quot;recall_macro&quot;: macro(recall), &quot;f1_macro&quot;: macro(f1)}</code> | Accuracy dùng tổng TP chia n. Ba điểm macro dùng hàm trên. Mỗi khóa chứa một dãy gồm n_boot giá trị. |
| 51 | <code>return {f&quot;{m}_std&quot;: float(np.std(values[m], ddof=1)) for m in METRICS}</code> | np.std với ddof=1 dùng mẫu số B−1 cho B lần lặp. Trả bốn khóa hậu tố _std bằng số thực Python. |
| 54–55 | <code>def evaluate(y_true, y_pred, n_boot=1000, seed=42):</code><br><code>&quot;&quot;&quot;Mọi cột độ đo của 1 dòng results.csv.&quot;&quot;&quot;</code> | Gom mọi chỉ số của một cấu hình trên một tập thành một bản ghi. |
| 56 | <code>cm = confusion_matrix(y_true, y_pred, labels=ALL_LABELS)</code> | Đếm ma trận 4×4. Hàng là nhãn thật, cột là nhãn dự đoán. |
| 57 | <code>f1_per_class = f1_score(y_true, y_pred, labels=ALL_LABELS, average=None, zero_division=0)</code> | Trả bốn F1 riêng theo đúng thứ tự nhãn, kể cả lớp có mẫu số bằng 0. |
| 58 | <code>return {&quot;n&quot;: len(y_true),</code> | Ghi kích thước tập đánh giá để người đọc biết mẫu số của accuracy. |
| 59 | <code>**scores(y_true, y_pred),</code> | Ghép các điểm đo trực tiếp trên toàn bộ tập vào bản ghi. |
| 60 | <code>**bootstrap_std(y_true, y_pred, n_boot, seed),</code> | Ghép thêm độ lệch chuẩn bootstrap. Chỉ lấy mẫu lại cặp nhãn đã dự đoán, không fit lại mô hình. |
| 61 | <code>**{f&quot;f1_{c}&quot;: f for c, f in zip(CLASS_NAMES, f1_per_class)},</code> | Ghép tên lớp với F1, tạo các cột như f1_Ripe để compare đọc lại. |
| 62 | <code>&quot;cm&quot;: json.dumps(cm.tolist())}</code> | Đổi mảng đếm sang list và tuần tự hóa JSON giữ nguyên bố cục hàng–cột khi ghi CSV. |
| 65–66 | <code>def summary_table(results, split, scheme):</code><br><code>&quot;&quot;&quot;Bảng &quot;mean ± std&quot; cho slide, sắp theo macro-F1 giảm dần.&quot;&quot;&quot;</code> | Hàm định dạng một bảng để đọc và trình bày. |
| 68 | <code>r = results[(results.split == split) &amp; (results.scheme == scheme)].sort_values(&quot;f1_macro&quot;, ascending=False)</code> | Giữ đúng cả scheme và split rồi sắp giảm theo macro-F1. Chỉ lọc split=test có thể trộn hai tập nội bộ khác nhau. |
| 69 | <code>table = r[[&quot;model&quot;, &quot;config&quot;]].copy()</code> | Sao chép tên mô hình và cấu hình để tạo bảng hiển thị riêng. |
| 70–71 | <code>for m in METRICS:</code><br><code>table[m] = [f&quot;{mean:.3f} ± {std:.3f}&quot; for mean, std in zip(r[m], r[f&quot;{m}_std&quot;])]</code> | Theo từng chỉ số, ghép điểm thực và SD thành chuỗi ba số lẻ có dấu ±. Tên biến mean ở đây đọc giá trị điểm thực. |
| 72 | <code>return table.reset_index(drop=True)</code> | Đánh số hàng lại sau khi sắp xếp. |
| 75–77 | <code>def as_array(cm):</code><br><code>&quot;&quot;&quot;Ma trận nhầm lẫn từ chuỗi JSON (cột cm của results.csv) hoặc list.&quot;&quot;&quot;</code><br><code>return np.array(json.loads(cm) if isinstance(cm, str) else cm)</code> | Nếu ma trận là chuỗi CSV thì giải mã JSON, nếu đã ở dạng list thì dùng trực tiếp. Cả hai được đổi thành ndarray. |
| 80–82 | <code>def plot_confusion(cm, title=&quot;&quot;, ax=None):</code><br><code>&quot;&quot;&quot;Ma trận nhầm lẫn chuẩn hoá theo hàng (= recall từng lớp), ô ghi cả số ảnh.&quot;&quot;&quot;</code><br><code>cm = as_array(cm)</code> | Nhận ma trận cùng tiêu đề và trục tùy chọn, rồi chuẩn hóa kiểu dữ liệu bằng hàm trên. |
| 84 | <code>ratio = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)</code> | Chia từng ô cho tổng của hàng nhãn thật. Giữ trục cột cho broadcasting và dùng mẫu số tối thiểu 1 ở hàng trống. |
| 85–86 | <code>if ax is None:</code><br><code>_, ax = plt.subplots(figsize=(4.6, 4))</code> | Khi người gọi chưa cấp trục vẽ, tạo một khung hình 4,6 × 4 inch. |
| 87 | <code>ax.imshow(ratio, cmap=&quot;Blues&quot;, vmin=0, vmax=1)</code> | Tô ô theo tỷ lệ trong hàng, cố định dải màu từ 0 đến 1 để các hình so sánh được. |
| 88–89 | <code>for i in range(len(cm)):</code><br><code>for j in range(len(cm)):</code> | Duyệt từng hàng thật và từng cột dự đoán. |
| 91–92 | <code>ax.text(j, i, f&quot;{ratio[i, j]:.2f}\n({cm[i, j]})&quot;, ha=&quot;center&quot;, va=&quot;center&quot;, fontsize=8,</code><br><code>color=&quot;white&quot; if ratio[i, j] &gt; 0.5 else &quot;black&quot;)</code> | Đặt tỷ lệ hai số lẻ và số ảnh chính xác vào tâm ô. Đổi chữ sang trắng trên nền có tỷ lệ vượt 0,5 để dễ đọc. |
| 93 | <code>ax.set_xticks(range(len(cm)), CLASS_NAMES, rotation=30, ha=&quot;right&quot;)</code> | Gắn nhãn cột theo thứ tự lớp. Xoay 30° để tên không đè nhau. |
| 94 | <code>ax.set_yticks(range(len(cm)), CLASS_NAMES)</code> | Dùng cùng thứ tự cho các hàng nhãn thật. |
| 95–96 | <code>ax.set_xlabel(&quot;Dự đoán&quot;)</code><br><code>ax.set_ylabel(&quot;Nhãn thật&quot;)</code> | Ghi rõ chiều dự đoán trên trục ngang và chiều nhãn thật trên trục dọc. |
| 97–98 | <code>ax.set_title(title, fontsize=10)</code><br><code>return ax</code> | Đặt tiêu đề và trả trục để có thể bố trí nhiều mô hình cạnh nhau. |
| 101–103 | <code>def top_confusions(cm, k=5):</code><br><code>&quot;&quot;&quot;Các cặp (thật -&gt; đoán) nhầm nhiều nhất, vd. Half_Ripe -&gt; Ripe.&quot;&quot;&quot;</code><br><code>cm = as_array(cm)</code> | Hàm lấy tối đa k hướng nhầm phổ biến, mặc định 5, nhận ma trận từ list hoặc chuỗi. |
| 105–107 | <code>rows = [{&quot;that&quot;: CLASS_NAMES[i], &quot;doan&quot;: CLASS_NAMES[j], &quot;so_anh&quot;: int(cm[i, j]),</code><br><code>&quot;ti_le_trong_lop&quot;: round(cm[i, j] / max(cm[i].sum(), 1), 3)}</code><br><code>for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] &gt; 0]</code> | Với mỗi ô ngoài đường chéo có số ảnh dương, lưu tên lớp thật, tên lớp đoán, số ảnh và tỷ lệ trên lớp thật. Hai hướng A→B và B→A là hai lỗi khác nhau. |
| 108 | <code>table = pd.DataFrame(rows, columns=[&quot;that&quot;, &quot;doan&quot;, &quot;so_anh&quot;, &quot;ti_le_trong_lop&quot;])</code> | Tạo DataFrame có bộ cột xác định kể cả khi không tìm thấy lỗi. |
| 109 | <code>return table.sort_values(&quot;so_anh&quot;, ascending=False).head(k).reset_index(drop=True)</code> | Xếp theo số ảnh sai giảm dần, lấy k hàng đầu rồi đánh lại chỉ số. Xếp theo số ảnh có thể ưu tiên lớp đông. |

<a id="cell-11"></a>

### Cell 11 · Phân bố nhãn của mixed

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>df = load_manifest(DATA_DIR)</code> | Đọc manifest và giữ nguyên thứ tự ảnh cho mọi mảng phía sau. |
| 3 | <code>y = df.label_idx.to_numpy()</code> | Lấy nhãn số đúng hàng với ma trận đặc trưng X. |
| 4 | <code>print(len(df), &quot;ảnh&quot;)</code> | In số hàng manifest. Lần chạy lưu trong notebook có 6.082 ảnh. |
| 7 | <code>pd.crosstab(df.split_mixed, df.label)[CLASS_NAMES]</code> | Đếm từng nhãn theo train/val/test mixed. Sắp cột theo thứ tự độ chín thay vì thứ tự tên. |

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

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 3 | <code>pd.crosstab(df.split_external, df.dataset)</code> | Đếm số ảnh từ từng nguồn cho mỗi phần của giao thức external. Hàng external cho biết nguồn nào đã được giữ riêng. |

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

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 6 | <code>HSV_CHANNELS = [&quot;H&quot;, &quot;S&quot;, &quot;V&quot;]</code> | Tên ba trục dùng trong hình minh họa các phân phối màu. |
| 9–11 | <code>def to_hsv(rgb):</code><br><code>&quot;&quot;&quot;RGB uint8 -&gt; HSV uint8, cả 3 kênh 0..255 (H dùng đủ 0-255 thay vì 0-179 của COLOR_RGB2HSV).&quot;&quot;&quot;</code><br><code>return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)</code> | Chuyển RGB uint8 sang HSV_FULL. H, S, V cùng được mã hóa 0–255, nên có thể dùng cùng phép lượng tử hóa cho cả ba kênh. |
| 14–16 | <code>def hsv_pixels(rgb, mask=None):</code><br><code>&quot;&quot;&quot;Các pixel HSV (N x 3) trong mask; mask None hoặc rỗng -&gt; cả ảnh.&quot;&quot;&quot;</code><br><code>hsv = to_hsv(rgb)</code> | Chuẩn bị danh sách pixel cần đếm sau khi đổi hệ màu của toàn ảnh. |
| 18 | <code>return hsv[mask] if (mask is not None and mask.any()) else hsv.reshape(-1, 3)</code> | Mask hợp lệ chọn riêng pixel True thành ma trận N×3. Nếu không có mask hoặc mask rỗng, ghép toàn bộ pixel thành một danh sách ba kênh. |
| 21–22 | <code>def hsv_hist(rgb, mask=None, bins=HSV_BINS):</code><br><code>&quot;&quot;&quot;Histogram 3D (H, S, V), mỗi kênh ``bins`` khoảng đều, chuẩn hoá tổng = 1 -&gt; bins³ chiều.&quot;&quot;&quot;</code> | Hàm tính đặc trưng nhận RGB, mask tùy chọn và số khoảng cho từng trục. Giá trị bins mặc định của hàm là hằng HSV_BINS khi định nghĩa. |
| 24 | <code>q = (hsv_pixels(rgb, mask).astype(np.int64) * bins) &gt;&gt; 8</code> | Nhân giá trị kênh với bins rồi dịch phải 8 bit, tương đương lấy phần nguyên khi chia 256. Ép int64 trước khi nhân để tránh tràn uint8. |
| 26 | <code>joint = np.bincount((q[:, 0] * bins + q[:, 1]) * bins + q[:, 2], minlength=bins ** 3).astype(np.float64)</code> | Chuyển bộ chỉ số (h,s,v) sang một ô phẳng bằng ((h×bins)+s)×bins+v. bincount đếm từng ô và minlength giữ đủ bins³ chiều kể cả ô trống. |
| 28 | <code>return (joint / max(joint.sum(), 1.0)).astype(np.float32)</code> | Chia cho tổng số pixel đã đếm để ảnh có vùng quả lớn nhỏ khác nhau vẫn so được tỷ lệ. Chặn mẫu số bằng 1 rồi lưu vector float32. |

<a id="cell-17"></a>

### Cell 17 · Trích đặc trưng cùng thứ tự ảnh

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>BLOCKS = [&quot;hsv_hist&quot;]</code> | Danh sách chỉ có khối histogram HSV trong phiên bản này. |
| 3 | <code>KEYS = [(block, use_mask) for block in BLOCKS for use_mask in USE_MASK]</code> | Tạo một khóa cho từng cặp (tên khối, có mask). Nhờ khóa, FEATS phân biệt hai chế độ dùng chung ảnh. |
| 6–7 | <code>def block_vector(block, rgb, mask):</code><br><code>&quot;&quot;&quot;Vector của 1 khối cho 1 ảnh (mask None -&gt; cả ảnh).&quot;&quot;&quot;</code> | Hàm chuyển tên khối thành phép biến đổi cho một ảnh RGB. |
| 8–9 | <code>if block == &quot;hsv_hist&quot;:</code><br><code>return hsv_hist(rgb, mask)</code> | Khối hsv_hist gọi bộ đếm HSV với mask được truyền. |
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
hsv_hist   use_mask=True: 1728 chiều
hsv_hist   use_mask=False: 1728 chiều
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
| 17 | <code>X = FEATS[&quot;hsv_hist&quot;, True]</code> | Chọn ma trận histogram chỉ đếm vùng mask để xem độ thưa. |
| 18 | <code>print(f&quot;Tỉ lệ ô histogram 3D luôn bằng 0 (mask): {(X.max(0) == 0).mean():.0%}&quot;)</code> | Với mỗi cột, xem giá trị lớn nhất có bằng 0 trong toàn bộ ảnh hay không. Lấy trung bình các cờ để biết tỷ lệ ô HSV chưa từng xuất hiện. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Đặc trưng xong trong 205s
  hsv_hist   use_mask=True: (6082, 1728)
  hsv_hist   use_mask=False: (6082, 1728)
Tỉ lệ ô histogram 3D luôn bằng 0 (mask): 15%
```

</details>

<a id="cell-19"></a>

### Cell 19 · Đọc hình minh họa

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4–6 | <code>def plot_color_features(image_path, mask_path, title=&quot;&quot;):</code><br><code>&quot;&quot;&quot;Ảnh gốc &#124; sau tách nền Otsu &#124; histogram 3D chiếu lên từng kênh H, S, V (liền: mask, chấm: cả ảnh).&quot;&quot;&quot;</code><br><code>rgb, mask = read_small(image_path, mask_path)</code> | Hàm minh họa một ảnh và mask chung ở cùng kích thước dùng cho SVM. |
| 7–9 | <code>fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))</code><br><code>ax[0].imshow(rgb)</code><br><code>ax[0].set_title(title, fontsize=9)</code> | Tạo ba khung ngang. Khung đầu hiện RGB và tiêu đề nguồn, nhãn của ảnh. |
| 10–11 | <code>ax[1].imshow(np.where(mask[..., None], rgb, 0))</code><br><code>ax[1].set_title(&quot;Sau tách nền (Otsu)&quot;, fontsize=9)</code> | Nhân rộng mask thành trục kênh, tô nền bằng 0 để nhìn bằng mắt vùng đã chọn. Tô đen ở hình minh họa không thêm pixel nền vào histogram có mask. |
| 12–13 | <code>for a in ax[:2]:</code><br><code>a.axis(&quot;off&quot;)</code> | Ẩn trục của hai khung ảnh để tập trung vào ROI. |
| 15 | <code>colors = {&quot;H&quot;: &quot;tab:purple&quot;, &quot;S&quot;: &quot;tab:orange&quot;, &quot;V&quot;: &quot;tab:gray&quot;}</code> | Chọn màu vẽ riêng cho kênh H, S và V, không đổi dữ liệu. |
| 16–17 | <code>for m, ls in [(mask, &quot;-&quot;), (None, &quot;:&quot;)]:</code><br><code>joint = hsv_hist(rgb, m).reshape(HSV_BINS, HSV_BINS, HSV_BINS)</code> | Tính histogram hai lần theo hai chế độ, rồi phục hồi hình khối 12×12×12 để chiếu về từng kênh. |
| 18–20 | <code>for c, name in enumerate(HSV_CHANNELS):</code><br><code>marginal = joint.sum(axis=tuple(a for a in range(3) if a != c))</code><br><code>ax[2].plot(marginal, color=colors[name], ls=ls, label=name if ls == &quot;-&quot; else None)</code> | Chọn lần lượt một kênh và cộng dồn hai trục còn lại. Vẽ phân phối biên bằng nét liền cho mask và nét chấm cho cả ảnh, tránh lặp nhãn chú giải. |
| 21–23 | <code>ax[2].set_title(f&quot;Histogram 3D {HSV_BINS}³ chiếu lên từng kênh&quot;, fontsize=9)</code><br><code>ax[2].set_xlabel(&quot;Bin&quot;)</code><br><code>ax[2].legend(fontsize=8)</code> | Đặt tên histogram, trục bin và chú giải. Kích thước chữ chỉ liên quan hiển thị. |
| 24–25 | <code>fig.tight_layout()</code><br><code>return fig</code> | Căn bố cục rồi trả figure cho notebook. |
| 28–31 | <code>for label in CLASS_NAMES:</code><br><code>row = df[df.label == label].sample(1, random_state=SEED).iloc[0]</code><br><code>plot_color_features(row.image_path, row.mask_path, title=f&quot;{row.dataset} &#124; {label}&quot;)</code><br><code>plt.show()</code> | Lấy đúng một ảnh có seed cố định từ mỗi lớp, ghi nguồn và tên lớp trong tiêu đề, rồi hiển thị. Đây là ví dụ xem tay. |

<a id="cell-21"></a>

### Cell 21 · Ma trận đưa vào fit

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4–6 | <code>def build_matrix(use_mask):</code><br><code>&quot;&quot;&quot;Ma trận đặc trưng (số ảnh x số chiều) của 1 cấu hình.&quot;&quot;&quot;</code><br><code>return FEATS[&quot;hsv_hist&quot;, use_mask]</code> | Chọn đúng ma trận HSV theo chế độ mask. Mỗi hàng là một ảnh, mỗi cột là một ô histogram. |

<a id="cell-22"></a>

### Cell 22 · Tiến độ và chọn C bên trong train

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 5–7 | <code>@contextlib.contextmanager</code><br><code>def tqdm_joblib(bar):</code><br><code>&quot;&quot;&quot;Trong khối `with`, mỗi lần joblib (GridSearchCV dùng bên trong) xong 1 việc thì cộng thanh tiến trình `bar`.&quot;&quot;&quot;</code> | Biến hàm bao quanh yield thành context manager để chạy thanh tiến độ trong câu lệnh with. |
| 9–12 | <code>class Callback(joblib.parallel.BatchCompletionCallBack):</code><br><code>def __call__(self, *args, **kwargs):</code><br><code>bar.update(self.batch_size)</code><br><code>return super().__call__(*args, **kwargs)</code> | Tạo callback kế thừa joblib. Mỗi lô hoàn thành tăng thanh theo số tác vụ trong lô rồi gọi callback gốc để joblib vẫn xử lý kết quả. |
| 14–15 | <code>original = joblib.parallel.BatchCompletionCallBack</code><br><code>joblib.parallel.BatchCompletionCallBack = Callback</code> | Lưu lớp callback cũ rồi thay tạm bằng lớp biết cập nhật thanh. |
| 16–20 | <code>try:</code><br><code>yield bar</code><br><code>finally:</code><br><code>joblib.parallel.BatchCompletionCallBack = original</code><br><code>bar.close()</code> | Cho phép khối fit chạy tại yield. Phần finally phục hồi lớp gốc và đóng thanh cả khi fit báo lỗi. |
| 23–24 | <code>def fit_svm(X, y, folds, desc=&quot;&quot;):</code><br><code>&quot;&quot;&quot;GridSearchCV chọn C (PARAM_GRID) trên các fold cho trước, chấm theo macro-F1.&quot;&quot;&quot;</code> | Hàm nhận X, y và fold đã định sẵn cho ảnh train. desc chỉ là nhãn tiến độ. |
| 26–27 | <code>model = Pipeline([</code><br><code>(&quot;scaler&quot;, StandardScaler()),</code> | Khởi tạo pipeline với StandardScaler. Mỗi fold học trung bình và độ lệch riêng từ phần train của fold rồi áp cho phần giữ lại. |
| 32–34 | <code>(&quot;svm&quot;, LinearSVC(loss=&quot;squared_hinge&quot;, dual=&quot;auto&quot;, class_weight=&quot;balanced&quot;, max_iter=int(MAX_ITER),</code><br><code>random_state=SEED)),</code><br><code>])</code> | LinearSVC phạt bình phương phần vi phạm biên, tự chọn dạng bài toán, tăng trọng số lớp ít ảnh và dùng trần vòng lặp của nhóm. Seed truyền vào bộ giải khi có ngẫu nhiên. |
| 35 | <code>grid = {f&quot;svm__{name}&quot;: values for name, values in PARAM_GRID.items()}</code> | Tiền tố svm__ chỉ cho pipeline rằng tham số C thuộc bước mang tên svm. |
| 37 | <code>search = GridSearchCV(model, grid, scoring=&quot;f1_macro&quot;, cv=PredefinedSplit(folds), n_jobs=N_JOBS)</code> | Chấm từng cấu hình bằng F1 macro trên fold lấy từ manifest. n_jobs chi phối số tác vụ đồng thời. |
| 38 | <code>n_fits = len(ParameterGrid(grid)) * search.cv.get_n_splits()</code> | Bốn ứng viên nhân năm fold thành 20 lượt fit để chấm CV. Lượt refit trên toàn train được thực hiện thêm. |
| 39–41 | <code>with tqdm_joblib(tqdm(total=n_fits, desc=desc, leave=False)):</code><br><code>search.fit(X, y)</code><br><code>return search</code> | Thanh tạm có tổng bằng số lượt CV. Fit trên X,y nhận vào và trả đối tượng search chứa điểm từng C cùng pipeline đã refit. |

<a id="cell-23"></a>

### Cell 23 · Bốn lượt fit, đo tốc độ và tạo results.csv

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
| 14 | <code>X = build_matrix(use_mask)</code> | Lấy X toàn bộ ảnh theo chế độ đầu vào của lượt chạy. |
| 15 | <code>config = f&quot;linear_{&#x27;mask&#x27; if use_mask else &#x27;nomask&#x27;}&quot;</code> | Mã hóa tên cấu hình theo có/không mask. Tên được dùng lại khi ghép bảng. |
| 18–20 | <code>t0 = time.perf_counter()</code><br><code>search = fit_svm(X[train], y[train], folds, desc=f&quot;{scheme} {config}&quot;)</code><br><code>fit_seconds = time.perf_counter() - t0</code> | Bấm giờ trước và sau tìm C. Chỉ hàng train của X và y được truyền cho search. |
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
mixed    linear_mask        CV 0.788 | val 0.827 | test 0.774 | C = 0.01 | iter 535 | fit 1845s (refit 120.9s) | đoán 0.77 ms/ảnh
mixed    linear_nomask      CV 0.845 | val 0.848 | test 0.835 | C = 0.01 | iter 787 | fit 2436s (refit 174.3s) | đoán 0.77 ms/ảnh
external linear_mask        CV 0.779 | val 0.768 | test 0.786 | external 0.496 | C = 0.001 | iter 34 | fit 1365s (refit 15.0s) | đoán 0.77 ms/ảnh
external linear_nomask      CV 0.839 | val 0.821 | test 0.841 | external 0.314 | C = 0.01 | iter 716 | fit 2029s (refit 137.1s) | đoán 0.76 ms/ảnh
Đã lưu /kaggle/working/svm_color/results.csv | tổng 127.9 phút
run     external linear_mask  external linear_nomask  mixed linear_mask  \
C
0.0001                  4.78                    5.03               5.59
0.0010                 14.96                   16.88              18.34
0.0100                 87.04                  133.88             115.39
0.1000                675.85                  952.13             872.37
run     mixed linear_nomask
C
0.0001                 6.01
0.0010                22.11
0.0100               158.20
0.1000              1141.16
```

</details>

<a id="cell-25"></a>

### Cell 25 · Hai bảng điểm

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2–3 | <code>print(&quot;Test cùng miền (mixed)&quot;)</code><br><code>display(summary_table(results, split=&quot;test&quot;, scheme=&quot;mixed&quot;))</code> | In tiêu đề và bảng chỉ cho test của mixed. Ở đây có cả hai chế độ mask. |
| 4–5 | <code>print(&quot;Kiểm định ngoài (external, BananaImageBD)&quot;)</code><br><code>display(summary_table(results, split=&quot;external&quot;, scheme=&quot;external&quot;))</code> | In tiêu đề và bảng cho 813 ảnh của split external trong scheme external. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Test cùng miền (mixed)
       model         config       accuracy precision_macro   recall_macro  \
0  svm_color  linear_nomask  0.848 ± 0.012   0.837 ± 0.013  0.836 ± 0.012
1  svm_color    linear_mask  0.794 ± 0.014   0.781 ± 0.015  0.773 ± 0.015
        f1_macro
0  0.835 ± 0.013
1  0.774 ± 0.015
Kiểm định ngoài (external, BananaImageBD)
       model         config       accuracy precision_macro   recall_macro  \
0  svm_color    linear_mask  0.517 ± 0.018   0.509 ± 0.018  0.515 ± 0.016
1  svm_color  linear_nomask  0.327 ± 0.016   0.354 ± 0.021  0.325 ± 0.016
        f1_macro
0  0.496 ± 0.016
1  0.314 ± 0.016
```

</details>

<a id="cell-26"></a>

### Cell 26 · So sánh mask

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 4–6 | <code>def mask_table(results, split, scheme):</code><br><code>&quot;&quot;&quot;macro-F1 có mask (True) / không mask (False).&quot;&quot;&quot;</code><br><code>r = results[(results.split == split) &amp; (results.scheme == scheme)]</code> | Hàm nhận bảng, tên tập và giao thức rồi lọc đúng tập cần so. |
| 7 | <code>return r.pivot_table(index=&quot;kernel&quot;, columns=&quot;use_mask&quot;, values=&quot;f1_macro&quot;).round(3)</code> | Pivot giá trị macro-F1 theo kernel và cờ use_mask, làm tròn ba chữ số. Mỗi ô ứng với một cấu hình trong notebook SVM này. |
| 11–12 | <code>print(&quot;Test (mixed)&quot;)</code><br><code>display(mask_table(results, split=&quot;test&quot;, scheme=&quot;mixed&quot;))</code> | Hiện hai chế độ đầu vào trên bộ test mixed. |
| 13–14 | <code>print(&quot;External (BananaImageBD)&quot;)</code><br><code>display(mask_table(results, split=&quot;external&quot;, scheme=&quot;external&quot;))</code> | Hiện cùng hai chế độ trên BananaImageBD. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Test (mixed)
use_mask  False  True
kernel
linear    0.835  0.774
External (BananaImageBD)
use_mask  False  True
kernel
linear    0.314  0.496
```

</details>

<a id="cell-28"></a>

### Cell 28 · Chọn cấu hình và vẽ ma trận

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>val = results.query(&quot;scheme == &#x27;mixed&#x27; and split == &#x27;val&#x27;&quot;)</code> | Chỉ giữ validation mixed để chọn chế độ, tránh chọn sau khi nhìn điểm test. |
| 3–4 | <code>BEST = val.sort_values(&quot;f1_macro&quot;, ascending=False).config.iloc[0]</code><br><code>print(&quot;Cấu hình tốt nhất theo val:&quot;, BEST)</code> | Lấy tên cấu hình có macro-F1 val cao nhất và in tên đã chọn. |
| 7 | <code>best_test = results.query(&quot;config == @BEST and scheme == &#x27;mixed&#x27; and split == &#x27;test&#x27;&quot;).iloc[0]</code> | Đọc bản ghi cấu hình đó trên test mixed. Ký hiệu @BEST trong query lấy giá trị biến Python. |
| 8–9 | <code>best_ext = results.query(&quot;config == @BEST and scheme == &#x27;external&#x27; and split == &#x27;external&#x27;&quot;)</code><br><code>best_ext = best_ext.iloc[0] if len(best_ext) else None</code> | Lấy dòng ở split external của lượt huấn luyện external, hoặc lưu None khi không có kết quả. Hai giao thức đã fit độc lập. |
| 11 | <code>fig, ax = plt.subplots(1, 2, figsize=(10, 4))</code> | Tạo hai trục để đặt hình nội bộ và ngoài cạnh nhau. |
| 12 | <code>plot_confusion(best_test.cm, f&quot;Test (mixed): F1 {best_test.f1_macro:.3f}&quot;, ax=ax[0])</code> | Vẽ ma trận và ghi macro-F1 test mixed ba số lẻ lên trục đầu. |
| 13–14 | <code>if best_ext is not None:</code><br><code>plot_confusion(best_ext.cm, f&quot;External (BananaImageBD): F1 {best_ext.f1_macro:.3f}&quot;, ax=ax[1])</code> | Khi có dòng external, vẽ ma trận tương ứng lên trục thứ hai. |
| 15–17 | <code>plt.tight_layout()</code><br><code>fig.savefig(f&quot;{OUTPUT_DIR}/confusion_best.png&quot;, dpi=120)</code><br><code>plt.show()</code> | Căn khoảng trắng, lưu PNG ở 120 dpi rồi hiển thị figure. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
Cấu hình tốt nhất theo val: linear_nomask
```

</details>

<a id="cell-29"></a>

### Cell 29 · F1 theo lớp

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>table = {&quot;F1 test&quot;: [best_test[f&quot;f1_{c}&quot;] for c in CLASS_NAMES]}</code> | Tạo danh sách bốn F1 của test mixed theo thứ tự CLASS_NAMES. |
| 3–4 | <code>if best_ext is not None:</code><br><code>table[&quot;F1 external&quot;] = [best_ext[f&quot;f1_{c}&quot;] for c in CLASS_NAMES]</code> | Nếu có số ngoài, bổ sung cột tương ứng bằng đúng thứ tự nhãn. |
| 5 | <code>pd.DataFrame(table, index=CLASS_NAMES).round(3)</code> | Gắn tên lớp vào chỉ mục hàng và làm tròn ba số lẻ để trình bày. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
           F1 test  F1 external
Unripe       0.933        0.356
Half_Ripe    0.729        0.401
Ripe         0.778        0.169
Overripe     0.899        0.330
```

</details>

<a id="cell-30"></a>

### Cell 30 · Cặp lớp nhầm phổ biến

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>top_confusions(best_test.cm)</code> | Dùng hàm top_confusions trên ma trận test mixed của cấu hình thắng. Mặc định hiện năm hướng nhầm nhiều ảnh nhất. |

<details><summary>Số liệu đã lưu trong output của cell</summary>

```text
        that       doan  so_anh  ti_le_trong_lop
0  Half_Ripe       Ripe      36            0.179
1  Half_Ripe     Unripe      22            0.109
2       Ripe  Half_Ripe      19            0.097
3     Unripe  Half_Ripe      16            0.052
4       Ripe   Overripe      16            0.082
```

</details>

<a id="cell-32"></a>

### Cell 32 · Truy ngược từ một cặp nhầm đến ảnh

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>TRUE, PRED = &quot;Half_Ripe&quot;, &quot;Ripe&quot;</code> | Chọn ảnh thật ương và bị đoán chín. Đây là tham số để xem ví dụ. |
| 3 | <code>pred = PREDS[BEST, &quot;mixed&quot;]</code> | Khôi phục dự đoán của BEST trên tất cả hàng manifest của giao thức mixed. |
| 4 | <code>wrong = df[(df.split_mixed == &quot;test&quot;) &amp; (df.label == TRUE) &amp; (pred == CLASS_NAMES.index(PRED))].head(8)</code> | Lọc đồng thời split test, nhãn thật và chỉ số của lớp dự đoán. Lấy tối đa tám hàng đầu nên hình ví dụ phụ thuộc thứ tự manifest. |
| 6–7 | <code>if len(wrong):</code><br><code>fig, axes = plt.subplots(1, len(wrong), figsize=(2.2 * len(wrong), 2.6), squeeze=False)</code> | Khi có ảnh, cấp một cột cho mỗi ví dụ. squeeze=False giữ mảng trục hai chiều ngay cả khi chỉ có một ảnh sai. |
| 8–11 | <code>for ax, row in zip(axes[0], wrong.itertuples()):</code><br><code>ax.imshow(read_rgb(row.image_path))</code><br><code>ax.set_title(row.dataset, fontsize=8)</code><br><code>ax.axis(&quot;off&quot;)</code> | Ghép trục với bản ghi ảnh, đọc và hiển thị ảnh RGB, ghi dataset và ẩn tọa độ. |
| 12–13 | <code>fig.suptitle(f&quot;Thật: {TRUE} -&gt; Đoán: {PRED}&quot;)</code><br><code>plt.show()</code> | Đặt tiêu đề mô tả đúng hướng thật → đoán và hiện các ảnh. |
| 14–15 | <code>else:</code><br><code>print(f&quot;Không có ảnh test nào bị nhầm {TRUE} -&gt; {PRED}&quot;)</code> | Nếu không có ảnh thỏa bộ lọc, báo rõ cặp đã tìm thay vì tạo figure rỗng. |

<a id="cell-34"></a>

### Cell 34 · Refit và xuất pipeline cho demo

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
| 30–33 | <code>features = [</code><br><code>{&quot;block&quot;: &quot;hsv_hist&quot;, &quot;dim&quot;: HSV_BINS ** 3, &quot;bins&quot;: HSV_BINS, &quot;color&quot;: &quot;cv2.COLOR_RGB2HSV_FULL&quot;,</code><br><code>&quot;note&quot;: &quot;histogram 3D (h, s, v) chuẩn hoá tổng = 1; use_mask -&gt; chỉ đếm pixel trong mask&quot;},</code><br><code>]</code> | Ghi mô tả đặc trưng màu gồm số chiều, số bin, quy ước HSV_FULL và cách lọc pixel để demo tái tạo cùng đầu vào. |
| 34–35 | <code>versions = {&quot;python&quot;: platform.python_version(), &quot;scikit-learn&quot;: sklearn.__version__,</code><br><code>&quot;numpy&quot;: np.__version__, &quot;opencv&quot;: cv2.__version__}</code> | Thu phiên bản Python, scikit-learn, NumPy và OpenCV của chính lần xuất kết quả. |
| 38 | <code>name = f&quot;{MODEL}_{BEST}_mixed&quot;</code> | Tạo tên file kết hợp họ mô hình, cấu hình thắng và cách chia mixed. |
| 39 | <code>joblib.dump(demo_model, f&quot;{OUTPUT_DIR}/{name}.joblib&quot;)</code> | Lưu bộ chuẩn hóa và SVM đã học vào một file joblib. Bước đọc ảnh/trích đặc trưng vẫn nằm ngoài pipeline này. |
| 41–43 | <code>config = {</code><br><code>&quot;model&quot;: MODEL, &quot;config&quot;: BEST, &quot;scheme&quot;: &quot;mixed&quot;, &quot;C&quot;: best_C,</code><br><code>&quot;model_file&quot;: f&quot;{name}.joblib&quot;,</code> | Bắt đầu từ điển metadata và gắn mô hình, cấu hình, scheme, C, tên file trọng số để có thể ghép đúng cặp file. |
| 44 | <code>&quot;class_names&quot;: CLASS_NAMES,</code> | Ghi danh sách nhãn để demo ánh xạ chỉ số dự đoán 0–3 về độ chín. |
| 45–50 | <code>&quot;input&quot;: {</code><br><code>&quot;image&quot;: &quot;ảnh 224 x 224 (pad vuông -&gt; resize) + mask Otsu kênh S, như notebook preprocessing&quot;,</code><br><code>&quot;svm_size&quot;: SVM_SIZE,</code><br><code>&quot;resize_image&quot;: &quot;cv2.INTER_AREA&quot;, &quot;resize_mask&quot;: &quot;cv2.INTER_NEAREST&quot;,</code><br><code>&quot;use_mask&quot;: best_mask,</code><br><code>},</code> | Mô tả quá trình tạo đầu vào gồm ảnh pad/resize, cạnh 128, phép nội suy riêng cho ảnh và mask, cùng cờ có cần dùng mask. |
| 51–52 | <code>&quot;features&quot;: features,</code><br><code>&quot;n_features&quot;: int(X_all.shape[1]),</code> | Ghi thứ tự các khối đặc trưng và tổng số cột đầu vào pipeline. |
| 53 | <code>&quot;f1_macro&quot;: {r.split: round(float(r.f1_macro), 4) for r in best_rows.itertuples()},</code> | Lưu F1 macro val/test mixed, làm tròn bốn số lẻ theo tên split. |
| 54–55 | <code>&quot;versions&quot;: versions,</code><br><code>}</code> | Gắn môi trường tạo mô hình và đóng cấu trúc metadata. |
| 56–57 | <code>with open(f&quot;{OUTPUT_DIR}/{name}_config.json&quot;, &quot;w&quot;, encoding=&quot;utf-8&quot;) as f:</code><br><code>json.dump(config, f, ensure_ascii=False, indent=2)</code> | Ghi JSON UTF-8, giữ nguyên chữ Việt và thụt hai dấu cách để dễ kiểm tra bằng mắt. |
| 58–59 | <code>print(f&quot;Đã lưu {OUTPUT_DIR}/{name}.joblib và {name}_config.json&quot;)</code><br><code>print(json.dumps(config, ensure_ascii=False, indent=2))</code> | In vị trí hai file rồi hiển thị lại nội dung JSON đã chuẩn bị. |
