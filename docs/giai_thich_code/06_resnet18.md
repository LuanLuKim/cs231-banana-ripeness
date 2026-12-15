# ResNet-18 học bốn mức chín như thế nào?

[Mục lục toàn bộ tài liệu](README.md)

Một ảnh chuối đi qua mạng sẽ cho bốn điểm số. Khi học, mạng so bốn điểm này với nhãn thật để cập nhật trọng số. Khi đánh giá, mạng chọn lớp có điểm cao nhất. Khi vẽ Grad-CAM, notebook lần ngược từ chính điểm đó để tìm vùng ảnh đóng góp dương cho dự đoán. Có thể theo dõi cùng một ảnh qua cell 14 (tensor đầu vào), cell 19 (học hoặc dự đoán) và cell 29 (giải thích). [Notebook gốc](../../notebooks/resnet18/resnet18.ipynb) · [README của mô hình](../../notebooks/resnet18/README.md)

**Cách tra dòng.** Cell được đếm từ 1 theo vị trí trong tệp, kể cả Markdown. Số dòng bên trái là dòng vật lý trong cell, tính cả chú thích và dòng trống. Bảng chép phần mã trên từng dòng, lược khoảng thụt đầu dòng và chú thích cuối dòng để dễ đọc. Các dòng trống chỉ ngăn đoạn. Notebook có 32 cell, trong đó 19 cell code có tổng cộng 556 dòng vật lý. Các số liệu dưới đây lấy từ output đã lưu trong notebook.

| Điểm trên đường đi của ảnh | Hình dạng và ý nghĩa |
|---|---|
| Sau giải mã | `224 × 224 × 3`, RGB `uint8` từ 0 đến 255. Mask là `224 × 224` giá trị đúng/sai. |
| Sau transform và ghép batch | `(B, 3, 224, 224)`, số thực đã chuẩn hóa. Nhãn là tensor số nguyên 64 bit `(B,)` với giá trị 0–3. Batch cuối có thể ngắn hơn 64. |
| Qua thân ResNet-18 | Với ảnh 224, tích chập đầu cho `64 × 112 × 112`, max-pool cho `64 × 56 × 56`. Bốn nhóm residual lần lượt cho `64 × 56 × 56`, `128 × 28 × 28`, `256 × 14 × 14`, `512 × 7 × 7` trên mỗi ảnh. Trong một khối, nhánh tích chập học phần thay đổi rồi cộng với nhánh tắt mang đầu vào (có chiếu đổi kích thước khi cần). |
| Qua đầu phân loại | Global average pooling lấy trung bình trên 49 vị trí của từng kênh. Sau khi trải phẳng ta có 512 số/ảnh. Lớp tuyến tính cho `(B, 4)` **logit**, tức điểm số chưa chuyển thành xác suất. |
| Đích của Grad-CAM | Lấy gradient của một logit đối với đầu ra `layer4`, tạo bản đồ `7 × 7` rồi nội suy lên `224 × 224`. Chi tiết nhìn thấy ở ảnh phóng vẫn xuất phát từ 49 vị trí. |

Có thể đối chiếu lần lượt `conv1`, `maxpool`, các khối `BasicBlock`, `avgpool` và `fc` trong mã triển khai chính thức. [Mã ResNet của torchvision](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/resnet.html)

## Cell 1–4 · Điều kiện chạy và cấu hình

Cell 1 (Markdown) mô tả chuỗi tiền xử lý → huấn luyện → đánh giá → Grad-CAM, cách gắn output tiền xử lý trên Kaggle và yêu cầu truy cập trọng số khi cache chưa có. Cell 2 là tiêu đề mục tham số.

### Cell 3 · Giá trị mặc định của thí nghiệm

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1 | <code># Mọi tham số của notebook nằm ở cell này (biến viết hoa). Muốn đổi thì sửa ở đây, không sửa code bên dưới.</code> | Chú thích chỉ đến nơi cấu hình các lần train. Một số hằng chuyên biệt vẫn ở cell dùng chúng, ví dụ trung bình RGB ở cell 14 và số ảnh vẽ ở cell 30. |
| 2 | <code>DATA_DIR   = &quot;/kaggle/input/notebooks/kimlunl/cs231-r12-data-preprocessing/banana_preprocessed&quot;</code> | `DATA_DIR` trỏ tới `/kaggle/input/notebooks/kimlunl/cs231-r12-data-preprocessing/banana_preprocessed`. Đổi sang thư mục chứa `manifest.csv`, `images/` và `masks/` khi dữ liệu ở nơi khác. |
| 3 | <code>OUTPUT_DIR = &quot;/kaggle/working/resnet18&quot;</code> | `OUTPUT_DIR=/kaggle/working/resnet18` là nơi ghi CSV, PNG, trọng số. Khi chạy ở máy cá nhân, đặt đường dẫn ghi được. |
| 5 | <code>SCHEMES      = [&quot;mixed&quot;, &quot;external&quot;]</code> | Hai `SCHEMES` tương ứng hai cột phân tập có sẵn trong manifest. `mixed` chia ảnh từ nhiều nguồn vào train/val/test. `external` dành toàn bộ BananaImageBD để kiểm định ngoài, đồng thời vẫn có val và test nội bộ. |
| 6 | <code>USE_MASK     = [True, False]</code> | `USE_MASK=[True, False]` chạy hai điều kiện để đo ảnh hưởng của việc tô nền đen trước khi đưa ảnh vào mạng. Thứ tự này cũng là thứ tự chạy, có thể ảnh hưởng phép đo thời gian do cache. |
| 7 | <code>SEEDS        = [42, 43, 44]</code> | `SEEDS=[42,43,44]` cho ba lần học lại mỗi điều kiện. Tập ảnh do manifest ấn định, seed ở đây tác động đến quá trình học. |
| 8 | <code>EPOCHS       = 10</code> | `EPOCHS=10` cho mười lượt duyệt train, có mười lần chấm val. Số này cũng quyết định chiều dài lịch giảm learning rate. |
| 9 | <code>BATCH_SIZE   = 64</code> | `BATCH_SIZE=64` cho tối đa 64 ảnh mỗi lần tính một gradient, đồng thời là kích thước batch khi đánh giá. Tăng giá trị này tăng nhu cầu bộ nhớ và giảm số bước cập nhật trong một epoch. |
| 10 | <code>LR           = 1e-4</code> | `LR=1e-4` là learning rate ban đầu của AdamW. README giải thích dùng bước nhỏ khi tinh chỉnh toàn bộ mạng đã có trọng số tốt. |
| 11 | <code>WEIGHT_DECAY = 1e-4</code> | `WEIGHT_DECAY=1e-4` điều chỉnh mức co trọng số của AdamW mỗi lần cập nhật. Chú thích nêu mục đích hạn chế quá khớp. |
| 12 | <code>NUM_WORKERS  = 2</code> | `NUM_WORKERS=2` là hai tiến trình nạp dữ liệu trên mỗi loader. Chú thích liên hệ với máy Kaggle có bốn CPU. Giá trị 0 chuyển việc nạp về tiến trình chính. |
| 13 | <code>N_TIMING     = 200</code> | `N_TIMING=200` giới hạn số ảnh ở phép đo chuẩn bị dữ liệu và số lần lặp forward ở phép đo một ảnh. Hai đồng hồ đo hai công việc khác nhau. |

Hai chế độ × hai cách chia × ba seed tạo **12 mạng**, tổng cộng 120 epoch. README nêu ví dụ thử `EPOCHS=15`, `LR=3e-4` hoặc chỉ học một chế độ mask. Đây là gợi ý của repo. Output lưu tương ứng bộ giá trị ở bảng. Để chạy trọn phần kết quả hiện tại, cell 27 cần cả hai cách chia và cell 30 cần chế độ `False`. Repo không cung cấp phép quét siêu tham số chứng minh 10, 64 hoặc `1e-4` là tối ưu. [README](../../notebooks/resnet18/README.md)

### Cell 4 · Nhập thư viện và chọn thiết bị

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–3 | <code># Thư viện:</code><br><code>#   torch / torchvision: mạng ResNet18, huấn luyện trên GPU, biến đổi ảnh</code><br><code>#   cv2: đọc ảnh; sklearn.metrics: độ đo; matplotlib: vẽ hình</code> | Chú thích giới thiệu thư viện học sâu, đọc ảnh, tính độ đo và vẽ. |
| 4 | <code>import copy</code> | `copy` sao chép độc lập trọng số của epoch tốt nhất. |
| 5 | <code>import json</code> | `json` chuyển ma trận nhầm lẫn giữa danh sách số và chuỗi ghi CSV. |
| 6 | <code>import os</code> | `os` ghép đường dẫn và tạo thư mục. |
| 7 | <code>import time</code> | `time.perf_counter` đọc đồng hồ đo khoảng thời gian theo giây. |
| 9 | <code>import cv2</code> | `cv2` giải mã byte ảnh và đổi BGR thành RGB. |
| 10 | <code>import matplotlib.pyplot as plt</code> | `matplotlib.pyplot` là `plt`, dùng để tạo, bố trí và hiện hình. |
| 11 | <code>import numpy as np</code> | `numpy` là `np`, dùng cho mảng ảnh, lấy mẫu, đếm và thống kê. |
| 12 | <code>import pandas as pd</code> | `pandas` là `pd`, dùng cho manifest, bảng kết quả và CSV. |
| 13 | <code>import torch</code> | `torch` cung cấp tensor, autograd, trình tối ưu, CUDA và chức năng lưu trọng số. |
| 14 | <code>import torch.nn.functional as F</code> | `torch.nn.functional` là `F`, dùng ReLU và nội suy khi tạo Grad-CAM. |
| 15 | <code>from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support</code> | Nhập bốn hàm scikit-learn để chấm accuracy, ma trận nhầm lẫn, F1 và bộ precision/recall/F1 theo lớp. |
| 16 | <code>from torch import nn</code> | `nn` cung cấp các module có thể gọi được như lớp tuyến tính và hàm mất mát. |
| 17 | <code>from torch.utils.data import DataLoader, Dataset</code> | `Dataset` mô tả cách lấy từng mẫu. `DataLoader` lấy nhiều mẫu và ghép chúng thành batch. |
| 18 | <code>from torchvision import models, transforms</code> | `models` cung cấp ResNet cùng bộ trọng số, `transforms` cung cấp các phép biến đổi ảnh. |
| 21 | <code>DEVICE = &quot;cuda&quot; if torch.cuda.is_available() else &quot;cpu&quot;</code> | Chọn chuỗi `"cuda"` nếu PyTorch thấy CUDA, các trường hợp còn lại chọn `"cpu"`. |
| 22 | <code>print(&quot;Thiết bị:&quot;, DEVICE)</code> | In thiết bị thực sự được chọn. Output lưu là `cuda`. |
| 23 | <code>os.makedirs(OUTPUT_DIR, exist_ok=True)</code> | Tạo thư mục ở cell 3. `exist_ok=True` cho phép dùng lại thư mục đang có. |

## Cell 5–12 · Từ manifest đến mẫu đánh giá

Cell 5 là tiêu đề hàm dùng chung. Cell 6 (Markdown) giải thích đường dẫn tương đối giúp di chuyển toàn bộ bộ dữ liệu.

### Cell 7 · Đọc một ảnh, một mask và bảng manifest

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–5 | <code># Hàm đọc dữ liệu, dùng ở mọi mục phía sau:</code><br><code>#   CLASS_NAMES   tên 4 lớp; vị trí trong list = nhãn số (label_idx) trong manifest.csv</code><br><code>#   read_rgb      đọc 1 ảnh thành mảng RGB (cao x rộng x 3, uint8)</code><br><code>#   read_mask     đọc 1 mask thành mảng bool (True = pixel thuộc quả chuối)</code><br><code>#   load_manifest đọc manifest.csv thành DataFrame, 1 dòng = 1 ảnh</code> | Chú thích lần lượt giới thiệu hợp đồng của bộ đọc, thứ tự nhãn, mảng RGB, mask boolean và bảng một dòng/ảnh. |
| 7 | <code>CLASS_NAMES = [&quot;Unripe&quot;, &quot;Half_Ripe&quot;, &quot;Ripe&quot;, &quot;Overripe&quot;]</code> | `CLASS_NAMES` ánh xạ `0 → Unripe`, `1 → Half_Ripe`, `2 → Ripe`, `3 → Overripe`. Chỉ số này cũng chọn đúng cột logit, tên ở ma trận và trọng số lớp. |
| 10 | <code>def read_rgb(path):</code> | Định nghĩa `read_rgb(path)` cho một đường dẫn. |
| 11–12 | <code>&quot;&quot;&quot;Đọc ảnh thành RGB uint8 (đọc qua bytes để chạy được cả đường dẫn có dấu).&quot;&quot;&quot;</code><br><code># np.fromfile + cv2.imdecode thay cho cv2.imread: cv2.imread không mở được đường dẫn có dấu tiếng Việt trên Windows</code> | Docstring nêu kiểu kết quả. Chú thích giải thích lựa chọn đọc byte trước để xử lý đường dẫn có dấu trên Windows. |
| 13 | <code>bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)</code> | `np.fromfile(..., np.uint8)` đọc toàn bộ byte. `cv2.imdecode(..., IMREAD_COLOR)` giải mã thành ba kênh BGR. |
| 14–15 | <code>if bgr is None:</code><br><code>raise ValueError(f&quot;Không đọc được ảnh {path}&quot;)</code> | Nếu giải mã trả `None`, báo `ValueError` kèm đường dẫn để truy ảnh hỏng. |
| 16 | <code>return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)</code> | Đảo thứ tự kênh từ BGR sang RGB rồi trả mảng. Thứ tự đúng quan trọng vì màu là tín hiệu và mỗi kênh sẽ chuẩn hóa bằng số riêng. |
| 19–20 | <code>def read_mask(path):</code><br><code>&quot;&quot;&quot;Mask đã lưu -&gt; mảng bool (True = chuối).&quot;&quot;&quot;</code> | Khai báo `read_mask(path)` và ghi rõ `True` đánh dấu vùng được xem là quả. |
| 21–22 | <code># mask lưu dạng PNG xám: 255 = chuối, 0 = nền; &gt; 127 để chắc chắn đúng cả khi ảnh bị nén lệch vài mức</code><br><code>return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) &gt; 127</code> | Mask đã lưu dùng trắng cho quả và đen cho nền. Đọc byte, giải mã ở thang xám, trả `True` cho pixel > 127. Ngưỡng này đọc lại mask nhị phân đã có, còn ngưỡng Otsu được chọn ở notebook tiền xử lý. |
| 25–26 | <code>def load_manifest(data_dir):</code><br><code>&quot;&quot;&quot;Đọc manifest.csv, đổi đường dẫn ảnh / mask thành đường dẫn đầy đủ theo ``data_dir``.&quot;&quot;&quot;</code> | Khai báo `load_manifest(data_dir)` và mô tả đổi đường dẫn. |
| 27 | <code>df = pd.read_csv(os.path.join(data_dir, &quot;manifest.csv&quot;))</code> | Ghép thư mục với tên `manifest.csv` rồi đọc thành DataFrame. |
| 28–29 | <code># manifest lưu đường dẫn tương đối (images/..., masks/...) để chuyển cả thư mục sang máy khác vẫn dùng được</code><br><code>df[&quot;image_path&quot;] = [os.path.join(data_dir, p) for p in df.image_path]</code> | Vì CSV lưu đường dẫn tương đối, ghép từng `image_path` với thư mục gốc và thay cả cột. |
| 30 | <code>df[&quot;mask_path&quot;] = [os.path.join(data_dir, p) for p in df.mask_path]</code> | Làm tương tự cho cột `mask_path`. |
| 31 | <code>return df</code> | Trả DataFrame đã ghép đường dẫn cho các cell phía sau. |

### Cell 9 · Chấm điểm giống ba mô hình SVM

Cell 8 (Markdown) định nghĩa một dòng `results.csv` theo mô hình, cấu hình, cách chia và tập đánh giá. **Toàn bộ cell 9 dòng 1–109 trùng nguyên văn với cell 9 dòng 1–109 của SVM-HSV**, nên mỗi dòng có cùng số và cùng lời giải ở chương đó. Các khoảng dưới đây giúp tra cứu khi theo vòng huấn luyện. [Giải thích từng dòng hàm độ đo, cell 9](03_svm_hsv.md#cell-9)

| Dòng | Ý nghĩa trong thí nghiệm ResNet-18 |
|---|---|
| 1–7, 9–10 | Danh mục các hàm, bốn độ đo tổng hợp, và bốn mã lớp cố định cho ma trận. |
| 13–19 | Accuracy bằng số dự đoán đúng chia số ảnh. Precision lớp lấy số đúng chia số được dự đoán thuộc lớp đó. Recall lấy số đúng chia số thật của lớp đó. F1 lớp là trung bình điều hòa của precision và recall. Macro lấy trung bình đều trên các lớp có nhãn thật trong tập này. |
| 22–35 | Bootstrap lấy lại `n` **cặp thật–đoán cùng chỉ số** có hoàn lại, mặc định 1.000 lượt và seed 42. Mã hóa ba chỉ số lượt–thật–đoán để đếm một lần thành 1.000 ma trận 4 × 4. |
| 37–51 | Từ tổng hàng, tổng cột và đường chéo, tính độ đo mỗi lượt, loại lớp vắng nhãn thật khỏi macro ở lượt ấy. `ddof=1` cho độ lệch chuẩn mẫu giữa 1.000 lượt. Điều này mô tả biến động do lấy lại ảnh từ chính tập đang chấm với mô hình cố định. |
| 54–62 | Gộp số ảnh, điểm gốc, độ lệch chuẩn bootstrap, bốn F1 riêng và ma trận JSON. Cell 20 truyền seed của lần train vào phép bootstrap. |
| 65–72 | Lọc đúng `split`, `scheme`, xếp giảm dần theo macro-F1, hiển thị điểm gốc ± std bootstrap đến ba số lẻ. |
| 75–77, 80–98 | Chuyển JSON/danh sách sang mảng, chia từng hàng cho số ảnh thật của lớp và vẽ cả tỉ lệ lẫn số đếm. Đường chéo sau chuẩn hóa là recall từng lớp. |
| 101–109 | Liệt kê các ô sai có ảnh, gắn lớp thật, lớp dự đoán, số ảnh và tỉ lệ trong lớp thật. Trả tối đa năm cặp có số ảnh sai nhiều nhất. |

Cell 10 (Markdown) giải thích `label_idx`, `split_mixed`, `split_external` và các cột fold của manifest. Vòng huấn luyện ResNet chỉ đọc cột split. Cross-validation theo fold được dùng ở các SVM.

### Cell 11 · Đếm ảnh trên cách chia mixed

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Đọc manifest (1 dòng = 1 ảnh); bảng: số ảnh mỗi lớp trong train / val / test của cách chia mixed</code><br><code>df = load_manifest(DATA_DIR)</code> | Chú thích mô tả bảng. `load_manifest(DATA_DIR)` tạo biến toàn cục `df`, nguồn nhãn và đường dẫn cho Dataset. |
| 3 | <code>print(len(df), &quot;ảnh&quot;)</code> | In số bản ghi. Lần chạy lưu có 6.082 ảnh. |
| 4 | <code>pd.crosstab(df.split_mixed, df.label)[CLASS_NAMES]</code> | Bảng chéo đếm `split_mixed × label`, rồi lấy cột theo thứ tự `CLASS_NAMES`. Train có 4.299 ảnh (1.430, 1.037, 922, 910), val có 894 (300, 210, 192, 192), test có 889 (309, 201, 195, 184). |

### Cell 12 · Kiểm tra miền kiểm định ngoài

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Cách chia external: BananaImageBD chỉ nằm ở tập external (mô hình không thấy khi train);</code><br><code># bảng: số ảnh mỗi dataset trong từng tập</code> | Chú thích nêu điều cần kiểm tra bằng bảng đếm theo dataset. |
| 3 | <code>pd.crosstab(df.split_external, df.dataset)</code> | Bảng chéo `split_external × dataset` xác nhận cả 813 ảnh BananaImageBD nằm ở external. Hai nguồn BananaID và BananaRipeness_GitHub lần lượt có 1.435 + 2.297 ảnh train, 276 + 506 val và 248 + 507 test. Vì vậy test nội bộ của cách chia này (755 ảnh) khác test mixed (889 ảnh). |

## Cell 13–17 · Chuẩn bị từng batch và đo thời gian đọc

Cell 13 (Markdown) giải thích giả thiết của tăng cường dữ liệu. Lật ảnh và cắt nhẹ thay đổi tư thế hoặc khung hình trong khi nhãn độ chín thường được giữ. README chủ động bỏ `ColorJitter` vì thay đổi màu vỏ có thể làm sai tín hiệu độ chín. Khi việc tách quả thất bại, bước tiền xử lý lưu mask phủ toàn ảnh. Do đó chế độ có mask vẫn có thể thấy nền trên những ảnh này.

### Cell 14 · Dataset, transform và DataLoader

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–7 | <code># Chuẩn bị dữ liệu cho PyTorch:</code><br><code>#   train_tf / eval_tf  biến đổi ảnh khi train (có tăng cường ngẫu nhiên) và khi đánh giá (không ngẫu nhiên)</code><br><code>#   mask_tag            True / False -&gt; &quot;mask&quot; / &quot;nomask&quot; (dùng trong tên cấu hình và tên file)</code><br><code>#   apply_mask          tô đen nền ngoài mask</code><br><code>#   BananaDataset       đọc 1 ảnh theo manifest (có / không tô nền) -&gt; (tensor, nhãn)</code><br><code>#   make_loader         DataLoader chia ảnh thành từng batch</code><br><code># mean / std từng kênh RGB của ImageNet: mạng đã học trên ảnh chuẩn hoá theo đúng các số này</code> | Các chú thích giới thiệu lần lượt mục chuẩn bị dữ liệu, hai chuỗi biến đổi, cách đặt tên mask, phép tô nền, Dataset, loader và lý do dùng thống kê ImageNet. |
| 8 | <code>IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]</code> | Đặt mean RGB = (0.485, 0.456, 0.406) và std = (0.229, 0.224, 0.225) theo quy ước của trọng số ImageNet-1K V1. Các số này áp dụng sau khi đưa pixel về [0,1]. |
| 10 | <code>train_tf = transforms.Compose([</code> | `Compose([` bắt đầu ghép các phép cho train theo thứ tự liệt kê. |
| 11 | <code>transforms.ToPILImage(),</code> | `ToPILImage` chuyển mảng NumPy RGB thành ảnh PIL để cắt và lật. |
| 12 | <code>transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),</code> | `RandomResizedCrop(224, scale=(0.8,1.0))` chọn vùng cắt theo tỉ lệ **diện tích** rồi phóng về 224 × 224. Mặc định thư viện cho phép diện tích từ 0.08 đến 1.0. Notebook thu hẹp thành 0.8–1.0. Tỉ lệ cạnh mặc định từ 3/4 đến 4/3, nội suy song tuyến tính. Mức cắt nhẹ phù hợp mục tiêu giữ quả trong ảnh, nhưng repo không báo thí nghiệm chọn cặp 0.8 và 1.0. |
| 13 | <code>transforms.RandomHorizontalFlip(),</code> | Lật ngang với xác suất mặc định 0,5 cho mỗi lần lấy mẫu. |
| 14 | <code>transforms.RandomVerticalFlip(),</code> | Lật dọc với xác suất mặc định 0,5, quyết định riêng với lật ngang. |
| 15 | <code>transforms.ToTensor(),</code> | `ToTensor` đổi HWC 8 bit thành CHW số thực và chia 255. |
| 16–17 | <code>transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),</code><br><code>])</code> | Trừ mean và chia std **theo từng kênh**, rồi đóng danh sách và `Compose`. Ví dụ pixel đen có kênh R sau chuẩn hóa bằng `(0−0.485)/0.229 ≈ −2.12`. |
| 18–19 | <code># khi đánh giá: không tăng cường, để kết quả cố định</code><br><code>eval_tf = transforms.Compose([</code> | Chú thích xác định đánh giá cố định. Tạo `eval_tf` để dùng khi chấm val/test/external và tính CAM. |
| 20 | <code>transforms.ToPILImage(),</code> | Chuyển RGB sang PIL. |
| 21 | <code>transforms.ToTensor(),</code> | Chuyển sang tensor CHW [0,1]. |
| 22–23 | <code>transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),</code><br><code>])</code> | Chuẩn hóa cùng mean/std rồi kết thúc `Compose`. Ảnh từ preprocessing đã là 224 × 224 nên chuỗi eval ở đây không cắt hoặc resize thêm. |
| 26–27 | <code>def mask_tag(use_mask):</code><br><code>return &quot;mask&quot; if use_mask else &quot;nomask&quot;</code> | `mask_tag` trả `"mask"` khi cờ đúng và `"nomask"` khi cờ sai, dùng cho tên file, cấu hình và chú giải. |
| 30–31 | <code>def apply_mask(rgb, mask):</code><br><code>&quot;&quot;&quot;Tô đen (0) pixel ngoài mask, giữ nguyên pixel quả chuối.&quot;&quot;&quot;</code> | Khai báo `apply_mask(rgb, mask)`; docstring nêu giá trị nền là 0. |
| 32–33 | <code># mask[..., None]: (224 x 224) -&gt; (224 x 224 x 1) để nhân được với 3 kênh màu</code><br><code>return np.where(mask[..., None], rgb, 0).astype(np.uint8)</code> | Thêm một chiều vào mask H×W thành H×W×1 để cùng điều kiện áp dụng cho ba kênh. `np.where` giữ RGB khi mask đúng, gán 0 khi sai, trả ảnh `uint8`. Mask toàn `True` giữ nguyên mọi pixel. |
| 36–40 | <code>class BananaDataset(Dataset):</code><br><code>&quot;&quot;&quot;Trả về (ảnh tensor 3x224x224, nhãn 0..3) cho các dòng `rows` của manifest.</code><br><code>use_mask=True: tô đen nền theo mask Otsu trước khi biến đổi (tăng cường cắt / lật cả ảnh lẫn nền đen).</code><br><code>&quot;&quot;&quot;</code> | Khai báo `BananaDataset` kế thừa PyTorch `Dataset`. Docstring mô tả mẫu (tensor, nhãn). Tô nền trước phép cắt/lật giúp vùng quả và đường biên nền biến đổi cùng nhau. |
| 42 | <code>def __init__(self, rows, transform, use_mask=False):</code> | Hàm khởi tạo nhận những dòng manifest cần dùng, một transform và cờ `use_mask=False` mặc định. |
| 43 | <code>self.paths = rows.image_path.tolist()</code> | Chép đường dẫn ảnh theo thứ tự các dòng vào danh sách. |
| 44 | <code>self.mask_paths = rows.mask_path.tolist()</code> | Chép đường dẫn mask theo đúng thứ tự đó. |
| 45 | <code>self.labels = rows.label_idx.tolist()</code> | Chép mã nhãn để có thể lấy ảnh, mask và nhãn bằng cùng vị trí `i`. |
| 46 | <code>self.transform = transform</code> | Lưu transform do caller chọn (train hoặc eval). |
| 47 | <code>self.use_mask = use_mask</code> | Lưu cờ quyết định có mở file mask khi lấy mẫu hay không. |
| 49–50 | <code>def __len__(self):</code><br><code>return len(self.paths)</code> | `__len__` trả số đường dẫn ảnh. Loader dùng số này khi chia batch. |
| 52–53 | <code>def __getitem__(self, i):</code><br><code>rgb = read_rgb(self.paths[i])</code> | Khi có yêu cầu mẫu thứ `i`, mở và giải mã RGB từ đường dẫn tại vị trí đó. Ảnh được đọc khi cần. |
| 54–55 | <code>if self.use_mask:</code><br><code>rgb = apply_mask(rgb, read_mask(self.mask_paths[i]))</code> | Nếu chọn mask, đọc mask cùng vị trí và thay ảnh bằng kết quả đã tô nền. |
| 56 | <code>return self.transform(rgb), self.labels[i]</code> | Áp transform lên ảnh vừa chuẩn bị, trả cùng nhãn số của mẫu. Loader mặc định ghép nhiều cặp thành hai tensor. |
| 59–60 | <code>def make_loader(scheme, part, transform, use_mask, shuffle=False):</code><br><code>&quot;&quot;&quot;DataLoader cho tập `part` (train / val / test / external) của cách chia `scheme`.&quot;&quot;&quot;</code> | Định nghĩa hàm tạo loader theo cách chia, phần dữ liệu, transform và chế độ mask. Mặc định `shuffle=False` giữ thứ tự. |
| 61 | <code>rows = df[df[f&quot;split_{scheme}&quot;] == part]</code> | Tạo tên cột bằng `split_{scheme}`, giữ những dòng khớp `part`. Ví dụ `scheme="external", part="val"` lấy 782 ảnh val nội bộ. |
| 62–64 | <code># shuffle=True cho train (mỗi epoch thứ tự khác); pin_memory: chép sang GPU nhanh hơn</code><br><code>return DataLoader(BananaDataset(rows, transform, use_mask), batch_size=BATCH_SIZE, shuffle=shuffle,</code><br><code>num_workers=NUM_WORKERS, pin_memory=DEVICE == &quot;cuda&quot;)</code> | Chú thích nêu lý do trộn train và dùng bộ nhớ ghim. Tạo Dataset rồi DataLoader, truyền batch size, cờ shuffle, số worker và chỉ bật `pin_memory` khi chạy CUDA. Mặc định `drop_last=False` giữ cả batch ngắn cuối epoch. |
| 67–68 | <code># thử 1 mẫu để kiểm tra kích thước tensor</code><br><code>x, label = BananaDataset(df.head(1), train_tf, use_mask=True)[0]</code> | Lấy dòng đầu tiên, tạo Dataset train có mask rồi gọi `[0]` để thử cả luồng. |
| 69 | <code>print(&quot;1 mẫu:&quot;, tuple(x.shape), &quot;&#124; nhãn&quot;, CLASS_NAMES[label])</code> | In kích thước và tên của mã nhãn. Lần chạy lưu in `(3, 224, 224)` và `Half_Ripe`. |

Công thức chuẩn hóa và bộ trọng số có ghi rõ trong tài liệu torchvision. Preset suy luận đầy đủ của thư viện resize cạnh ngắn về 256 rồi center-crop 224. Cell 14 chỉ kế thừa cách chuẩn hóa vì đầu vào của repo đã được preprocessing đưa về 224. [ResNet18_Weights.IMAGENET1K_V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [RandomResizedCrop](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.RandomResizedCrop.html)

### Cell 15 · Kiểm tra mặt nạ bằng mắt

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Ảnh mô hình thấy ở 2 chế độ (đã qua eval_tf, chưa tăng cường): hàng trên = không mask, hàng dưới = có mask.</code><br><code># Kiểm tra bằng mắt: có mask thì chỉ còn quả chuối trên nền đen; ảnh mask thất bại vẫn giữ nguyên.</code> | Chú thích hướng dẫn nhìn hai hàng và ảnh mask thất bại. Code thực sự vẽ RGB và RGB đã tô đen trực tiếp bằng NumPy. Dòng vẽ không gọi `eval_tf`, do đó màu hiển thị là màu ảnh gốc. |
| 3 | <code>sample = df.groupby(&quot;label&quot;).sample(2, random_state=SEEDS[0], replace=True)</code> | Gom theo tên nhãn, lấy ngẫu nhiên hai ảnh mỗi nhóm từ toàn manifest. `random_state=SEEDS[0]` cố định lựa chọn, `replace=True` cho phép trùng ảnh. |
| 4 | <code>fig, axes = plt.subplots(2, len(sample), figsize=(1.8 * len(sample), 3.8))</code> | Tạo hai hàng trục, mỗi ảnh một cột. Chiều rộng hình tỉ lệ với số ảnh. |
| 5 | <code>for j, row in enumerate(sample.itertuples()):</code> | Duyệt từng dòng đã lấy mẫu dưới dạng tuple cùng chỉ số cột `j`. |
| 6 | <code>rgb = read_rgb(row.image_path)</code> | Đọc RGB của ảnh được chọn. |
| 7 | <code>axes[0, j].imshow(rgb)</code> | Vẽ ảnh đầy đủ vào hàng trên. |
| 8 | <code>axes[0, j].set_title(row.label, fontsize=7)</code> | Đặt tên lớp thật lên ảnh hàng trên. |
| 9 | <code>axes[1, j].imshow(apply_mask(rgb, read_mask(row.mask_path)))</code> | Đọc mask, áp lên ảnh và vẽ vào đúng cột ở hàng dưới để so cùng một ảnh. |
| 10 | <code>axes[1, j].set_title(&quot;mask&quot; + (&quot; (thất bại)&quot; if row.mask_failed else &quot;&quot;), fontsize=7)</code> | Ghi “mask” và thêm “(thất bại)” khi cờ `mask_failed` của manifest bật. |
| 11–12 | <code>for ax in axes.ravel():</code><br><code>ax.axis(&quot;off&quot;)</code> | Trải phẳng lưới trục và tắt các vạch tọa độ từng ô. |
| 13 | <code>plt.tight_layout()</code> | Sắp lại khoảng cách các ô. |
| 14 | <code>fig.savefig(f&quot;{OUTPUT_DIR}/mask_examples.png&quot;, dpi=120)</code> | Lưu `mask_examples.png` với 120 dpi. |
| 15 | <code>plt.show()</code> | Hiện hình trong notebook. Tám ảnh × hai hàng tạo 16 ô. |

### Cell 17 · Bấm giờ từng công đoạn

Cell 16 (Markdown) định nghĩa ba khoảng thời gian đo tuần tự, cùng cách ước tính thông lượng khi có nhiều tiến trình.

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Đo thời gian chuẩn bị 1 ảnh theo từng công đoạn, chạy tuần tự (không song song) trên N_TIMING ảnh train</code><br><code>rows_t = df[df.split_mixed == &quot;train&quot;].head(N_TIMING)</code> | Chú thích mô tả phép đo. Lấy **các dòng đầu tiên** của train mixed đến giới hạn `N_TIMING` (200). Mẫu phụ thuộc thứ tự manifest. |
| 3 | <code>stage_s = {&quot;read&quot;: [], &quot;mask&quot;: [], &quot;transform&quot;: []}</code> | Tạo ba danh sách nhận thời gian đọc, áp mask và transform. |
| 4 | <code>for row in rows_t.itertuples():</code> | Duyệt tuần tự từng dòng dữ liệu trên tiến trình hiện tại. |
| 5–6 | <code>t0 = time.perf_counter()</code><br><code>rgb = read_rgb(row.image_path)</code> | Ghi mốc `t0` trước khi đọc byte và giải mã ảnh RGB. |
| 7–8 | <code>t1 = time.perf_counter()</code><br><code>masked = apply_mask(rgb, read_mask(row.mask_path))</code> | Ghi `t1` sau khi có ảnh. Đọc mask rồi tô nền. |
| 9–10 | <code>t2 = time.perf_counter()</code><br><code>train_tf(masked)</code> | Ghi `t2` sau khi có ảnh đã tô. Chạy toàn bộ train transform, kết quả tensor được bỏ sau phép đo. |
| 11 | <code>t3 = time.perf_counter()</code> | Ghi `t3` sau khi transform hoàn tất. |
| 12 | <code>stage_s[&quot;read&quot;].append(t1 - t0)</code> | Thêm `t1−t0` vào thời gian đọc ảnh. |
| 13 | <code>stage_s[&quot;mask&quot;].append(t2 - t1)</code> | Thêm `t2−t1` vào thời gian đọc và áp mask. |
| 14 | <code>stage_s[&quot;transform&quot;].append(t3 - t2)</code> | Thêm `t3−t2` vào thời gian chuyển đổi/tăng cường. |
| 16–18 | <code>PREP_TIMING = pd.DataFrame({&quot;ms_per_image&quot;: [np.mean(v) * 1000 for v in stage_s.values()],</code><br><code>&quot;ms_p95&quot;: [np.percentile(v, 95) * 1000 for v in stage_s.values()]},</code><br><code>index=list(stage_s)).round(2)</code> | Từng công đoạn lấy thời gian trung bình và phân vị 95, nhân 1.000 đổi giây thành ms. Đặt tên công đoạn làm chỉ mục, làm tròn hai số. P95 là ngưỡng mà khoảng 95% số lần đo có thời gian không vượt quá. |
| 19 | <code>display(PREP_TIMING)</code> | Hiện bảng thời gian. |
| 20 | <code>n_proc = max(NUM_WORKERS, 1)</code> | Ước tính ít nhất một tiến trình chuẩn bị dữ liệu ngay cả khi loader đặt `num_workers=0`. |
| 21 | <code>for use_mask in USE_MASK:</code> | Lặp qua các chế độ mask được yêu cầu. |
| 22 | <code>ms = PREP_TIMING.ms_per_image[[&quot;read&quot;, &quot;mask&quot;, &quot;transform&quot;] if use_mask else [&quot;read&quot;, &quot;transform&quot;]].sum()</code> | Chế độ mask cộng cả ba chi phí trung bình. Nomask cộng đọc và transform. Chi phí transform ở cả hai tổng đều lấy từ lần đo trên ảnh đã áp mask. |
| 23–24 | <code>print(f&quot;{mask_tag(use_mask):6s}: {ms:.1f} ms / ảnh / tiến trình -&gt; {n_proc} tiến trình đọc tối đa &quot;</code><br><code>f&quot;~{n_proc * 1000 / ms:.0f} ảnh/s&quot;)</code> | In ms/ảnh/tiến trình và công thức xấp xỉ `n_proc × 1000 / ms`. Công thức giả định các tiến trình đạt cùng tốc độ và làm song song lý tưởng. |

Lần đo lưu có trung bình/P95 lần lượt là **70,53/106,52 ms** đọc ảnh, **69,33/108,84 ms** đọc và áp mask, **2,26/3,30 ms** transform. Công thức cho khoảng 14 ảnh/s có mask và 27 ảnh/s không mask với hai tiến trình. Cell 20 về sau ghi thông lượng train cao hơn hẳn. Hai phép đo khác thứ tự đọc, trạng thái cache có thể khác và một phép là ước tính từ 200 ảnh đầu. Notebook không đo riêng các nguyên nhân nên không thể quy toàn bộ chênh lệch cho cache hay GPU.

## Cell 18–21 · Học, chọn checkpoint và đo tốc độ

Cell 18 (Markdown) nêu thiết kế của một lần huấn luyện. Với train mixed, 4.299 ảnh cho 68 bước mỗi epoch khi batch tối đa 64. Với train external có 3.732 ảnh, một epoch có 59 bước.

### Cell 19 · Tạo mô hình, huấn luyện một lần và đo độ trễ

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–5 | <code># Mô hình và vòng huấn luyện:</code><br><code>#   make_model     ResNet18 trọng số ImageNet, lớp cuối đổi thành 4 lớp</code><br><code>#   class_weights  trọng số lớp cho hàm mất mát (lớp ít ảnh được tính nặng hơn)</code><br><code>#   predict        dự đoán cho cả 1 DataLoader</code><br><code>#   train          huấn luyện EPOCHS epoch (có / không mask), giữ trọng số của epoch có macro-F1 val cao nhất</code> | Chú thích giới thiệu phần thực thi, rồi lần lượt nêu `make_model`, `class_weights`, `predict`, `train`. |
| 6 | <code>def make_model():</code> | Khai báo hàm dựng một mạng mới cho mỗi lần học. |
| 7 | <code>model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)</code> | Gọi `resnet18` với trọng số `IMAGENET1K_V1`. Thư viện mặc định `weights=None`. Việc chỉ định V1 nạp trọng số đã học, tải nếu cache chưa có. |
| 8 | <code>model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))</code> | Đọc số đầu vào của `fc` cũ (512), thay bằng `nn.Linear(512,4)` có bias mặc định. Đầu cũ nhận diện 1.000 lớp ImageNet. Đầu mới gồm 4 × 512 trọng số và 4 bias khởi tạo mới. |
| 9 | <code>return model.to(DEVICE)</code> | Chuyển tham số cùng các buffer (ví dụ thống kê BatchNorm) lên thiết bị, trả mạng. |
| 12 | <code>def class_weights(scheme):</code> | Khai báo hàm tạo bốn trọng số lớp riêng cho từng cách chia. |
| 13 | <code>counts = np.bincount(df.loc[df[f&quot;split_{scheme}&quot;] == &quot;train&quot;, &quot;label_idx&quot;], minlength=len(CLASS_NAMES))</code> | Chỉ lấy `label_idx` thuộc train của scheme hiện tại, đếm bằng `bincount`. `minlength=4` giữ đủ bốn vị trí. |
| 14–15 | <code># trọng số = n / (4 x số ảnh lớp): lớp càng ít ảnh, trọng số càng lớn</code><br><code>return torch.tensor(counts.sum() / (len(CLASS_NAMES) * counts), dtype=torch.float32, device=DEVICE)</code> | Mỗi lớp c nhận trọng số `w_c = N / (4 n_c)`, ở dạng tensor float32 trên cùng device. Với train mixed, lớp Unripe nhận `4299/(4×1430) ≈ 0,752`, Overripe nhận `4299/(4×910) ≈ 1,181`. Lớp ít ảnh góp nhiều loss hơn trên mỗi mẫu. Công thức cần cả bốn lớp có ảnh train. |
| 18–20 | <code>@torch.no_grad()</code><br><code>def predict(model, loader):</code><br><code>&quot;&quot;&quot;(nhãn thật, nhãn dự đoán) dạng numpy cho cả loader.&quot;&quot;&quot;</code> | Decorator `@torch.no_grad()` bỏ lưu đồ thị đạo hàm lúc dự đoán. Khai báo `predict(model, loader)` trả hai mảng NumPy. |
| 21 | <code>model.eval()</code> | `model.eval()` cho BatchNorm dùng thống kê đã học. Chú thích đề cập dropout như hành vi chung của PyTorch. ResNet-18 chuẩn ở đây không có lớp dropout. |
| 22 | <code>y_true, y_pred = [], []</code> | Lập hai danh sách chứa nhãn thật và nhãn đoán của từng batch. |
| 23 | <code>for x, y in loader:</code> | Duyệt loader để nhận batch ảnh `x` và nhãn `y`. |
| 24 | <code>y_pred.append(model(x.to(DEVICE)).argmax(1).cpu())</code> | Đưa ảnh lên thiết bị, tính logits `B × 4`, lấy `argmax(1)` dọc chiều bốn lớp, chuyển nhãn dự đoán về CPU rồi thêm vào danh sách. Thứ tự điểm lớn nhất giữ nguyên qua softmax nên có thể lấy thẳng argmax. |
| 25 | <code>y_true.append(y)</code> | Lưu nhãn thật vốn đã ở CPU theo thứ tự cùng batch. |
| 26 | <code>return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()</code> | Nối batch dọc chiều mẫu rồi chuyển sang hai mảng `(N,)`. |
| 29–30 | <code>def train(scheme, seed, use_mask):</code><br><code>&quot;&quot;&quot;Huấn luyện 1 mô hình. Trả về (mô hình ở epoch val tốt nhất, lịch sử từng epoch, epoch tốt nhất).&quot;&quot;&quot;</code> | Hàm `train(scheme, seed, use_mask)` trả mạng có trọng số tốt nhất theo val, bảng lịch sử và số epoch được chọn. |
| 31–32 | <code># cố định ngẫu nhiên: khởi tạo lớp cuối, thứ tự batch, tăng cường. Cùng seed -&gt; có mask / không mask</code><br><code># khởi tạo và thứ tự batch giống nhau, chỉ khác ảnh đầu vào</code> | Chú thích giải thích ghép cặp seed giữa hai chế độ mask để kiểm soát khởi tạo đầu phân loại và xáo trộn. |
| 33 | <code>torch.manual_seed(seed)</code> | `torch.manual_seed(seed)` khởi tạo lại bộ sinh số ngẫu nhiên của PyTorch trước khi dựng mạng/loader. Các worker được PyTorch cấp seed, các phép cắt/lật ở đây dùng RNG của torch. |
| 34 | <code>np.random.seed(seed)</code> | Khởi tạo lại RNG kiểu cũ của NumPy. Notebook không bật chế độ thuật toán tất định cho CUDA, nên seed cố định không bảo đảm bit giống hệt giữa mọi môi trường. |
| 35 | <code>model = make_model()</code> | Dựng ResNet-18 mới. Mỗi lần train bắt đầu lại từ ImageNet và một đầu phân loại mới. |
| 36 | <code>train_loader = make_loader(scheme, &quot;train&quot;, train_tf, use_mask, shuffle=True)</code> | Tạo loader train với transform ngẫu nhiên và `shuffle=True` để đổi thứ tự mỗi lượt. |
| 37 | <code>val_loader = make_loader(scheme, &quot;val&quot;, eval_tf, use_mask)</code> | Tạo loader val dùng transform cố định, cùng chế độ mask và mặc định không trộn. |
| 38 | <code>loss_fn = nn.CrossEntropyLoss(weight=class_weights(scheme))</code> | Dùng `CrossEntropyLoss(weight=...)` với logits và nhãn số. Mỗi mẫu có loss `−w_y log softmax(logits)_y`. Với mặc định `reduction="mean"`, PyTorch chia tổng loss batch cho tổng trọng số các nhãn của batch. `label_smoothing=0`. |
| 39 | <code>optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)</code> | AdamW nhận `model.parameters()`, vì vậy cả thân lẫn đầu đều học. Repo đặt LR và weight decay cùng bằng `1e-4` (API mặc định lần lượt `1e-3` và `0.01`), giữ `betas=(0.9,0.999)`, `eps=1e-8`. Adam thích nghi bước cập nhật bằng các trung bình động của gradient và bình phương gradient. AdamW áp weight decay riêng khỏi các trung bình đó. |
| 40 | <code>scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)</code> | `CosineAnnealingLR` gắn với chính optimizer, đặt `T_max=EPOCHS`, giữ `eta_min=0`. Nếu đã gọi scheduler `t` lần thì LR bằng `LR × (1+cos(πt/EPOCHS))/2` trong đợt này. Epoch 1 dùng LR ban đầu, sau epoch 5 LR còn một nửa, sau epoch 10 chạm 0 và việc học kết thúc. |
| 42 | <code>history, best_f1, best_state, best_epoch = [], -1.0, None, 0</code> | Khởi tạo lịch sử rỗng, F1 tốt nhất = −1 để epoch đầu hợp lệ được chọn, chưa có bản sao trọng số, số epoch tốt nhất = 0. |
| 43 | <code>for epoch in range(1, EPOCHS + 1):</code> | Lặp epoch từ 1 tới `EPOCHS` kể cả hai đầu. Vẫn học đủ mười lượt khi val giảm. |
| 44 | <code>model.train()</code> | `model.train()` bật cách tính BatchNorm theo batch và cập nhật thống kê chạy. |
| 45 | <code>total_loss = 0.0</code> | Xóa tổng loss tích lũy khi bắt đầu epoch. |
| 46 | <code>wait_s = 0.0</code> | Xóa thời gian chờ dữ liệu tích lũy. |
| 47 | <code>t_epoch = t = time.perf_counter()</code> | Cùng một mốc ban đầu được gán vào `t_epoch` và `t` để đo cả epoch và khoảng chờ batch đầu. |
| 48 | <code>for x, y in train_loader:</code> | Vòng lặp yêu cầu batch tiếp theo từ DataLoader. |
| 49–50 | <code>t_batch = time.perf_counter()</code><br><code>wait_s += t_batch - t</code> | Lấy mốc vừa nhận được batch rồi cộng `t_batch−t`. Khoảng này gồm phần chờ iterator và overhead phía CPU. Đó là chỉ báo chờ dữ liệu, không phải phép đo trực tiếp phần trăm GPU rỗi. |
| 51 | <code>x, y = x.to(DEVICE), y.to(DEVICE)</code> | Đưa cả ảnh lẫn nhãn sang device để loss có đầu vào và đích ở cùng nơi. |
| 52 | <code>optimizer.zero_grad()</code> | Xóa gradient còn giữ từ batch trước, tránh cộng dồn ngoài ý muốn. |
| 53 | <code>loss = loss_fn(model(x), y)</code> | Chạy forward rồi dùng logits và `y` tính một scalar loss cho batch. |
| 54 | <code>loss.backward()</code> | `backward()` truyền đạo hàm về các tham số học được. |
| 55 | <code>optimizer.step()</code> | `optimizer.step()` cập nhật trọng số bằng gradient vừa tính. |
| 56 | <code>total_loss += loss.item() * len(y)</code> | Đọc scalar loss về Python bằng `.item()`, thao tác này chờ kết quả GPU. Nhân số ảnh batch rồi cộng dồn. Vì loss batch đã chia theo tổng trọng số lớp, loss epoch ở đây là trung bình các loss batch theo kích thước batch. |
| 57 | <code>t = time.perf_counter()</code> | Đặt mốc `t` sau phần xử lý batch để đo thời gian lấy batch kế tiếp. |
| 58 | <code>train_s = time.perf_counter() - t_epoch</code> | Lấy thời gian cả vòng train của epoch. |
| 59 | <code>scheduler.step()</code> | Tiến scheduler một bước **mỗi epoch**, thiết lập LR cho lượt tiếp theo. |
| 61–62 | <code># cuối mỗi epoch: macro-F1 trên val để chọn epoch tốt nhất</code><br><code>t = time.perf_counter()</code> | Chú thích báo bắt đầu chấm val. Lấy mốc thời gian mới. |
| 63 | <code>y_true, y_pred = predict(model, val_loader)</code> | Chạy toàn bộ tập val qua `predict`; mạng chuyển sang eval. |
| 64 | <code>val_s = time.perf_counter() - t</code> | Ghi số giây dự đoán val, trước khi tính F1 bằng scikit-learn. |
| 65 | <code>val_f1 = f1_score(y_true, y_pred, average=&quot;macro&quot;)</code> | `f1_score(..., average="macro")` tính F1 từng lớp rồi lấy trung bình đều. API mặc định xét các nhãn xuất hiện ở nhãn thật hoặc nhãn đoán. Ở val đã lưu, cả bốn lớp có nhãn thật. |
| 66 | <code>train_loss = total_loss / len(train_loader.dataset)</code> | Chia tổng ở dòng 56 cho số ảnh train để được loss báo theo epoch. |
| 67 | <code>n_train = len(train_loader.dataset)</code> | Lấy số ảnh train cho phép đo thông lượng. |
| 68–71 | <code>history.append({&quot;epoch&quot;: epoch, &quot;train_loss&quot;: train_loss, &quot;val_f1&quot;: val_f1,</code><br><code>&quot;train_seconds&quot;: train_s, &quot;val_seconds&quot;: val_s,</code><br><code>&quot;images_per_second&quot;: n_train / train_s,</code><br><code>&quot;data_wait_percent&quot;: 100 * wait_s / train_s})</code> | Thêm một bản ghi gồm epoch, train loss, val F1, giây train/val, ảnh/giây = `n_train/train_s` và % chờ = `100×wait_s/train_s`. |
| 72 | <code># chờ dữ liệu cao (vd. &gt; 30%) -&gt; nghẽn ở đọc ảnh: tăng NUM_WORKERS; epoch 1 cao hơn vì khởi động tiến trình</code> | Chú thích nêu mốc kinh nghiệm >30% để xem xét nghẽn dữ liệu và ảnh hưởng khởi động worker. Mốc này không tham gia quyết định huấn luyện. |
| 73–75 | <code>print(f&quot;  [{mask_tag(use_mask)} {scheme} seed {seed}] epoch {epoch:2d}: &quot;</code><br><code>f&quot;loss {train_loss:.4f} &#124; val macro-F1 {val_f1:.4f} &#124; &quot;</code><br><code>f&quot;{train_s:.0f}s, {n_train / train_s:.0f} ảnh/s, chờ dữ liệu {100 * wait_s / train_s:.0f}% &#124; val {val_s:.0f}s&quot;)</code> | Ghép ba phần log thành một dòng ghi mask, scheme, seed, epoch, loss, F1, thời gian, throughput, % chờ và giây val. Làm tròn số để in. |
| 77 | <code>if val_f1 &gt; best_f1:</code> | So F1 val với kỷ lục bằng `>`. Hai epoch đồng điểm thì giữ epoch đến trước. |
| 78–79 | <code># lưu bản sao trọng số (deepcopy: không bị epoch sau ghi đè)</code><br><code>best_f1, best_state, best_epoch = val_f1, copy.deepcopy(model.state_dict()), epoch</code> | Chú thích giải thích lý do sao chép sâu. Ghi F1, `deepcopy(model.state_dict())` (tham số và buffer) cùng epoch vào bộ nhớ để epoch sau không ghi đè. |
| 81–82 | <code>model.load_state_dict(best_state)</code><br><code>return model, pd.DataFrame(history), best_epoch</code> | Khi hết số epoch, nạp lại bản sao tốt nhất. Trả mạng, DataFrame lịch sử và epoch được chọn. |
| 85–87 | <code>@torch.no_grad()</code><br><code>def latency_ms(model, n=N_TIMING):</code><br><code>&quot;&quot;&quot;ms để mô hình dự đoán 1 ảnh (batch = 1, như web demo), không tính đọc ảnh; trung bình n lần.&quot;&quot;&quot;</code> | Dùng `no_grad` cho phép đo độ trễ. Hàm nhận mặc định `n=N_TIMING` tại thời điểm định nghĩa, đo chi phí forward một ảnh đã chuẩn bị. |
| 88 | <code>model.eval()</code> | Đặt mạng về eval. |
| 89 | <code>x = eval_tf(read_rgb(df.image_path.iloc[0])).unsqueeze(0).to(DEVICE)</code> | Đọc ảnh **đầu tiên** của toàn manifest, áp `eval_tf`, thêm trục batch bằng `unsqueeze(0)`, chuyển lên device trước khi bấm giờ. Kể cả với mô hình mask, phép đo này vẫn dùng cùng ảnh đầy đủ. |
| 90–91 | <code>for _ in range(10):</code><br><code>model(x)</code> | Forward 10 lượt làm nóng với cùng tensor. |
| 92–93 | <code>if DEVICE == &quot;cuda&quot;:</code><br><code>torch.cuda.synchronize()</code> | Trên CUDA, đồng bộ để lượt làm nóng hoàn tất trước khi mở đồng hồ. |
| 94 | <code>t = time.perf_counter()</code> | Đọc mốc bắt đầu. |
| 95–96 | <code>for _ in range(n):</code><br><code>model(x)</code> | Chạy `n` lượt forward batch = 1 trên chính tensor đó. |
| 97–98 | <code>if DEVICE == &quot;cuda&quot;:</code><br><code>torch.cuda.synchronize()</code> | Đồng bộ cuối vòng trên CUDA để đồng hồ tính cả phần việc đã gửi xuống GPU. |
| 99 | <code>return (time.perf_counter() - t) * 1000 / n</code> | Quy đổi tổng giây thành ms rồi chia `n`. Độ trễ này loại thời gian đọc, mask, chuẩn hóa, truyền ảnh, argmax và vẽ. |

Ví dụ chọn checkpoint: với `nomask / mixed / seed 42`, train loss tiếp tục giảm từ 0,2262 ở epoch 5 xuống 0,1271 ở epoch 10. Macro-F1 val cao nhất ở epoch 5 (0,9041), còn epoch 10 đạt 0,8922. Dòng 81 khôi phục **epoch 5**. Ý nghĩa tham số thư viện có thể tra trực tiếp. [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) · [CosineAnnealingLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)

### Cell 20 · Chạy 12 lần và xuất kết quả

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Vòng lặp chính: huấn luyện 1 mô hình cho mỗi (chế độ mask, cách chia, seed), lưu trọng số,</code><br><code># đánh giá trên val / test / external.</code> | Chú thích tóm tắt ba việc chính là train, lưu trọng số và chấm trên từng tập đánh giá có sẵn. |
| 3 | <code>rows = []</code> | `rows=[]` tích lũy các bản ghi dành cho `results.csv`. |
| 4 | <code>HISTORY = []</code> | `HISTORY=[]` chứa DataFrame lịch sử từng lần train. |
| 5 | <code>MODELS = {}</code> | `MODELS={}` giữ các mạng theo bộ khóa để cell Grad-CAM lấy lại mạng phù hợp trong cùng phiên. |
| 7 | <code>for use_mask in USE_MASK:</code> | Duyệt hai chế độ mask theo thứ tự cấu hình. |
| 8 | <code>tag = mask_tag(use_mask)</code> | Chuyển cờ mask thành nhãn ngắn dùng cho tên file và log. |
| 9 | <code>for scheme in SCHEMES:</code> | Với chế độ hiện tại, lặp hai cách chia. |
| 10 | <code>for seed in SEEDS:</code> | Với mỗi cách chia, thực hiện lại từ đầu cho từng seed. |
| 11–13 | <code>t0 = time.perf_counter()</code><br><code>model, history, best_epoch = train(scheme, seed, use_mask)</code><br><code>train_seconds = time.perf_counter() - t0</code> | Bấm giờ quanh toàn bộ `train(...)`, nhận mạng đã phục hồi, lịch sử, epoch tốt nhất. `train_seconds` ở **results** gồm dựng mạng, học, chấm val mỗi epoch và khôi phục. `train_seconds` ở **history** chỉ tính vòng train của một epoch. |
| 14–15 | <code># thông tin tốc độ của lần train này, lặp lại trên mọi dòng results.csv của nó</code><br><code>speed = {&quot;train_seconds&quot;: round(train_seconds, 1),</code> | Chú thích nêu các chỉ số tốc độ này thuộc cùng một lần train. Lưu tổng giây đã làm tròn một số lẻ vào dict `speed`. |
| 16 | <code>&quot;images_per_second&quot;: round(history.images_per_second.median(), 1),</code> | Ghi trung vị số ảnh/giây của các epoch. Trung vị ít bị kéo lệch bởi một epoch khởi động rất chậm. |
| 17–18 | <code>&quot;data_wait_percent&quot;: round(history.data_wait_percent.iloc[1:].mean()</code><br><code>if len(history) &gt; 1 else history.data_wait_percent.mean(), 1),</code> | Lấy trung bình % chờ từ epoch 2 trở đi. Nếu chỉ chạy một epoch thì dùng giá trị của epoch duy nhất. Làm tròn đến một chữ số thập phân. |
| 19 | <code>&quot;predict_single_ms&quot;: round(latency_ms(model), 3)}</code> | Đo forward một ảnh đã chuẩn bị bằng `latency_ms`, lưu ms đến ba số lẻ. |
| 20 | <code>MODELS[use_mask, scheme, seed] = model</code> | Gắn mô hình đã chọn theo val với khóa `(use_mask, scheme, seed)`. |
| 21 | <code>HISTORY.append(history.assign(use_mask=use_mask, scheme=scheme, seed=seed))</code> | Gắn ba cột nhận dạng này vào lịch sử epoch rồi thêm vào `HISTORY`. |
| 22–23 | <code># lưu trọng số để dùng lại, vd. resnet18_mask_mixed_seed42.pt</code><br><code>torch.save(model.state_dict(), f&quot;{OUTPUT_DIR}/resnet18_{tag}_{scheme}_seed{seed}.pt&quot;)</code> | Ghi `model.state_dict()` ra `resnet18_{tag}_{scheme}_seed{seed}.pt`. Bên trong là trọng số và buffer. Khi dùng lại cần dựng đúng kiến trúc với đầu bốn lớp. File này không chứa trạng thái optimizer/scheduler để tiếp tục nguyên xi một bước train. |
| 25–26 | <code># 1 dòng results.csv cho mỗi tập đánh giá có trong cách chia này</code><br><code>for part in [&quot;val&quot;, &quot;test&quot;, &quot;external&quot;]:</code> | Chú thích giải thích cấu trúc đầu ra. Thử lần lượt val, test và external. |
| 27 | <code>if (df[f&quot;split_{scheme}&quot;] == part).any():</code> | Kiểm tra manifest có dòng nào khớp phần dữ liệu đang xét. Chỉ `split_external` mới có phần tên `external`. |
| 28–29 | <code>t = time.perf_counter()</code><br><code>y_true, y_pred = predict(model, make_loader(scheme, part, eval_tf, use_mask))</code> | Bắt đầu bấm giờ, tạo loader eval đúng tập và mask, chạy dự đoán lấy nhãn thật/đoán. |
| 30–31 | <code># dự đoán cả loạt (đọc ảnh + mô hình), chia đều mỗi ảnh</code><br><code>predict_ms = (time.perf_counter() - t) * 1000 / len(y_true)</code> | Quy thời gian đầu cuối của lần dự đoán sang ms rồi chia số ảnh. `predict_ms_per_image` tính cả tạo loader, đọc/biến đổi ảnh, ghép batch, truyền thiết bị, forward và thu nhãn. Đây là thời gian bình quân khi xử lý cả loạt. |
| 32–33 | <code>rows.append({&quot;model&quot;: &quot;resnet18&quot;, &quot;config&quot;: f&quot;{tag}_seed{seed}&quot;, &quot;scheme&quot;: scheme,</code><br><code>&quot;split&quot;: part, &quot;use_mask&quot;: use_mask, &quot;seed&quot;: seed, &quot;best_epoch&quot;: best_epoch,</code> | Thêm một dictionary cho tập vừa chấm, ghi tên mô hình, cấu hình ghép tag/seed, scheme, split, cờ mask, seed và best epoch. |
| 34 | <code>**speed, &quot;predict_ms_per_image&quot;: round(predict_ms, 3),</code> | Trải các trường `speed` vào bản ghi và thêm ms/ảnh xử lý theo loạt. |
| 35 | <code>**evaluate(y_true, y_pred, seed=seed)})</code> | Trải kết quả `evaluate` vào cùng bản ghi. Bootstrap dùng seed hiện tại, mặc định 1.000 lần, tính ngoài khoảng thời gian dự đoán vừa đo. |
| 36–38 | <code>print(f&quot;==&gt; {tag} {scheme} seed {seed}: epoch tốt nhất {best_epoch} &#124; {train_seconds / 60:.1f} phút &#124; &quot;</code><br><code>f&quot;{speed[&#x27;images_per_second&#x27;]:.0f} ảnh/s, chờ dữ liệu {speed[&#x27;data_wait_percent&#x27;]:.0f}% &#124; &quot;</code><br><code>f&quot;đoán {speed[&#x27;predict_single_ms&#x27;]:.1f} ms/ảnh&quot;)</code> | In cấu hình, epoch tốt nhất, tổng phút train, trung vị ảnh/giây, trung bình % chờ và ms forward một ảnh. |
| 40–41 | <code># lưu kết quả (notebook compare đọc results.csv) và lịch sử từng epoch</code><br><code>results = pd.DataFrame(rows)</code> | Chú thích xác định đầu ra cho notebook so sánh. Chuyển hết bản ghi thành DataFrame `results`. |
| 42 | <code>results.to_csv(f&quot;{OUTPUT_DIR}/results.csv&quot;, index=False)</code> | Ghi `results.csv`, bỏ index pandas. Theo vòng lặp có 2 × 3 × (2 + 3) = 30 dòng dữ liệu. |
| 43 | <code>pd.concat(HISTORY).to_csv(f&quot;{OUTPUT_DIR}/history.csv&quot;, index=False)</code> | Ghép mười hai bảng lịch sử rồi ghi `history.csv` 120 dòng dữ liệu, bỏ index. |
| 44 | <code>print(&quot;Đã lưu&quot;, f&quot;{OUTPUT_DIR}/results.csv&quot;)</code> | In đường dẫn kết quả. Output ghi `/kaggle/working/resnet18/results.csv`. |

Các giá trị dưới đây chép từ dòng tổng kết của mười hai lần train ở cell 20. Ba giá trị mỗi ô theo thứ tự seed **42 / 43 / 44**. Log làm tròn độ trễ một ảnh thành **3,2 ms** cho cả mười hai mạng.

| Điều kiện | Epoch được giữ | Tổng phút/lần | Trung vị ảnh/s | Chờ dữ liệu (%) |
|---|---|---|---|---|
| Mask, mixed | 10 / 7 / 7 | 8,8 / 3,6 / 3,6 | 236 / 236 / 236 | 27 / 27 / 27 |
| Mask, external | 9 / 6 / 10 | 3,1 / 3,2 / 3,2 | 234 / 231 / 230 | 28 / 29 / 29 |
| Nomask, mixed | 5 / 6 / 10 | 2,8 / 2,8 / 2,9 | 299 / 300 / 287 | 7 / 6 / 10 |
| Nomask, external | 9 / 8 / 10 | 2,6 / 2,5 / 2,6 | 281 / 294 / 282 | 12 / 8 / 12 |

### Cell 21 · Đọc đường học

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Đường học: loss train (trái) và macro-F1 val (phải) theo epoch, mỗi đường = 1 (chế độ mask, cách chia, seed);</code><br><code># nét liền = có mask, nét đứt = không mask. Loss giảm mà F1 val đi ngang / giảm -&gt; bắt đầu overfit.</code> | Chú thích hướng dẫn nhận biết hai đại lượng, các cấu hình và kiểu đường. Loss train giảm trong khi F1 val giảm kéo dài là dấu hiệu để xem xét quá khớp. |
| 3 | <code>history = pd.concat(HISTORY)</code> | Ghép bảng lịch sử mười hai lần train thành `history`. |
| 4 | <code>fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))</code> | Tạo hai biểu đồ cạnh nhau trên hình 12 × 3,8 inch. |
| 5 | <code>for (use_mask, scheme, seed), h in history.groupby([&quot;use_mask&quot;, &quot;scheme&quot;, &quot;seed&quot;]):</code> | Nhóm theo mask, scheme, seed để mỗi đường chỉ nối các epoch của cùng một lần train. |
| 6 | <code>style = dict(ls=&quot;-&quot; if use_mask else &quot;--&quot;, label=f&quot;{mask_tag(use_mask)} {scheme} s{seed}&quot;)</code> | Dùng nét liền cho mask, nét đứt cho nomask, tạo nhãn có đủ ba trường. |
| 7 | <code>ax[0].plot(h.epoch, h.train_loss, **style)</code> | Trục trái vẽ loss train theo số epoch. |
| 8 | <code>ax[1].plot(h.epoch, h.val_f1, **style)</code> | Trục phải vẽ macro-F1 val theo số epoch. |
| 9 | <code>ax[0].set_title(&quot;Loss train&quot;)</code> | Đặt tiêu đề đồ thị loss. |
| 10 | <code>ax[1].set_title(&quot;macro-F1 val&quot;)</code> | Đặt tiêu đề đồ thị F1. |
| 11–12 | <code>for a in ax:</code><br><code>a.set_xlabel(&quot;epoch&quot;)</code> | Lặp qua hai trục và đặt cùng tên trục ngang “epoch”. |
| 13 | <code>ax[1].legend(fontsize=6, ncol=2)</code> | Vẽ chú giải hai cột ở đồ thị phải với chữ nhỏ. |
| 14 | <code>plt.tight_layout()</code> | Chỉnh khoảng trống quanh đồ thị. |
| 15 | <code>fig.savefig(f&quot;{OUTPUT_DIR}/learning_curves.png&quot;, dpi=120)</code> | Ghi `learning_curves.png` ở 120 dpi. |
| 16 | <code>plt.show()</code> | Hiện hình. |

## Cell 22–27 · Đọc đúng bảng điểm và chọn cấu hình

Cell 22 (Markdown) phân biệt hai nguồn biến động. **Std bootstrap** trong một dòng kết quả cho biết độ dao động khi lấy mẫu lại các ảnh của tập đánh giá, giữ nguyên mô hình. **Std giữa seed** đo mức thay đổi điểm khi huấn luyện lại với ba seed, trên cùng tập ảnh. Cả hai đều là độ lệch chuẩn, không phải khoảng tin cậy 95%.

### Cell 23 · Kết quả theo seed

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Bảng từng seed, sắp theo macro-F1: trên test (cùng miền) và trên external (dataset chưa thấy khi train)</code><br><code>print(&quot;Test cùng miền (mixed)&quot;)</code> | Chú thích chỉ hai tập cần trình bày. In tiêu đề cho test mixed. |
| 3 | <code>display(summary_table(results, split=&quot;test&quot;, scheme=&quot;mixed&quot;))</code> | `display(summary_table(...))` hiện bảng sáu cấu hình chấm trên 889 ảnh test mixed, mỗi điểm kèm std bootstrap. |
| 4 | <code>print(&quot;Kiểm định ngoài (external, BananaImageBD)&quot;)</code> | In tiêu đề cho BananaImageBD dành trọn làm kiểm định ngoài. |
| 5 | <code>display(summary_table(results, split=&quot;external&quot;, scheme=&quot;external&quot;))</code> | Lọc `scheme="external", split="external"`, hiện sáu cấu hình chấm trên 813 ảnh. Mỗi tập được xếp theo F1 riêng nên thứ tự dòng có thể khác. |

| Macro-F1 ± std bootstrap | Mask 42 | Mask 43 | Mask 44 | Nomask 42 | Nomask 43 | Nomask 44 |
|---|---|---|---|---|---|---|
| Test mixed | 0,869 ± 0,012 | 0,865 ± 0,012 | 0,864 ± 0,011 | 0,875 ± 0,012 | 0,869 ± 0,012 | 0,886 ± 0,011 |
| External BananaImageBD | 0,589 ± 0,015 | 0,619 ± 0,015 | 0,609 ± 0,016 | 0,592 ± 0,016 | 0,597 ± 0,014 | 0,584 ± 0,015 |

### Cell 24 · Trung bình khi huấn luyện lại

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Trung bình và độ lệch chuẩn giữa các seed, theo (chế độ mask, cách chia, tập đánh giá)</code><br><code>results.groupby([&quot;use_mask&quot;, &quot;scheme&quot;, &quot;split&quot;])[[&quot;accuracy&quot;, &quot;f1_macro&quot;]].agg([&quot;mean&quot;, &quot;std&quot;]).round(3)</code> | Chú thích xác định đơn vị gộp. Nhóm theo mask, scheme, split, chọn accuracy và macro-F1 rồi tính `mean` và `std` mẫu giữa ba seed. Làm tròn ba số ở bước hiển thị. Ví dụ `False/external/test` đạt F1 0,885 ± 0,013 trên test nội bộ của scheme external, còn `False/external/external` chỉ đạt 0,591 ± 0,006 trên BananaImageBD. |

### Cell 25 · Tác động của tô nền đen

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–3 | <code># So sánh có mask / không mask: macro-F1 trung bình 3 seed (± std giữa seed) trên test (mixed) và external.</code><br><code># delta = có mask - không mask; delta &gt; 0 -&gt; tách nền Otsu giúp ResNet18.</code><br><code># Nếu không mask tốt hơn ở test nhưng tệ hơn ở external: mô hình đang dựa vào nền riêng của từng dataset.</code> | Chú thích đặt câu hỏi mask có giúp hay không, quy ước dấu và giả thuyết học đặc trưng nền theo nguồn ảnh. Phép so sánh này đo chênh lệch hiệu năng giữa hai điều kiện. |
| 4–5 | <code>def mask_table(results):</code><br><code>rows = []</code> | Khai báo hàm `mask_table(results)` và tạo danh sách hàng kết quả. |
| 6 | <code>for name, split, scheme in [(&quot;test&quot;, &quot;test&quot;, &quot;mixed&quot;), (&quot;external&quot;, &quot;external&quot;, &quot;external&quot;)]:</code> | Lặp đúng hai bộ lọc gồm (tên hiển thị, split, scheme) cho test mixed và external thực. |
| 7 | <code>r = results[(results.split == split) &amp; (results.scheme == scheme)]</code> | Chọn các dòng cùng split và scheme. |
| 8 | <code>f1 = r.groupby(&quot;use_mask&quot;).f1_macro.agg([&quot;mean&quot;, &quot;std&quot;])</code> | Nhóm theo `use_mask`, tính mean và std của `f1_macro` qua seed. |
| 9 | <code>rows.append({&quot;tập&quot;: name,</code> | Bắt đầu hàng mới với tên tập. |
| 10 | <code>&quot;nomask&quot;: f&quot;{f1.loc[False, &#x27;mean&#x27;]:.3f} ± {f1.loc[False, &#x27;std&#x27;]:.3f}&quot;,</code> | Định dạng mean ± std cho nhóm `False` đến ba số lẻ. |
| 11 | <code>&quot;mask&quot;: f&quot;{f1.loc[True, &#x27;mean&#x27;]:.3f} ± {f1.loc[True, &#x27;std&#x27;]:.3f}&quot;,</code> | Định dạng tương tự cho nhóm `True`. |
| 12 | <code>&quot;delta&quot;: round(f1.loc[True, &quot;mean&quot;] - f1.loc[False, &quot;mean&quot;], 3)})</code> | Tính `delta = mean(mask) − mean(nomask)` trên giá trị đầy đủ rồi mới làm tròn. |
| 13 | <code>return pd.DataFrame(rows)</code> | Trả bảng hai dòng. |
| 16 | <code>if set(USE_MASK) == {True, False}:</code> | Chỉ tính so sánh khi tập giá trị `USE_MASK` chứa đủ cả True và False. |
| 17 | <code>mask_compare = mask_table(results)</code> | Gọi hàm và giữ bảng kết quả trong `mask_compare`. |
| 18 | <code>mask_compare.to_csv(f&quot;{OUTPUT_DIR}/mask_compare.csv&quot;, index=False)</code> | Ghi `mask_compare.csv`, bỏ index. |
| 19 | <code>display(mask_compare)</code> | Hiện bảng. |

Trên **test mixed**, F1 nomask là **0,877 ± 0,009** và mask là **0,866 ± 0,003**. Delta từ dữ liệu trước khi làm tròn là **−0,010**. Trên **external**, F1 nomask là **0,591 ± 0,006** và mask là **0,606 ± 0,015**, delta **+0,015**. Kết quả phù hợp với giả thuyết nền chứa thông tin riêng của nguồn ảnh. Thí nghiệm chưa tách ảnh hưởng của chất lượng mask, biến thiên mẫu và các khác biệt khác giữa nguồn để xác định nguyên nhân.

### Cell 27 · Khóa cấu hình theo val rồi phân tích lỗi

Cell 26 (Markdown) quy định tiêu chí chọn cấu hình ở **val mixed**. Có hai lần chọn ở đây. Cell 19 đã chọn epoch bằng val riêng cho từng lần train. Cell 27 mới chọn chế độ mask và seed giữa sáu cấu hình.

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Chọn (chế độ mask, seed) có macro-F1 val cao nhất (cách chia mixed); vẽ ma trận nhầm lẫn trên test và external,</code><br><code># F1 từng lớp và các cặp lớp bị nhầm nhiều nhất của cấu hình đó.</code> | Chú thích nêu tiêu chí chọn và đầu ra muốn xem gồm ma trận test/external, F1 từng lớp và các cặp nhầm. |
| 3 | <code>val = results.query(&quot;scheme == &#x27;mixed&#x27; and split == &#x27;val&#x27;&quot;).sort_values(&quot;f1_macro&quot;, ascending=False)</code> | Chỉ lấy các dòng `mixed/val` rồi sắp giảm dần theo macro-F1. |
| 4 | <code>BEST_MASK, BEST_SEED = bool(val.use_mask.iloc[0]), int(val.seed.iloc[0])</code> | Lấy cờ mask và seed từ dòng đầu, ép về `bool` và `int` Python. |
| 5 | <code>print(&quot;Tốt nhất theo val:&quot;, mask_tag(BEST_MASK), &quot;seed&quot;, BEST_SEED)</code> | In lựa chọn. Output là `nomask seed 42`. Seed 44 có F1 test cao hơn nhưng chỉ tiêu dùng để chọn là F1 val. |
| 7 | <code>best = results.query(&quot;use_mask == @BEST_MASK and seed == @BEST_SEED&quot;)</code> | Lọc `results` theo đúng cặp vừa chọn, giữ các scheme và split. |
| 8 | <code>best_test = best.query(&quot;scheme == &#x27;mixed&#x27; and split == &#x27;test&#x27;&quot;).iloc[0]</code> | Chọn dòng chấm test của mạng học trên train mixed. |
| 9 | <code>best_ext = best.query(&quot;scheme == &#x27;external&#x27; and split == &#x27;external&#x27;&quot;).iloc[0]</code> | Chọn dòng chấm BananaImageBD của mạng học trên train external. Đây là **hai mạng được huấn luyện riêng** cùng cấu hình. Mạng thứ hai chưa thấy BananaImageBD khi train. |
| 11 | <code>fig, ax = plt.subplots(1, 2, figsize=(10, 4))</code> | Tạo lưới hai biểu đồ cạnh nhau. |
| 12 | <code>plot_confusion(best_test.cm, f&quot;Test (mixed): F1 {best_test.f1_macro:.3f}&quot;, ax=ax[0])</code> | Vẽ ma trận test mixed ở trục trái và ghi macro-F1 lên tiêu đề. |
| 13 | <code>plot_confusion(best_ext.cm, f&quot;External (BananaImageBD): F1 {best_ext.f1_macro:.3f}&quot;, ax=ax[1])</code> | Vẽ ma trận external ở trục phải với macro-F1 tương ứng. |
| 14 | <code>plt.tight_layout()</code> | Chỉnh khoảng cách đồ thị. |
| 15 | <code>fig.savefig(f&quot;{OUTPUT_DIR}/confusion_best.png&quot;, dpi=120)</code> | Lưu cặp ma trận vào `confusion_best.png`, 120 dpi. |
| 16 | <code>plt.show()</code> | Hiện hình. |
| 18–19 | <code>display(pd.DataFrame({&quot;F1 test&quot;: [best_test[f&quot;f1_{c}&quot;] for c in CLASS_NAMES],</code><br><code>&quot;F1 external&quot;: [best_ext[f&quot;f1_{c}&quot;] for c in CLASS_NAMES]}, index=CLASS_NAMES).round(3))</code> | Theo cùng thứ tự bốn lớp, lấy `f1_<lớp>` từ hai dòng kết quả, dùng tên lớp làm index, làm tròn ba số rồi hiện bảng. |
| 20 | <code>top_confusions(best_test.cm)</code> | Gọi `top_confusions` cho **ma trận test mixed**. Biểu thức cuối cell được notebook hiển thị. |

| F1 lớp, cấu hình nomask seed 42 | Unripe | Half_Ripe | Ripe | Overripe |
|---|---:|---:|---:|---:|
| Test mixed, checkpoint epoch 5 | 0,951 | 0,822 | 0,819 | 0,907 |
| BananaImageBD, checkpoint epoch 9 của scheme external | 0,819 | 0,602 | 0,217 | 0,733 |

Lớp **Ripe** giảm mạnh nhất khi đổi miền. Trên test mixed, cặp nhầm nhiều nhất là **Ripe → Half_Ripe**, 21/195 ảnh (10,8% số Ripe). Tiếp theo là Half_Ripe → Unripe (20), Half_Ripe → Ripe (17), Overripe → Ripe (16) và Ripe → Overripe (16). Hai số cùng là 16 nhưng tỉ lệ trong lớp thật lần lượt là 8,7% và 8,2% do mẫu số khác nhau.

## Cell 28–32 · Grad-CAM cho một dự đoán cụ thể

Cell 28 (Markdown) trình bày ý tưởng của Selvaraju và cộng sự. Cho logit `s_c` của lớp c và bản đồ `A_k` ở kênh k, lấy trung bình không gian của đạo hàm `∂s_c/∂A_k` để có trọng số kênh. Vị trí có tổng kích hoạt theo trọng số dương và lớn sẽ nóng hơn. Notebook hỏi mạng **được nhìn ảnh đầy đủ** có tập trung vào phần quả hay không, nên dùng mạng nomask cho cả đoạn này. [Bài gốc Grad-CAM](https://arxiv.org/abs/1610.02391)

### Cell 29 · Tính bản đồ cho một ảnh

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–3 | <code># Grad-CAM cho 1 ảnh: bản đồ 224 x 224 cho biết vùng nào làm mô hình chọn lớp dự đoán.</code><br><code>def grad_cam(model, image):</code><br><code>&quot;&quot;&quot;Bản đồ Grad-CAM (224x224, giá trị 0..1) và lớp dự đoán cho 1 ảnh RGB uint8.&quot;&quot;&quot;</code> | Chú thích, khai báo `grad_cam(model,image)` và docstring xác định hai kết quả là bản đồ 224 × 224 chuẩn về [0,1] và mã lớp đoán. Ảnh vào là RGB `uint8`. |
| 4 | <code>saved = {}</code> | `saved={}` giữ kích hoạt và gradient cho riêng lần gọi này. |
| 6 | <code>def hook(module, inputs, output):</code> | Định nghĩa hàm hook được PyTorch gọi sau khi module chạy forward, nhận module, tuple đầu vào và tensor đầu ra. Ở đây chỉ dùng `output`. |
| 7 | <code>saved[&quot;A&quot;] = output</code> | Lưu đầu ra `layer4` dưới khóa `A`. Với batch một ảnh, nó có dạng `(1,512,7,7)`. Giữ tensor còn nối với đồ thị đạo hàm. |
| 8 | <code>output.register_hook(lambda grad: saved.update(dA=grad))</code> | Gắn một hook khác lên chính tensor `output`. Khi backward đi qua, lambda nhận `grad = ∂s_c/∂A` và lưu thành `dA`. |
| 10–11 | <code># hook: khi ảnh đi qua layer4, lưu lại đầu ra A và gradient của A</code><br><code>handle = model.layer4.register_forward_hook(hook)</code> | Chú thích giải thích thời điểm hook hoạt động. Đăng ký forward hook với nhóm residual cuối và giữ `handle` để có thể gỡ. |
| 12 | <code>model.eval()</code> | Chuyển mạng sang eval để dùng thống kê BatchNorm đã học. Eval vẫn cho phép tính gradient, điều cần thiết ở bước này. |
| 13 | <code>x = eval_tf(image).unsqueeze(0).to(DEVICE)</code> | Áp transform eval giống lúc dự đoán, thêm chiều batch và đưa ảnh lên device thành `(1,3,224,224)`. |
| 14 | <code>scores = model(x)</code> | Tính bốn logits. Trong forward này, hook ở dòng 11 bắt được `A`. |
| 15 | <code>pred = scores.argmax(1).item()</code> | Lấy chỉ số lớp có logit cao nhất, chuyển một phần tử tensor về số Python. Bản đồ sẽ giải thích cả dự đoán sai nếu lớp thắng khác nhãn thật. |
| 16 | <code>model.zero_grad()</code> | Xóa gradient cũ của tham số mạng. |
| 17 | <code>scores[0, pred].backward()</code> | Backward từ **một scalar logit** `scores[0,pred]` để nhận gradient riêng của lớp dự đoán. Không có optimizer step nên trọng số không bị cập nhật. |
| 18 | <code>handle.remove()</code> | Gỡ forward hook, tránh đăng ký tích lũy qua ảnh sau. |
| 20 | <code>weights = saved[&quot;dA&quot;].mean(dim=(2, 3), keepdim=True)</code> | Trung bình gradient trên chiều 2 và 3 (49 vị trí), giữ hai chiều đơn vị. Kết quả `(1,512,1,1)` cung cấp một trọng số cho mỗi kênh. |
| 21 | <code>cam = F.relu((weights * saved[&quot;A&quot;]).sum(dim=1, keepdim=True))</code> | Nhân từng bản đồ `A_k` với trọng số tương ứng bằng broadcasting, cộng theo chiều kênh, rồi ReLU bỏ phần âm. Kết quả `(1,1,7,7)`. |
| 22 | <code>cam = F.interpolate(cam, size=x.shape[-2:], mode=&quot;bilinear&quot;, align_corners=False)[0, 0]</code> | Nội suy song tuyến tính về cao/rộng của ảnh vào, `align_corners=False`, rồi lấy `[0,0]` để bỏ hai chiều đơn vị và còn `(224,224)`. |
| 23 | <code>cam = cam / (cam.max() + 1e-8)</code> | Chia cho giá trị cực đại cộng `1e-8` để thang màu của **mỗi ảnh** nằm trong [0,1] và xử lý trường hợp bản đồ toàn 0. Sau bước này độ đậm giữa hai ảnh không còn dùng như độ lớn logit tuyệt đối. |
| 24 | <code>return cam.detach().cpu().numpy(), pred</code> | Tách CAM khỏi đồ thị bằng `detach()`, chuyển sang CPU rồi sang NumPy để vẽ/tính thống kê. Trả kèm `pred`. |

### Cell 30 · Ghép ảnh gốc và vùng nóng

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–2 | <code># Grad-CAM trên N_PER_CLASS ảnh test mỗi lớp (mô hình không mask, seed tốt nhất theo val, cách chia mixed):</code><br><code># hàng trên = ảnh gốc + nhãn thật, hàng dưới = vùng nóng (đỏ = mô hình dựa vào nhiều) + nhãn đoán.</code> | Chú thích giải thích tập ảnh, cách chọn mô hình, nhãn ở hàng trên và lớp được giải thích ở hàng dưới. |
| 3 | <code>val_nomask = val[~val.use_mask.astype(bool)]</code> | Dùng `val` đã sắp theo F1 ở cell 27, ép cờ mask thành bool rồi đảo bằng `~` để giữ các dòng nomask. Thứ tự xếp theo val vẫn còn. |
| 4 | <code>CAM_SEED = int(val_nomask.seed.iloc[0]) if len(val_nomask) else None</code> | Chọn seed của dòng nomask đầu nếu có, nếu thiếu thì gán `None`. |
| 5 | <code>assert CAM_SEED is not None, &quot;Grad-CAM cần mô hình không mask: để False trong USE_MASK&quot;</code> | Dừng với hướng dẫn thêm `False` vào `USE_MASK` nếu không có mô hình ảnh đầy đủ. |
| 6 | <code>print(&quot;Grad-CAM: nomask seed&quot;, CAM_SEED)</code> | In seed dùng vẽ CAM. Output ghi seed 42. |
| 7 | <code>model = MODELS[False, &quot;mixed&quot;, CAM_SEED]</code> | Lấy đúng mô hình trong RAM của khóa `(False,"mixed",42)`. |
| 8 | <code>test_df = df[df.split_mixed == &quot;test&quot;]</code> | Lọc toàn bộ test **mixed**. Phần hình này minh họa mô hình mixed trên test tương ứng. |
| 9 | <code>N_PER_CLASS = 3</code> | `N_PER_CLASS=3` đặt số ví dụ sẽ vẽ ở mỗi lớp. |
| 11 | <code>fig, axes = plt.subplots(2, len(CLASS_NAMES) * N_PER_CLASS, figsize=(2 * len(CLASS_NAMES) * N_PER_CLASS, 4.4))</code> | Tạo hai hàng và `4×3=12` cột. Mỗi cột rộng hai inch, hình cao 4,4 inch. |
| 12–13 | <code>for j, row in enumerate(test_df.groupby(&quot;label&quot;).sample(N_PER_CLASS, random_state=SEEDS[0], replace=True)</code><br><code>.itertuples()):</code> | Gom test theo nhãn, rút ba ảnh/lớp có hoàn lại bằng seed đầu của cấu hình, duyệt từng bản ghi cùng số cột. Có thể rút lặp cùng ảnh. |
| 14 | <code>image = read_rgb(row.image_path)</code> | Đọc ảnh RGB đầy đủ của bản ghi. |
| 15 | <code>cam, pred = grad_cam(model, image)</code> | Tính CAM và mã lớp đoán bằng hàm cell 29. |
| 16 | <code>axes[0, j].imshow(image)</code> | Vẽ ảnh nguyên gốc ở hàng trên. |
| 17 | <code>axes[0, j].set_title(f&quot;thật: {row.label}&quot;, fontsize=7)</code> | Đặt tiêu đề hàng trên theo nhãn thật từ manifest. |
| 18 | <code>axes[1, j].imshow(image)</code> | Vẽ lại ảnh đó làm nền hàng dưới. |
| 19 | <code>axes[1, j].imshow(cam, cmap=&quot;jet&quot;, alpha=0.45)</code> | Chồng CAM màu `jet` lên ảnh với `alpha=0.45` để đồng thời thấy hình và vùng nóng. |
| 20 | <code>axes[1, j].set_title(f&quot;đoán: {CLASS_NAMES[pred]}&quot;, fontsize=7)</code> | Đổi mã dự đoán sang tên lớp, ghi lên hàng dưới. So hai tiêu đề để biết dự đoán đúng hay sai. |
| 21–22 | <code>for ax in axes.ravel():</code><br><code>ax.axis(&quot;off&quot;)</code> | Duyệt toàn bộ 24 trục và tắt tọa độ. |
| 23 | <code>plt.tight_layout()</code> | Căn các ô. |
| 24 | <code>fig.savefig(f&quot;{OUTPUT_DIR}/gradcam.png&quot;, dpi=120)</code> | Lưu hình `gradcam.png` ở 120 dpi. |
| 25 | <code>plt.show()</code> | Hiện hình. |

### Cell 32 · Bao nhiêu khối lượng CAM nằm trong mask?

Cell 31 (Markdown) đặt phép so với diện tích. Với CAM phân bố đều, tỉ lệ tổng CAM trong mask sẽ bằng tỉ lệ diện tích mask, nên diện tích cung cấp mốc đối chiếu có thể đọc được.

| Dòng | Mã trong notebook | Ý nghĩa |
|---:|---|---|
| 1–4 | <code># Kiểm tra Grad-CAM bằng số (tối đa 25 ảnh test mỗi lớp):</code><br><code>#   cam_trong_mask  tỉ lệ &quot;năng lượng&quot; Grad-CAM nằm trong mask chuối</code><br><code>#   dien_tich_mask  tỉ lệ diện tích ảnh là chuối</code><br><code># cam_trong_mask lớn hơn hẳn dien_tich_mask -&gt; mô hình chủ yếu nhìn vào quả chuối, không nhìn nền.</code> | Chú thích nêu giới hạn số ảnh, định nghĩa cột khối lượng CAM, cột diện tích và kỳ vọng về vùng quả. Mask Otsu là ước lượng vùng quả từ xử lý ảnh. |
| 5 | <code>check = []</code> | Tạo danh sách `check` cho kết quả từng ảnh. |
| 6 | <code>for row in test_df.groupby(&quot;label&quot;).head(25).itertuples():</code> | `test_df.groupby("label").head(25)` lấy **25 dòng đầu mỗi lớp** trong thứ tự manifest, rồi duyệt từng ảnh. Khác với mẫu ngẫu nhiên để vẽ ở cell 30. Ở bộ này mỗi lớp có đủ ảnh nên có 100 dòng. |
| 7 | <code>cam, _ = grad_cam(model, read_rgb(row.image_path))</code> | Đọc ảnh và tính CAM của chính lớp mạng dự đoán. Gán kết quả mã lớp vào `_` vì phép đo chỉ cần bản đồ. |
| 8 | <code>mask = read_mask(row.mask_path)</code> | Đọc mask boolean trên cùng lưới 224 × 224. |
| 9–10 | <code>check.append({&quot;dataset&quot;: row.dataset, &quot;label&quot;: row.label,</code><br><code>&quot;cam_trong_mask&quot;: (cam * mask).sum() / cam.sum(), &quot;dien_tich_mask&quot;: mask.mean()})</code> | Mỗi record giữ dataset, nhãn, `sum(CAM × mask)/sum(CAM)` và `mean(mask)`. Với mask boolean, trung bình đúng bằng tỉ lệ pixel được chọn. Nếu CAM toàn 0 thì mẫu số ở đây bằng 0, có thể sinh NaN. Cell này không lọc ảnh đánh dấu mask thất bại. |
| 11 | <code>pd.DataFrame(check).groupby(&quot;dataset&quot;)[[&quot;cam_trong_mask&quot;, &quot;dien_tich_mask&quot;]].mean().round(3)</code> | Nhóm theo dataset, lấy trung bình **các tỉ lệ từng ảnh** cho hai cột rồi làm tròn ba số. pandas mặc định bỏ NaN khi tính mean. |

Output cuối **chỉ có BananaID**. Trên các ảnh được lấy, trung bình **21,6%** khối lượng CAM nằm trong mask, trong khi mask trung bình chiếm **8,5%** diện tích. Vùng mask có khối lượng nổi bật cao hơn tỉ lệ diện tích gợi ý. Khối lượng CAM trung bình phía ngoài vẫn chiếm khoảng **78,4%** trên các ảnh có tỉ lệ xác định. Vì `head(25)` phụ thuộc thứ tự manifest và bảng không có nguồn nào khác, kết quả này chưa xác lập xu hướng trên BananaImageBD hay toàn bộ test. Grad-CAM giải thích vùng đóng góp cho một logit trên lưới thô và mask Otsu là đường biên ước lượng. Cả hai đặc điểm này cần được tính đến khi diễn giải.

## Nguồn của phương pháp và lựa chọn riêng của nhóm

| Thành phần | Nguồn và phạm vi có thể quy cho nguồn |
|---|---|
| Công cụ tính đạo hàm và trọng số lớp | Paszke et al. trình bày PyTorch, nền tảng tensor và đạo hàm tự động dùng xuyên suốt notebook. Tài liệu scikit-learn xác nhận công thức `n_samples / (n_classes × số mẫu lớp)` của tùy chọn `balanced`. Cell 19 tự tính công thức bằng NumPy rồi truyền vector cho PyTorch. [Paszke et al., NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html) · [compute_class_weight](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html) |
| Khối residual và ResNet-18, cell 19 | He, Zhang, Ren và Sun trình bày cách học phần dư với shortcut. Nhóm gọi phiên bản triển khai của torchvision. Deng và cộng sự giới thiệu ImageNet, nguồn dữ liệu đứng sau trọng số tiền huấn luyện. Các bài này cung cấp kiến trúc và bối cảnh tiền huấn luyện. Đầu ra bốn lớp lấy từ nhãn của đồ án. [He et al., bài gốc](https://arxiv.org/abs/1512.03385) · [Deng et al., CVPR 2009](https://cs.stanford.edu/groups/vision/documents/ImageNet_CVPR2009.pdf) · [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) |
| Fine-tune và giữ mô hình theo val, cell 19–20 | README mô hình ghi rõ nhóm tham khảo **Transfer Learning for Computer Vision** rồi viết lại vòng lặp. Cụ thể có thể đối chiếu việc nạp ResNet có trọng số, thay lớp cuối, cập nhật toàn mạng và khôi phục checkpoint tốt theo val. Ví dụ gốc dùng SGD, StepLR và accuracy để chọn. Đồ án dùng AdamW, cosine và macro-F1 val để tính đến đủ bốn lớp. [README mô hình](../../notebooks/resnet18/README.md) · [Tutorial PyTorch](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) |
| AdamW, cosine và loss có trọng số, cell 19 | Bài AdamW giải thích tách weight decay khỏi bước thích nghi theo gradient. Công trình SGDR mô tả lịch cosine có khởi động lại, còn `CosineAnnealingLR` của notebook chạy một đợt giảm liên tục. Đây là nguồn giải thích thuật toán. README nêu cấu hình đã dùng, không ghi tác giả lấy bộ siêu tham số từ hai bài này. Công thức trọng số lớp ở đây dùng tần suất train, cùng nguyên tắc `balanced` của SVM trong repo. [AdamW, Loshchilov & Hutter](https://arxiv.org/abs/1711.05101) · [SGDR, Loshchilov & Hutter](https://arxiv.org/abs/1608.03983) · [CosineAnnealingLR của PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html) |
| Grad-CAM, cell 29–32 | Selvaraju và cộng sự là nguồn của phép gộp bản đồ đặc trưng theo trọng số gradient rồi lấy ReLU. Nhóm hiện thực bằng hook PyTorch. Việc chọn `layer4`, chỉ xét mạng nomask, lấy ba ảnh minh họa/lớp và đối chiếu mask Otsu trong cell 32 là các lựa chọn triển khai tại repo. [Selvaraju et al., bài gốc](https://arxiv.org/abs/1610.02391) · [README mô hình](../../notebooks/resnet18/README.md) |
| Nghiên cứu cùng bài toán | Saranya et al. phân loại bốn mức chín bằng CNN và so với học chuyển giao. Chuquimarca et al. huấn luyện CNN đơn giản với ảnh tổng hợp rồi thích nghi trên ảnh thật, có liên hệ nguồn ảnh `BananaRipeness_GitHub` của đồ án. Baglat et al. tổng quan cả học máy và học sâu cho nhận diện độ chín. README xếp ba công trình này ở mục liên quan. Repo không ghi việc lấy số epoch, seed, LR, mask hoặc mã huấn luyện từ các công trình ấy. [Saranya et al., Springer](https://link.springer.com/article/10.1007/s12652-021-03267-w) · [Chuquimarca et al., bản của tác giả](https://arxiv.org/abs/2504.08568) · [Baglat et al., Sensors](https://www.mdpi.com/1424-8220/23/2/738) |

Nếu cần giải thích vì sao chọn cấu hình khi bảo vệ, có thể dựa trực tiếp vào bằng chứng ở từng bước. README nêu lý do giữ màu vỏ, dùng LR nhỏ và chạy nhiều seed. Output chứng minh val đã chọn epoch 5 cho cấu hình mixed được báo cáo và cho thấy dấu của chênh lệch mask đổi khi sang external. Với câu hỏi “vì sao chính xác 10 epoch, hai worker, crop 80% hoặc ba seed này tốt nhất?”, repo chỉ cho biết giá trị đã chạy, một số lý do vận hành và phép đo trên cấu hình đó. [README toàn dự án](../../README.md) · [Thiết lập và output trong notebook](../../notebooks/resnet18/resnet18.ipynb)
